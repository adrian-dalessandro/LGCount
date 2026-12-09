"""Where a tile's pixels come from.

Tiling magnifies a crop back to the training resolution, so the crop's own
detail is the ceiling on what magnification can recover. FSC-147 ships only
a 384px edition, which means a 9x9 grid is often asking Lanczos to invent
detail that was never in the file. Super-resolving the source first gives the
extra tokens something to separate. This is similar to what was done by Niki 
in her CountGD++ paper. It's a good, empirical fix to a problem that is
somewhat specific to FSC-147. Modern models and GPUs can handle higher
resolution images, and so datasets tend to be released in higher resolutions.

THREE SOURCES, IN PRIORITY ORDER, and the fallback is always the original:

  1. a DIRECTORY of pre-computed super-resolved images, matched by basename.
     This is what the paper used.
  2. a LIVE super-resolver, if you give it weights.
  3. the original image.

A missing entry in (1) falls through to (3) per image rather than failing,
which is how the deployed system behaves: the upscale is applied where it
exists and the rest of the split runs unchanged.

HOW THIS DIFFERS FROM THE PAPER. The reported numbers used SeedVR2 upscales
pre-computed for 137 FSC-147 images, the dense tail where magnification has
something to work with. They were NOT applied to the whole split. So:

  * no upscaling at all reproduces the recipe on the ~88% of images that had
    none, and under-reproduces the dense tail;
  * a DIFFERENT super-resolver, or the same one applied to every image, is a
    different system from the one measured, not a better-resourced version
    of it.

Say which you used when you report a number.
"""
from __future__ import annotations

import os

from PIL import Image, ImageOps


class Upscaler:
    """Resolves the source image for a tile crop.

    >>> up = Upscaler(directory="upscales/")      
    >>> up = Upscaler()                          
    """

    def __init__(self, directory: str | None = None,
                 model: str | None = None, device: str = "cuda"):
        self.directory = directory
        self.model_path = model
        self.device = device
        self._model = None
        self.n_hits = 0
        self.n_misses = 0
        if directory and not os.path.isdir(directory):
            raise FileNotFoundError(f"upscale directory not found: {directory}")

    @property
    def enabled(self) -> bool:
        return bool(self.directory or self.model_path)

    def _load_model(self):
        if self._model is None:
            # Deliberately not pinned to one implementation: a released
            # super-resolver is a dependency most users will not want, and
            # whichever one you load is likely a deviation from the paper anyway.
            raise NotImplementedError(
                "No live super-resolver is bundled. Pre-compute upscales and "
                "pass --upscale_dir, which is what the paper did -- see "
                "tools/precompute_upscales.md for the exact model and "
                "arguments -- or wire your chosen model in here and say "
                "which one you used.")
        return self._model

    def source(self, image: Image.Image, path: str | None) -> Image.Image:
        """The image a tile should be cropped from."""
        if self.directory and path:
            cand = os.path.join(self.directory, os.path.basename(str(path)))
            if os.path.exists(cand):
                self.n_hits += 1
                return ImageOps.exif_transpose(Image.open(cand)).convert("RGB")
            self.n_misses += 1
            return image
        if self.model_path:
            self.n_hits += 1
            return self._load_model()(image)
        return image

    def report(self) -> str:
        if not self.enabled:
            return "upscaling off; tiles cropped from the original"
        return (f"upscaled {self.n_hits} image(s), "
                f"{self.n_misses} fell back to the original")
