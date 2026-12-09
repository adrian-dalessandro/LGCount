"""The counter: a layout and an image in, a density map and a count out.

One forward pass. No sampler, no schedule, no seed, so the prediction is
deterministic and repeated calls are bit-identical.

    z     = E(x)                       normalised packed latents
    z_hat = z - f(z, t) at t = 0.499   one rectified-flow step
    y     = decode(D(z_hat))           density; y.sum() is the count
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

from lgcount import config, density, tiling
from lgcount.upscale import Upscaler
from lgcount.layout import Layout, render_caption
from lgcount.pack import (from_tokens, image_ids, patchify, text_ids,
                          to_tokens, unpatchify)

# Every recipe constant lives in `config.Recipe` and is resolved from the
# checkpoint itself where possible. Nothing in this module hard-codes one.


def _load_lora(transformer, path: str) -> int:
    """Load adapter weights into a PEFT-wrapped transformer.

    Returns how many tensors matched, and raises unless every adapter
    parameter was filled: a partial load produces a model that runs and
    counts badly, which is harder to notice than one that fails.
    """
    sd = config.read_adapter(path)
    own = {k: v for k, v in transformer.named_parameters() if "lora_" in k}
    expected = len(own)
    loaded = 0
    for k, v in sd.items():
        key = k
        for pre in config.PREFIXES:
            if key.startswith(pre):
                key = key[len(pre):]
        if key not in own and ".default." not in key:
            key = key.replace("lora_A.weight", "lora_A.default.weight")
            key = key.replace("lora_B.weight", "lora_B.default.weight")
        if key in own and own[key].shape == v.shape:
            own[key].data.copy_(v.to(own[key].dtype))
            loaded += 1
    # A PARTIAL LOAD IS THE DANGEROUS CASE, not an empty one. Half an adapter
    # produces a model that runs and counts badly, so require all of it.
    if loaded != expected:
        raise RuntimeError(
            f"loaded {loaded} of {expected} adapter tensors from {path}. "
            "The checkpoint does not match this adapter configuration.")
    return loaded


@dataclass
class Prediction:
    count: float
    density: np.ndarray              # (H, W) float32, sums to `count`
    caption: str
    untiled: float | None = None     # the single pass, when tiling ran
    tiled: float | None = None       # the clamped tiled sum, when it ran
    grid: int = 1                    # 1 = no tiling


class LGCounter:
    """Loads the backbone once; call it per image."""

    def __init__(self, base_model: str, lora_path: str,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 low_memory: bool = False, **overrides):
        """`low_memory` keeps the text encoder and the transformer from ever
        being resident at the same time.

        Almost all the memory here is weights, not activations. Measured at
        batch 1: transformer 11 GB, text encoder 8.3 GB, VAE and adapter
        under 1 GB together, against a 20.4 GiB peak. The text encoder is 41%
        of that, for work that finishes before the transformer runs.

        Under `low_memory` both are loaded lazily: a caption is encoded
        first, with no transformer on the card, the encoder is then freed,
        and the transformer loads on the first forward pass. Peak becomes the
        larger of the two rather than their sum, about 12 GiB.

        Because the encoder is freed, encode everything you need up front.
        `precompute()` does that for a list of layouts, and contexts saved by
        `tools/encode_layouts.py` skip the text encoder entirely.
        """
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoProcessor

        self.device, self.dtype = device, dtype
        self.low_memory = low_memory
        self._te_released = False
        self.recipe = config.resolve(lora_path, overrides)
        sub = self.recipe.subfolders
        self.vae = AutoencoderKLFlux2.from_pretrained(
            base_model, subfolder=sub["vae"],
            torch_dtype=dtype).to(device).eval()
        self._tr_args = (base_model, sub["transformer"], lora_path)
        self.transformer = None
        if not low_memory:
            self._load_transformer()

        self.processor = AutoProcessor.from_pretrained(
            base_model, subfolder=sub["text_encoder"])
        self._te_args = (base_model, sub["text_encoder"])
        self.text_encoder = None
        if not low_memory:
            self._load_text_encoder()

    def _load_transformer(self):
        from diffusers import Flux3Transformer2DModel
        from peft import LoraConfig
        base_model, sub, lora_path = self._tr_args
        dtype, device = self.dtype, self.device
        tr = Flux3Transformer2DModel.from_pretrained(
            base_model, subfolder=sub, torch_dtype=dtype)
        # The adapter is a standard PEFT LoRA. The target list is taken
        # literally: PEFT silently ignores an entry that matches no Linear,
        # so a typo here is a model that loads and does not count.
        tr.add_adapter(LoraConfig(r=self.recipe.lora_rank,
                                  lora_alpha=self.recipe.lora_alpha,
                                  lora_dropout=0.0,
                                  init_lora_weights="gaussian",
                                  target_modules=list(self.recipe.lora_targets)))
        _load_lora(tr, lora_path)
        self.transformer = tr.to(device).eval()

    def _load_text_encoder(self):
        from transformers import Qwen3VLForConditionalGeneration
        base_model, sub = self._te_args
        self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, subfolder=sub,
            torch_dtype=self.dtype).to(self.device).eval()

    # -- pieces ----------------------------------------------------------
    def _bn(self, ref):
        v = self.vae
        mean = v.bn.running_mean.view(1, -1, 1, 1).to(ref.device, ref.dtype)
        std = torch.sqrt(v.bn.running_var.view(1, -1, 1, 1)
                         + v.config.batch_norm_eps).to(ref.device, ref.dtype)
        return mean, std

    @torch.no_grad()
    def encode_image(self, img: Image.Image) -> torch.Tensor:
        """RGB -> normalised packed latents.

        NORMALISE FIRST, THEN RESIZE, AND RESIZE WITH OPENCV. Both halves
        matter and both are silent if wrong:

          * the order. Lanczos overshoots, and resizing a uint8 image clamps
            that overshoot away before it reaches the VAE. Training resizes
            the float image in [-1, 1].
          * the kernel. OpenCV's INTER_LANCZOS4 and PIL's LANCZOS are
            different filters, not two names for one.
        """
        import cv2

        h, w = self.recipe.resolution
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        rgb = rgb / 255.0 * 2.0 - 1.0
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        x = torch.from_numpy(np.ascontiguousarray(rgb))
        x = x.permute(2, 0, 1)[None].to(self.device, self.dtype)
        lat = patchify(self.vae.encode(x).latent_dist.mode())
        mean, std = self._bn(lat)
        return (lat - mean) / std

    @torch.no_grad()
    def encode_text(self, caption: str) -> torch.Tensor:
        """Caption -> (1, L, 20480) context.

        THE PADDED LENGTH IS PART OF THE RECIPE. The backbone attends to its
        own right-padding, so the window is the real token count rounded up
        to `text_pad_multiple` and capped at `text_max_seq`, not a constant.
        Padded positions take position id 1 rather than 0.
        """
        import math
        if self.text_encoder is None:
            if self._te_released:
                raise RuntimeError(
                    "the text encoder was released. Encode every caption up "
                    "front with precompute(), or pass a context saved by "
                    "tools/encode_layouts.py.")
            self._load_text_encoder()
        dev = self.device
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": caption}], tokenize=False,
            add_generation_prompt=True)
        cap = self.recipe.text_max_seq
        pad = self.recipe.text_pad_multiple
        real = self.processor.tokenizer(
            text, return_tensors="pt", truncation=True,
            max_length=cap)["input_ids"].shape[1]
        window = min(math.ceil(real / pad) * pad, cap)
        enc = self.processor.tokenizer(
            text, return_tensors="pt", padding="max_length",
            padding_side="right", truncation=True, max_length=window)
        ids = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        pos = torch.arange(window, device=dev)[None].masked_fill(mask == 0, 1)
        out = self.text_encoder(input_ids=ids, attention_mask=mask,
                                position_ids=pos, output_hidden_states=True,
                                use_cache=False)
        st = torch.stack(
            [out.hidden_states[k] for k in self.recipe.text_layers], dim=1)
        b, n, l, d = st.shape
        return st.permute(0, 2, 1, 3).reshape(
            b, l, n * d).to(device=self.device, dtype=self.dtype)

    def count_many(self, items, **kw):
        """[(image, layout), ...] -> [Prediction, ...], in two phases.

        Avoiding co-residency needs two passes: encode every caption while no
        transformer exists, free the encoder, then run the forward passes.
        A per-image loop cannot do it -- it would have to reload one of the
        two models for every image -- so under `low_memory` this is the
        supported path and `count()` is for one-offs.
        """
        items = list(items)
        if self.low_memory:
            ctx = [self.encode_text(render_caption(lay)) for _, lay in items]
            self.release_text_encoder()
        else:
            ctx = [None] * len(items)
        return [self.count(img, lay, context=c, **kw)
                for (img, lay), c in zip(items, ctx)]

    def precompute(self, layouts: dict) -> dict:
        """{name: Layout} -> {name: context}, then free the encoder.

        The pattern `low_memory` is built for: pay the encoder's memory once,
        before the transformer exists, and never again.
        """
        out = {k: self.encode_text(render_caption(v)).cpu()
               for k, v in layouts.items()}
        self.release_text_encoder()
        return out

    def release_text_encoder(self):
        """Free the text encoder for good.

        For a batch, encode every caption first, call this, then run the
        transformer passes: peak memory becomes the transformer alone without
        paying the PCIe cost per image that `low_memory` does.
        """
        self.text_encoder = None
        self._te_released = True
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def step(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        if self.transformer is None:
            # Under low_memory the encoder has done its work and been freed,
            # so this is the first time both would have been resident.
            self._load_transformer()
        b, c, h, w = z.shape
        tokens = to_tokens(z)
        ts = torch.full((b,), self.recipe.timestep,
                        device=self.device, dtype=self.dtype)
        pred = self.transformer(
            hidden_states=tokens, encoder_hidden_states=ctx, timestep=ts,
            img_ids=image_ids(h, w, 0, self.device),
            txt_ids=text_ids(ctx.shape[1], self.device),
            return_dict=False)[0]
        return z - from_tokens(pred, h, w).to(z.dtype)

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor) -> np.ndarray:
        mean, std = self._bn(z)
        img = self.vae.decode(unpatchify(z * std + mean).to(self.vae.dtype)).sample
        # The autoencoder is RGB and the density occupies all three channels,
        # so the channels are averaged back into one.
        return img.mean(dim=1)[0].float().cpu().numpy()

    # -- the whole thing -------------------------------------------------
    @staticmethod
    def _open(image):
        if isinstance(image, Image.Image):
            return image
        # EXIF orientation is not applied by Image.open and is not reported
        # in .size, so a rotated file is silently counted sideways.
        return ImageOps.exif_transpose(Image.open(image))

    def _single(self, image: Image.Image, layout: Layout, context=None):
        caption = render_caption(layout) if layout is not None else ""
        if context is None:
            context = self.encode_text(caption)
        else:
            context = context.to(device=self.device, dtype=self.dtype)
        z = self.step(self.encode_image(image), context)
        d = density.decode(self.decode_latent(z),
                           peak=self.recipe.density_peak,
                           eps=self.recipe.density_eps)
        return d, caption

    def count(self, image, layout: Layout = None, tile: bool = False,
              upsampler_count: float | None = None,
              upscaler: Upscaler | None = None,
              context=None) -> Prediction:
        """Count `layout.category` in `image`.

        `tile=False` is one forward pass. `tile=True` runs the deployed
        recipe: a clamped tiled pass, and the median of it, the untiled pass
        and the upsampler's own count. Pass `upsampler_count` if you have it.
        Without it there is no third estimate and no gate, so the median
        reduces to the untiled pass and the grid stays at its default.

        `upscaler` decides where tile pixels come from. Off by default, in
        which case tiles are cropped from the original; see `upscale.py` for
        how that differs from the reported numbers.
        """
        if layout is None and context is None:
            raise ValueError("give a layout or a precomputed context")
        img = self._open(image)
        src_path = None if isinstance(image, Image.Image) else str(image)
        d, caption = self._single(img, layout, context)
        untiled = float(d.sum())
        if not tile:
            return Prediction(count=untiled, density=d, caption=caption)

        grid = tiling.grid_for(upsampler_count, self.recipe)
        # WINDOWS ARE DEFINED ON THE ORIGINAL FRAME and scaled into whatever
        # source the tiles are cropped from, so turning upscaling on moves
        # pixels without moving the grid.
        W, H = img.size
        src = (upscaler.source(img, src_path) if upscaler is not None
               else img)
        sx, sy = src.size[0] / W, src.size[1] / H
        wins = tiling.windows(H, W, grid, self.recipe.tile_overlap)
        counts, bases = [], []
        for win in wins:
            y0, x0, y1, x1 = win.crop
            # SOURCE -> CROP -> ONE RESIZE. Cropping the already-resized
            # tensor would resample twice and magnify interpolation.
            crop = src.crop((int(x0 * sx), int(y0 * sy),
                             int(max(x0 * sx + 1, x1 * sx)),
                             int(max(y0 * sy + 1, y1 * sy))))
            sub = tiling.layout_for_crop(layout, win.crop, H, W)
            td, _ = self._single(crop, sub)
            counts.append(tiling.mass_in(td, win.own, win.crop))
            bases.append(tiling.mass_in(d, win.own, (0.0, 0.0, float(H),
                                                     float(W))))
        tiled = tiling.clamp(counts, bases, untiled,
                             u=self.recipe.clamp_u, eps=self.recipe.clamp_eps)
        return Prediction(
            count=tiling.median3(upsampler_count, tiled, untiled),
            density=d, caption=caption, untiled=untiled, tiled=tiled,
            grid=grid)
