"""The FLUX.3 latent packing and position-id algebra, with no dependencies.

Every function here is checked line by line against
`diffusers/modular_pipelines/flux3/{encoders,before_denoise,decoders}.py`.
Where the two could differ, the upstream one is the specification.
"""
from __future__ import annotations

import torch

# The scale the model was trained with on the H and W position axes. It is a
# model recipe constant, not a tunable: `Flux3PrepareLatentsStep` and
# `Flux3PrepareImageCondLatentsStep` both default to 0.5 and the reference
# implementation does not expose it.
IMAGE_ROPE_SCALE = 0.5


def patchify(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, C*4, H//2, W//2), the FLUX.2 AE's 2x2 packing.

    THE PERMUTATION ORDER IS THE SPECIFICATION. Upstream is
    `view(B, C, H//2, 2, W//2, 2).permute(0, 1, 3, 5, 2, 4)`, i.e. the two
    sub-pixel axes move to positions 2 and 3 BEFORE the spatial axes, so the
    channel block is ordered (c, dy, dx). Any other order round-trips
    perfectly through a matching unpatchify and feeds the transformer a
    channel permutation it has never seen -- which looks like a model that
    simply will not learn.
    """
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("patchify needs even H and W, got %dx%d" % (h, w))
    x = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * 4, h // 2, w // 2)


def unpatchify(x: torch.Tensor) -> torch.Tensor:
    """(B, C*4, H, W) -> (B, C//4... ) the exact inverse of `patchify`."""
    b, c, h, w = x.shape
    if c % 4:
        raise ValueError("unpatchify needs C divisible by 4, got %d" % c)
    x = x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return x.reshape(b, c // 4, h * 2, w * 2)


def to_tokens(latents: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) -> (B, h*w, C): a plain row-major raster.

    NOT Qwen's `_pack_latents`, which interleaves a further 2x2. The patchify
    above already did that, and doing it twice would scramble the grid.
    """
    return latents.flatten(2).transpose(1, 2)


def from_tokens(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(B, h*w, C) -> (B, C, h, w), the inverse of `to_tokens`."""
    b, n, c = tokens.shape
    if n != h * w:
        raise ValueError("%d tokens is not %dx%d" % (n, h, w))
    return tokens.view(b, h, w, c).permute(0, 3, 1, 2)


def image_ids(h: int, w: int, l_coord: int = 0, device="cpu") -> torch.Tensor:
    """4D (t, h, w, l) ids for an image token grid, shape (h*w, 4).

    `l_coord` is 0 for the image being predicted and `-(1 + index)` for each
    reference. That integer is the ONLY thing distinguishing one reference
    from another -- there is no segment embedding and no separator token -- so
    a collision here silently merges two references into one.
    """
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(h),
                               torch.arange(w),
                               torch.tensor([l_coord])).to(torch.float32)
    ids[:, 1:3] = ids[:, 1:3] * IMAGE_ROPE_SCALE
    return ids.to(device)


def text_ids(seq_len: int, device="cpu") -> torch.Tensor:
    """4D ids for the text context, shape (seq_len, 4): text advances along L."""
    z = torch.arange(1)
    return torch.cartesian_prod(z, z, z, torch.arange(seq_len)).to(
        torch.float32).to(device)
