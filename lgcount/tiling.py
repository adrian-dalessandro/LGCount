"""Tiling, the per-tile clamp, and the median that combines them.

WHY TILING EXISTS. A forward pass sees a fixed number of tokens whatever the
image, so the binding quantity is objects per token. Tiling raises the token
budget per unit of image: each pass covers less of the scene with the same
tokens, bringing the count inside the pass back into the calibrated range.
It is not a resolution trick, and it is not free -- it helps dense scenes and
hurts sparse ones, which is why the median exists.

TWO THINGS ARE EASY TO GET WRONG HERE AND BOTH ARE SILENT.

  * CROP FROM THE SOURCE, NOT FROM THE RESIZED TENSOR. The path is
    source -> crop -> one Lanczos -> training resolution. Cropping an image
    that has already been resized down resamples twice and magnifies mush.
  * RE-EXPRESS THE BOXES. A layout's boxes are relative to the whole frame.
    Inside a tile they must be relative to the tile, or every row points
    somewhere else.

WHAT THIS MODULE DOES NOT DO. The deployed system additionally skips tiles
whose predicted occupancy is negligible, fits window geometry to the aspect
of the declared region, and optionally reads super-resolved crops from disk.
Those are refinements on top of what is here; see the README for the gap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lgcount.layout import CANVAS, Layout, Row


@dataclass
class Window:
    """A tile. `crop` is what the model sees, `own` is what it contributes.

    They differ because overlap grows the crop for context while the owned
    regions still tile the frame exactly, so no object is counted twice.
    """
    crop: tuple[float, float, float, float]      # y0, x0, y1, x1 in pixels
    own: tuple[float, float, float, float]


def windows(height: int, width: int, grid: int,
            overlap: float = 0.3,
            region: tuple[float, float, float, float] | None = None
            ) -> list[Window]:
    """A `grid` x `grid` cover of `region` (default: the whole frame)."""
    ry0, rx0, ry1, rx1 = region or (0.0, 0.0, float(height), float(width))
    th, tw = (ry1 - ry0) / grid, (rx1 - rx0) / grid
    pad_h, pad_w = th * overlap / 2.0, tw * overlap / 2.0
    out = []
    for i in range(grid):
        for j in range(grid):
            oy0, ox0 = ry0 + i * th, rx0 + j * tw
            own = (oy0, ox0, oy0 + th, ox0 + tw)
            crop = (max(ry0, oy0 - pad_h), max(rx0, ox0 - pad_w),
                    min(ry1, oy0 + th + pad_h), min(rx1, ox0 + tw + pad_w))
            out.append(Window(crop=crop, own=own))
    return out


def layout_for_crop(layout: Layout, crop, height: int, width: int) -> Layout:
    """The same layout, with boxes expressed relative to `crop`.

    Rows whose box falls entirely outside the crop are dropped: a negative
    that is not in this tile is not a negative for this tile, and leaving it
    in points the counter at nothing.
    """
    cy0, cx0, cy1, cx1 = crop
    ch, cw = max(1e-6, cy1 - cy0), max(1e-6, cx1 - cx0)
    rows = []
    for r in layout.rows:
        # Row boxes are on the 0-1000 canvas; move to pixels, then to the
        # crop's own 0-1000 canvas.
        y0 = r.bbox[0] / CANVAS * height
        x0 = r.bbox[1] / CANVAS * width
        y1 = r.bbox[2] / CANVAS * height
        x1 = r.bbox[3] / CANVAS * width
        if y1 <= cy0 or y0 >= cy1 or x1 <= cx0 or x0 >= cx1:
            continue
        nb = [(max(y0, cy0) - cy0) / ch * CANVAS,
              (max(x0, cx0) - cx0) / cw * CANVAS,
              (min(y1, cy1) - cy0) / ch * CANVAS,
              (min(x1, cx1) - cx0) / cw * CANVAS]
        rows.append(Row(id=r.id, role=r.role, bbox=nb, desc=r.desc))
    if not any(r.role == "group" for r in rows):
        # With the region gone the tile is the region.
        rows.insert(0, Row(id="group", role="group",
                           bbox=[0.0, 0.0, CANVAS, CANVAS],
                           desc=f"The {layout.category} in the scene."))
    return Layout(category=layout.category, rows=rows)


def clamp(tile_counts, tile_base, untiled_total, u: int = 2, eps: int = 16):
    """The per-tile clamp.

    A tile whose untiled estimate is below `eps` contributes that estimate
    rather than its tiled one. Magnifying a tile that holds almost nothing
    invents objects, and across a 9x9 grid those inventions dominate.
    `untiled_total < u` means the whole image is near-empty, where the tiled
    sum is the better reading.
    """
    if untiled_total < u:
        return float(sum(tile_counts))
    return float(sum(c if b >= eps else b
                     for c, b in zip(tile_counts, tile_base)))


def median3(upsampler_count, tiled, untiled) -> float:
    """The deployed combination. A missing upsampler count falls back to the
    untiled estimate, which reduces the median to that estimate rather than
    dropping the image."""
    third = untiled if upsampler_count is None else float(upsampler_count)
    return float(sorted([third, float(tiled), float(untiled)])[1])


def mass_in(dens: np.ndarray, own, crop) -> float:
    """The part of a tile's prediction that lies in the region it owns."""
    cy0, cx0, cy1, cx1 = crop
    oy0, ox0, oy1, ox1 = own
    h, w = dens.shape
    ch, cw = max(1e-6, cy1 - cy0), max(1e-6, cx1 - cx0)
    r0 = int(round((oy0 - cy0) / ch * h))
    r1 = int(round((oy1 - cy0) / ch * h))
    c0 = int(round((ox0 - cx0) / cw * w))
    c1 = int(round((ox1 - cx0) / cw * w))
    r0, c0 = max(0, r0), max(0, c0)
    r1, c1 = min(h, max(r0 + 1, r1)), min(w, max(c0 + 1, c1))
    return float(dens[r0:r1, c0:c1].sum())


def grid_for(upsampler_count, recipe) -> int:
    """Which grid the deployed gates select. 1 means do not tile."""
    if upsampler_count is None:
        return recipe.tile_grid
    if upsampler_count > recipe.tile_gate_9:
        return recipe.tile_grid_9
    if upsampler_count > recipe.tile_gate_5:
        return recipe.tile_grid_5
    return recipe.tile_grid
