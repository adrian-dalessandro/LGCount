#!/usr/bin/env python3
"""Count one image from a layout you already have.

THIS IS STAGE 2 ONLY. `--category` does NOT run the upsampler: it builds a
bare full-frame layout, which is the weakest thing the counter accepts -- no
examples, no negatives, and no way to ask for one of two lookalike
categories. For the deployed two-stage path, use demo_upsample.py, which
calls the VLM and feeds its layout and its count to this same counter.
"""
import argparse
import json

from lgcount import LGCounter, Layout
from lgcount.layout import full_frame
from lgcount.upscale import Upscaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--base_model", required=True,
                    help="FLUX.3 Image Klein checkpoint directory")
    ap.add_argument("--lora", required=True, help="LGCount adapter weights")
    ap.add_argument("--category",
                    help="a bare full-frame layout from a class name. NOT "
                         "the upsampler -- see demo_upsample.py for that.")
    ap.add_argument("--layout", help="a layout JSON; see examples/")
    ap.add_argument("--context",
                    help="a file from tools/encode_layouts.py. With this the "
                         "text encoder is never loaded at all.")
    ap.add_argument("--key", help="which context in that file")
    ap.add_argument("--low_memory", action="store_true",
                    help="never hold the text encoder and the transformer at "
                         "once: encode first, free, then load the transformer")
    ap.add_argument("--tile", action="store_true",
                    help="run the deployed recipe: a clamped tiled pass and "
                         "the median of it, the single pass and the "
                         "upsampler count. Thresholds come from the "
                         "checkpoint's recipe, not from the command line.")
    ap.add_argument("--upsampler_count", type=float, default=None,
                    help="the upsampler's own estimate. It is the third "
                         "member of the median AND the signal that selects "
                         "the grid; without it neither applies.")
    ap.add_argument("--upscale_dir",
                    help="directory of pre-computed super-resolved images, "
                         "matched by basename. What the paper used, on 137 "
                         "of the 1190 FSC-147 test images. A miss falls back "
                         "to the original.")
    ap.add_argument("--save_density", help="write the density map as .npy")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not (a.category or a.layout or a.context):
        ap.error("give --category, --layout or --context")
    if a.context and not a.key:
        ap.error("--context needs --key")

    layout = (Layout.from_json(a.layout) if a.layout
              else full_frame(a.category) if a.category else None)
    counter = LGCounter(a.base_model, a.lora, device=a.device,
                        low_memory=a.low_memory)
    ctx = None
    if a.context:
        from lgcount import config
        store = config.load_contexts(a.context, counter.recipe)
        if a.key not in store:
            ap.error("%s has no context %r (have %d)"
                     % (a.context, a.key, len(store)))
        ctx = store[a.key]
    up = Upscaler(directory=a.upscale_dir) if a.upscale_dir else None
    if up is not None and not a.tile:
        print("note: --upscale_dir only affects tiling; add --tile")
    pred = counter.count(a.image, layout, tile=a.tile,
                         upsampler_count=a.upsampler_count, upscaler=up,
                         context=ctx)

    print(f"count: {pred.count:.1f}")
    if pred.untiled is not None:
        print(f"  untiled {pred.untiled:.1f}   tiled {pred.tiled:.1f}"
              f"   grid {pred.grid}x{pred.grid}")
        if up is not None:
            print("  " + up.report())
        if a.upsampler_count is None:
            print("  no --upsampler_count: no gate, and the median reduced "
                  "to the untiled pass")
    print(f"caption: {pred.caption[:160]}...")
    if a.save_density:
        import numpy as np
        np.save(a.save_density, pred.density)
        print(f"density -> {a.save_density}  (sums to {pred.density.sum():.1f})")


if __name__ == "__main__":
    main()
