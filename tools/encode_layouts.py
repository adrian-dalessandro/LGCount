#!/usr/bin/env python3
"""Pre-encode layouts into contexts, so inference never loads the text encoder.

The text encoder is 8.3 GB of the ~20 GB footprint and its work finishes
before the transformer runs. Encoding ahead of time and saving the result
means a counting run never pays either its memory or its load time.

    python tools/encode_layouts.py --base_model ... \
        --layouts examples/lookalikes --out contexts.pt
    python demo.py --image x.jpg --context contexts.pt --key 13__Gala_Apple ...

A context is tied to the checkpoint's text layers and padding window, so
re-encode if you change either. The file records them, and loading checks.
"""
import argparse, glob, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lgcount import LGCounter, Layout                   # noqa: E402
from lgcount import config                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--lora", required=True,
                    help="needed only to resolve the recipe; the transformer "
                         "is never loaded")
    ap.add_argument("--layouts", required=True,
                    help="a directory of layout JSONs, or one file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    files = ([a.layouts] if a.layouts.endswith(".json")
             else sorted(glob.glob(os.path.join(a.layouts, "*__*.json"))))
    if not files:
        raise SystemExit(f"no layout JSONs under {a.layouts}")

    # low_memory so the transformer is never constructed here.
    counter = LGCounter(a.base_model, a.lora, device=a.device, low_memory=True)
    rec = counter.recipe

    layouts = {os.path.splitext(os.path.basename(f))[0]: Layout.from_json(f)
               for f in files}
    ctx = counter.precompute(layouts)
    torch.save({"format_version": config.FORMAT_VERSION,
                "text_layers": list(rec.text_layers),
                "text_pad_multiple": rec.text_pad_multiple,
                "text_max_seq": rec.text_max_seq,
                "contexts": ctx}, a.out)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if a.device == "cuda" else 0
    print("encoded %d layouts -> %s  (peak %.2f GiB)" % (len(ctx), a.out, peak))


if __name__ == "__main__":
    main()
