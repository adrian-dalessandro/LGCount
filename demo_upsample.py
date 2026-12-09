#!/usr/bin/env python3
"""DEMONSTRATION of the whole method on one photograph: class name in, count out.

This narrates both stages so you can see what each contributes. It is not
the tool for getting layouts -- that is `python -m lgcount.upsample`, which
prints JSON and does not need the counter installed.

    export HF_TOKEN=hf_...
    python demo_upsample.py --image bowl.jpg --category "Jalapeno Pepper" \
        --base_model /path/to/FLUX.3-Image-Klein \
        --lora weights/lgcount_e5c.safetensors --tile

Stage 1 (Qwen3.8-27B, hosted) writes a grounded layout and its own count;
Stage 2 (this repository) turns that layout into a density map. The two are
separate models joined by text, which is the point of the architecture --
see ARCHITECTURE.md.

TWO THINGS THIS COSTS YOU THAT demo.py DOES NOT.

  * MONEY. Every run is a billed inference request on your own Hugging Face
    token. Measured: about US$12 for 1,942 images at one call each
    (November 2026). Check current pricing before looping over a dataset.
  * DETERMINISM. Stage 1 samples at temperature 0.9, so two runs on one
    image give two layouts and two counts. Stage 2 is bit-deterministic.
    Harvest once with --save_layout and reuse it if you need a fixed number.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(HERE, "examples", "lookalikes", "upsampler_responses.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="the photograph. Omit only with --replay.")
    ap.add_argument("--category", required=True,
                    help='what to count, as you would say it: '
                         '"Granny Smith Apple", "strawberries"')
    ap.add_argument("--base_model", help="FLUX.3 Image Klein checkpoint dir")
    ap.add_argument("--lora", help="LGCount adapter weights")
    ap.add_argument("--backend", default="local",
                    choices=("local", "router"),
                    help="local runs YOUR copy of the weights and needs "
                         "--vlm; router sends the image to a hosted model "
                         "and bills your Hugging Face token")
    ap.add_argument("--vlm",
                    help="DIRECTORY of an already-downloaded Qwen3.8-27B, "
                         "for --backend local. Not a hub id: nothing here "
                         "downloads 52 GB for you. Get it once with "
                         "huggingface-cli download Qwen/Qwen3.8-27B "
                         "--local-dir qwen3.8-27b")
    ap.add_argument("--allow_download", action="store_true",
                    help="let transformers treat --vlm as a hub id and fetch "
                         "it into ~/.cache (~52 GB). Off by default.")
    ap.add_argument("--dtype", default="bfloat16",
                    help="bfloat16 needs ~52 GB; an FP8 checkpoint is ~29 GB "
                         "but is NOT what the paper measured")
    ap.add_argument("--sample", action="store_true",
                    help="sample instead of greedy decoding. Off by default, "
                         "so a local run is reproducible; the hosted harvest "
                         "sampled at 0.9, so --sample imitates it and neither "
                         "setting reproduces the other.")
    ap.add_argument("--hf_token",
                    help="--backend router only. Fine on a single-user "
                         "machine; on a shared one prefer $HF_TOKEN or "
                         "`huggingface-cli login`, because argv is "
                         "world-readable via /proc while the call runs. "
                         "Defaults to $HF_TOKEN, then the CLI's cache.")
    ap.add_argument("--broad", default="objects",
                    help='the superordinate used ONLY in the negatives '
                         'clause ("any X that are NOT <category>"). The '
                         'paper passed the literal string "objects", which '
                         'is the default; a real superordinate ("apples") '
                         'is untested.')
    ap.add_argument("--show_prompt", action="store_true",
                    help="print the exact text that would be sent, and exit. "
                         "Costs nothing and needs no token.")
    ap.add_argument("--family", default="fullcount", choices=("full",
                                                              "fullcount"),
                    help="fullcount asks for the layout AND the count in one "
                         "call, which is what the deployed pipeline does")
    ap.add_argument("--replay", metavar="SOURCE_FILE",
                    help="skip the API: recast a bundled response instead. "
                         "Takes a source_file from examples/lookalikes/"
                         "upsampler_responses.json")
    ap.add_argument("--save_layout",
                    help="write the layout JSON, so this call is reusable "
                         "and the number becomes reproducible")
    ap.add_argument("--save_response",
                    help="write the raw upsampler text, which is the only "
                         "record of what Stage 1 actually said")
    ap.add_argument("--layout_only", action="store_true",
                    help="stop after Stage 1; load no models")
    ap.add_argument("--tile", action="store_true",
                    help="the deployed recipe. Uses the upsampler's count "
                         "both as a median member and as the tiling gate.")
    ap.add_argument("--low_memory", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_density")
    a = ap.parse_args()

    from lgcount import upsample
    from lgcount.layout import render_caption

    if a.show_prompt:
        print("family    : %s" % a.family)
        print("prompt_sha: %s" % upsample.prompt_sha(a.family))
        print("category  : %r" % a.category)
        print("broad     : %r" % a.broad)
        print("-" * 72)
        print(upsample.prompt(a.category, a.broad, a.family))
        return 0

    # ---- Stage 1 --------------------------------------------------------
    if a.replay:
        bank = {r["source_file"]: r for r in json.load(open(BANK))}
        if a.replay not in bank:
            raise SystemExit("%s is not in the bundle. Have:\n  %s"
                             % (a.replay, "\n  ".join(sorted(bank))))
        r = bank[a.replay]
        text, W, H = r["text"], r["W"], r["H"]
        print("replaying a banked response: %s, asked as %r"
              % (a.replay, r["category"]))
        layout = upsample.layout_from_response(text, a.category, W, H)
        count = upsample.parse_count(text)
    else:
        if not a.image:
            ap.error("--image is required without --replay")
        # Refuse flags the chosen backend would silently drop; see the same
        # check in lgcount/upsample.main.
        ignored = (("hf_token",) if a.backend == "local"
                   else ("vlm", "dtype", "sample", "allow_download"))
        passed = [n for n in ignored if getattr(a, n) != ap.get_default(n)]
        if passed:
            ap.error("--backend %s ignores %s"
                     % (a.backend, ", ".join("--" + n for n in passed)))

        kw = dict(family=a.family, broad=a.broad)
        if a.backend == "local":
            print("stage 1: loading the upsampler from %s ..." % a.vlm,
                  flush=True)
            kw.update(vlm=a.vlm, dtype=a.dtype, do_sample=a.sample,
                      allow_download=a.allow_download)
        else:
            print("stage 1: asking the HOSTED model %s" % upsample.MODEL)
            print("  this uploads the image to a third party and is billed "
                  "to your Hugging Face token", flush=True)
            kw.update(token=a.hf_token)
        layout, count, r = upsample.upsample(
            a.image, a.category, backend=a.backend, **kw)
        text = r["text"]
        print("  %s backend, %.1f s, prompt %s, frame %dx%d"
              % (r["backend"], r["secs"], r["prompt_sha"], *r["size"]))
        if a.backend == "local":
            # Stage 2 wants the GPU. 52 GB of upsampler must not still be
            # sitting on it while the counter loads.
            upsample.free_local()

    g = layout.by_role("group")
    print("\nlayout: %d row(s) -- %d group, %d target, %d distractor"
          % (len(layout.rows), len(g), len(layout.by_role("target")),
             len(layout.by_role("distractor"))))
    if g:
        print("  region [y1 x1 y2 x2] on the 0-1000 canvas: %s"
              % [round(v, 1) for v in g[0].bbox])
    for row in layout.by_role("target")[:3]:
        print("  example  %-14s %s" % (row.id, row.desc[:60]))
    for row in layout.by_role("distractor")[:3]:
        print("  negative %-14s %s" % (row.id, row.desc[:60]))
    print("  upsampler's own count: %s"
          % ("none given -- no tiling gate and no median member"
             if count is None else count))

    if a.save_response:
        with open(a.save_response, "w") as fh:
            fh.write(text)
        print("  raw response -> %s" % a.save_response)
    if a.save_layout:
        with open(a.save_layout, "w") as fh:
            json.dump({"category": layout.category,
                       "rows": [{"id": r_.id, "role": r_.role,
                                 "bbox": r_.bbox, "desc": r_.desc}
                                for r_ in layout.rows]}, fh, indent=1)
        print("  layout -> %s   (reuse it: demo.py --layout %s)"
              % (a.save_layout, a.save_layout))

    print("\ncaption the counter will read:\n  %s"
          % render_caption(layout)[:300])

    if a.layout_only:
        return 0
    if not (a.image and a.base_model and a.lora):
        print("\n(stage 2 skipped: needs --image, --base_model and --lora)")
        return 0

    # ---- Stage 2 --------------------------------------------------------
    from lgcount import LGCounter
    print("\nstage 2: counting ...", flush=True)
    counter = LGCounter(a.base_model, a.lora, device=a.device,
                        low_memory=a.low_memory)
    pred = counter.count(a.image, layout, tile=a.tile, upsampler_count=count)
    print("\ncount: %.1f" % pred.count)
    if pred.untiled is not None:
        print("  untiled %.1f   tiled %.1f   grid %dx%d"
              % (pred.untiled, pred.tiled, pred.grid, pred.grid))
    if a.save_density:
        import numpy as np
        np.save(a.save_density, pred.density)
        print("  density -> %s (sums to %.1f)"
              % (a.save_density, pred.density.sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
