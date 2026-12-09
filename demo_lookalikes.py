#!/usr/bin/env python3
"""Count the same photograph twice, as two different categories.

This is the claim the method exists for. Each photograph below contains two
or more visually similar categories at once. The pixels never change; only
the layout does, and the counter returns a different density map for each.

    python demo_lookalikes.py --base_model ... --lora weights/lgcount_e5c.safetensors

Add --save_maps to write the density maps alongside, which is where you see
that the counts differ because the MASS MOVED, not because a scalar changed.
"""
import argparse
import json
import os

from lgcount import LGCounter, Layout

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "examples", "lookalikes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", help="run one photograph by filename")
    ap.add_argument("--low_memory", action="store_true",
                    help="never hold the text encoder and transformer at once")
    ap.add_argument("--context",
                    help="contexts from tools/encode_layouts.py. With this "
                         "the text encoder is never loaded at all.")
    ap.add_argument("--save_maps", help="directory for the density maps")
    a = ap.parse_args()

    index = json.load(open(os.path.join(HERE, "index.json")))
    if a.only:
        index = [e for e in index if e["image"] == a.only]
        if not index:
            raise SystemExit(f"no example named {a.only}")

    counter = LGCounter(a.base_model, a.lora, device=a.device,
                        low_memory=a.low_memory)
    if a.save_maps:
        os.makedirs(a.save_maps, exist_ok=True)

    # Two phases, so --low_memory works: every caption is encoded before any
    # forward pass, then the encoder is freed.
    work, labels = [], []
    for e in index:
        image = os.path.join(HERE, e["image"])
        for i, q in enumerate(e["queries"]):
            work.append((image, Layout.from_json(os.path.join(HERE, q["layout"]))))
            labels.append((e["image"][:42] if i == 0 else "", q, i == 0))

    if a.context:
        from lgcount import config
        store = config.load_contexts(a.context, counter.recipe)
        keys = [os.path.splitext(q["layout"])[0] for _, q, _ in labels]
        missing = [k for k in keys if k not in store]
        if missing:
            raise SystemExit("%s is missing %d context(s), e.g. %r"
                             % (a.context, len(missing), missing[0]))
        preds = [counter.count(img, lay, context=store[k])
                 for (img, lay), k in zip(work, keys)]
    else:
        preds = counter.count_many(work)

    print(f"{'photograph':<44} {'asked for':<26} {'count':>8}")
    print("-" * 80)
    for (label, q, first), pred in zip(labels, preds):
        if first and label != labels[0][0]:
            print()
        print(f"{label:<44} {q['category']:<26} {pred.count:>8.1f}")
        if a.save_maps:
            import numpy as np
            stem = os.path.splitext(q["layout"])[0]
            np.save(os.path.join(a.save_maps, stem + ".npy"), pred.density)


if __name__ == "__main__":
    main()
