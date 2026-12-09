# Weights

Two files belong here:

| file | what |
|---|---|
| `lgcount_e5c.safetensors` | the adapter, 653 MB, 526 tensors over 263 LoRA sites |
| `lgcount.json` | the recipe that goes with it (resolution, timestep, text layers, density transform, tiling thresholds) |

There is only one adapter. `e5c` is the identifier of the training run it
came from (`training_flux3_mix_E5C_Nov14_cleanneg_cold`, checkpoint 6000) —
the one the paper reports — and it is part of the filename so a second
release cannot quietly overwrite it. Nothing in the code looks for that
string: `--lora` takes whatever path you give it, and the recipe is found by
looking next to the adapter rather than by its name.

They are not in the repository. Download them from the link in the top-level
README and put both in this directory, or point `--lora` anywhere else and
keep `lgcount.json` beside it — the recipe is found by looking next to the
adapter, not by looking here.

```bash
python demo.py --image ../examples/lookalikes/13.jpg \
    --layout ../examples/lookalikes/13__Gala_Apple.json \
    --base_model checkpoints/flux-3-image-klein \
    --lora weights/lgcount_e5c.safetensors
```

The layout is real upsampler output shipped with the repository, so this
checks these two files against a known answer without needing a VLM.

The backbone is a separate, gated download
(`black-forest-labs/flux-3-image-klein-base`); see the top-level README.

## Checking what you downloaded

```
md5  c83d8b8e59cb417387cc2bcb8fc7c323
size 653436456 bytes
```

The loader also checks itself: it requires every adapter tensor to be filled,
and refuses to run on a partial match. A checkpoint that loads is the right
one.

## Licence

These weights are **not** covered by the repository's Apache-2.0 licence. See
`../WEIGHTS.md`: they are an adapter for FLUX.3 Image Klein, Black Forest
Labs' terms govern anyone running them, and additional restrictions apply on
surveillance, military use and discrimination.
