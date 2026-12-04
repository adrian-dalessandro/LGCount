
![banner](./banner.jpeg)

[![arXiv](https://img.shields.io/badge/arXiv-2611.33344-b31b1b.svg)](https://arxiv.org/abs/2611.33344) &nbsp;
[![Weights](https://img.shields.io/badge/download-weights-brightgreen)](https://drive.google.com/drive/folders/1Yg328F3AFhar0_D9jE7coXFWfGqswWx2?usp=drive_link) &nbsp;
[![Data](https://img.shields.io/badge/download-lookalikes-blue)](https://dalessandro.dev/datasets/lookalikes/) 

> [!NOTE]
> The results from the paper are simply what I could achieve given the project timeline and dataset constraints. I think the model has a much higher performance bound with more data and better loss functions. I strongly encourage people to explore extensions to this work 🙂 


# LGCount: Layout-Guided Diffusion for Zero-Shot Object Counting

This project uses a vision-language model, known as the the prompt upsampler, to write a structured layout for a specific image specifying what to count, where, and what to ignore. It then uses this layout as conditioning for a diffusion model adapted into a single-step counter, which turns that layout into a density map (i.e. it integrates to the count). This repository currently only provides the inference path, but we will add more infrastructure over time. 

```python
from lgcount import LGCounter, upsample

imgf = "basket.jpg"
target_name = "strawberries"
lora_weight = "lgcount.safetensors"

# STAGE 1 -- a VLM looks at the photograph and writes the layout.
# It runs on YOUR machine from downloaded weights, but requires that you download QWEN3.8.
# Note, you can write your own artisanal layout by hand, should you wish.
layout, vlm_count, _ = upsample.upsample(imgf, target_name,
                                         vlm="qwen3.8-27b")

# STAGE 2 -- the counter turns that layout into a density map.
counter = LGCounter(base_model="path/to/flux-3-image-klein", lora=lora_weight)
pred = counter.count(imgf, layout, upsampler_count=vlm_count)
print(pred.count)          # 63.9
pred.density.sum()         # the same number; the map IS the prediction
```
To get the full effecti, Stage 1 needs the Qwen3.8-27B weights (~52 GB) and a GPU to put them on; a hosted backend exists for when you have neither. The two stages are separate
models joined by text, so you can supply the layout from anywhere — a
harvested JSON, your own detector, another VLM. The weakest layout the
counter accepts is a bare class name over the whole frame:


## Demo Code
Running the code below demonstrates a counter-only inference step for 10 provided example images, each holding two or more visually similar
categories. Rather than requiring you to download an upsampler (like QWEN3.8), we supply more than one layout for each image to show how the counting model modifies the density map based on the layout. This script provides the simplest inference process from the paper, excluding more computationally expensive inference techniques like tiling.
```bash
python demo_lookalikes.py --base_model /path/to/flux-3-image-klein \
    --lora weights/lgcount_e5c.safetensors
```

These example images and their prompts can be found under `examples/lookalikes/`, with `.json` files containing the layouts for each respective image (again, there will be more than one).

## Install

The basic setup is outlined below. We have only tested this with Python 3.11, which is what `diffusers` 0.42+ requires. You will also need checkpoints for the backbone, the adapter, and possibly a VLM (we use QWEN3.8).

First, install the requirements:

```bash
pip install -r requirements.txt
```

### 1. The backbone

FLUX.3 Image Klein, from Black Forest Labs. It is **gated**, so you will need to accept the FLUX Kommunity License on the model page, then log in and download.

```bash
huggingface-cli login
huggingface-cli download black-forest-labs/flux-3-image-klein-base \
    --local-dir checkpoints/flux-3-image-klein
```

This is about 20 GB. You should end up with `vae/`, `transformer/` and `text_encoder/` subfolders and those three names are what `LGCounter` expects, and they can be overridden through the recipe's `subfolders` if your copy is laid out differently.

### 2. The adapter

The following weights, `lgcount_e5c.safetensors` and `lgcount.json`, may be download from the following release link:

&nbsp;&nbsp;[![Weights](https://img.shields.io/badge/download-weights-brightgreen?style=for-the-badge&logo=googledrive)](https://drive.google.com/drive/folders/1Yg328F3AFhar0_D9jE7coXFWfGqswWx2?usp=drive_link)

Put both in `weights/`, or anywhere, so long as they stay **beside each other**. `weights/README.md` has the
checksum.

### Then

```bash
python demo.py --image basket.jpg --category strawberries \
    --base_model checkpoints/flux-3-image-klein \
    --lora weights/lgcount_e5c.safetensors
```

### Configuration

A handful of values have to match the checkpoint exactly: the adapter rank
and targets, the resolution, the timestep, which text-encoder layers are
stacked, and the density transform. None is a tunable, and getting one wrong
gives a model that loads, runs, and is quietly wrong.

You do not set them. They are resolved per checkpoint, in this order:

1. **what the weights encode.** Rank and the target module list are read off
   the adapter state dict, so they cannot drift from the file.
2. **`lgcount.json` beside the adapter**, for what weights cannot say
   (resolution, timestep, text layers, density transform). `examples/lgcount.json`
   is the released one.
3. **the documented defaults** in `lgcount/config.py`, reached only when
   neither of the above speaks.

If the weights and the sidecar disagree, loading stops rather than picking
one. A sidecar from a newer format version is refused rather than read under
older rules. Anything can still be forced for an experiment:

```python
LGCounter(base, adapter, resolution=(384, 512))
```

## Specifying what to count

The simplest request is a class name, which becomes a layout covering the
whole image:

```python
from lgcount.layout import full_frame
layout = full_frame("strawberries")
```

A fuller layout says more. Rows carry a role, a box and a description:

```python
from lgcount import Layout
from lgcount.layout import Row, from_pixels

layout = Layout("female mallards", [
    Row("g",  "group",      from_pixels([120, 40, 980, 610], w, h),
        "The flock on the sandy bank."),
    Row("t1", "target",     from_pixels([300, 90, 360, 150], w, h),
        "Small mottled brown duck with orange legs."),
    Row("n1", "distractor", from_pixels([400, 200, 900, 700], w, h),
        "Large white Mute Swan; not a mallard."),
])
```

Three roles exist. A **group** row bounds the region to count inside, a
**target** row marks an example of the thing being counted, and a
**distractor** row marks something that is not it. Rows compose freely: a
layout may give a region alone, targets with no region, or all three.

`examples/layout_mallard.json` is a complete one, and `Layout.from_json`
loads it.

### Coordinates

Boxes are `[y1, x1, y2, x2]` on a 0–1000 canvas normalised **per axis**: y by
the image height, x by the image width, independently. The encoding is
aspect-invariant and carries no shape information.

Two things go wrong here and both are silent:

* the axis order is **y first**, which is the opposite of most detectors and
  of every VLM we tried. `layout.from_xyxy` converts.
* boxes are not pixels. `layout.from_pixels` converts.

Either mistake puts boxes in a corner, which reads as a model that cannot
localise rather than as a unit error.

## Getting layouts from a VLM

Any model that can name objects and draw boxes can write a layout. We used
Qwen3.8-27B for the paper's numbers; the counter also reads layouts from
models it was never trained against, at some cost (see the paper).

Whatever the source, convert its boxes into the convention above. The
conventions we have measured:

| source | order | range |
|---|---|---|
| Qwen3.8 `bbox_2d` | `[x1,y1,x2,y2]` | 0–1000, per axis |
| InternVL3.5 (`<ref>` prompt) | `[x1,y1,x2,y2]` | 0–1000, per axis |
| FLUX.3 upsampler | `[y1,x1,y2,x2]` | 0–1000, per axis |

Decide normalised versus pixel by impossibility, never by a threshold: a
coordinate larger than the image must be normalised, one above 1000 must be
pixels. A fixed cutoff is unsound because a normalised box on a large image
stays below any cutoff you pick.

## What this repository does not include

* **Training.** The adapter, the loss terms and the synthetic counterfactual
  pipeline are described in the paper's supplementary material.
* **The upsampler.** Bring your own layout, or your own VLM.

## Tiling

A forward pass sees a fixed number of tokens whatever the image, so the
binding quantity is objects per token. Tiling raises the token budget per
unit of image. It helps dense scenes and hurts sparse ones, which is why the
deployed system takes a median rather than always tiling.

```bash
python demo.py --image shelf.jpg --category markers --tile \
    --upsampler_count 480 --base_model ... --lora ...
```

`--tile` turns it on; the thresholds are not command-line arguments. The
grid, the overlap, the two gates and the clamp are fitted constants that live
in the checkpoint's recipe, because choosing your own silently changes the
method. Override them explicitly if you are experimenting:

```python
LGCounter(base, adapter, tile_gate_5=250.0)
```

`--upsampler_count` does two jobs: it is the third member of the median, and
it is the signal that selects the grid (above 400 a 5x5, above 1000 a 9x9).
Without it there is no gate and the median reduces to the single pass, so the
result is the untiled column of the paper's ladder.

### Super-resolving the crops

Tiling magnifies a crop back to the training resolution, so the crop's own
detail is the ceiling on what magnification recovers. FSC-147 ships only a
384px edition, so a 9x9 grid often asks Lanczos to invent detail that was
never in the file.

```bash
python demo.py --image shelf.jpg --category markers --tile \
    --upsampler_count 1400 --upscale_dir upscales/ ...
```

The directory is matched by basename, and a miss falls back to the original
**per image** rather than failing, which is how the deployed system behaves.

**This is the part most likely to make your numbers differ from the paper,
so state what you did.** The reported results used SeedVR2 upscales
pre-computed for **137 of the 1190** FSC-147 test images, the dense tail
where magnification has something to work with. They were not applied to the
rest.

| what you run | how it relates to the paper |
|---|---|
| no `--upscale_dir` | matches on the ~88% of images that had no upscale; under-reproduces the dense tail |
| the released upscale directory | matches |
| a different super-resolver, or the same one on every image | a different system, not a better-resourced one |

To build that directory, see **`tools/precompute_upscales.md`**. It gives the
exact model and arguments the paper used: SeedVR2-3B (Apache-2.0) at
`--res_h 1466 --res_w 2000 --seed 666`, which targets a geometric mean of
1712 rather than a fixed scale factor.

No live super-resolver is bundled. A released SR model is a dependency most
users will not want, and whichever one you pick is a deviation anyway, so
pre-computing is both lighter and more honest. `upscale.Upscaler` has the
hook if you want to wire one in.

## Memory

Almost all of it is weights. Measured at batch 1:

| component | |
|---|---|
| transformer | 11 GB |
| text encoder | 8.3 GB |
| VAE + adapter | < 1 GB |

| configuration | peak (measured) | fits |
|---|---|---|
| default | **20.44 GiB** | 24 GB card |
| `--low_memory` / `--context` | **12.36 GiB** | 16 GB card |

Both give identical counts: across the same images the default and
`--low_memory` agreed to five decimal places, so the saving costs nothing in
accuracy.

The text encoder is 41% of that, for work that finishes before the
transformer runs, so there are two ways to not pay for it:

```bash
# encode once, then never load the text encoder again
python tools/encode_layouts.py --base_model ... --lora ... \
    --layouts examples/lookalikes --out contexts.pt

python demo.py --image 13.jpg --context contexts.pt --key 13__Gala_Apple ...
python demo_lookalikes.py --context contexts.pt ...        # all 23 at once

# or encode on the fly and free it before the transformer loads
python demo.py --image 13.jpg --layout ... --low_memory ...
```

Both make the peak the larger of the two models rather than their sum.
`--context` additionally skips the encoder's load time entirely.

Under `--low_memory` the encoder is freed once the captions are encoded, so
**every caption has to be encoded before any forward pass**. `count_many()`
does both phases for you and is the supported path; `count()` is for
one-offs. A per-image loop under `--low_memory` will raise rather than
silently reload.

## Reproducing

The caption grammar in `layout.render_caption` is part of the model. The
counter was trained on one phrasing, and the same boxes rendered differently
are a different conditioning signal. If you change it, measure the change.

```bash
python demo.py --image basket.jpg --category strawberries \
    --base_model path/to/flux-3-image-klein --lora lgcount.safetensors
```

Known-answer tests for the parts that fail silently — latent packing,
the density transform, the coordinate conversion, and whether the prose tags
resolve to table rows:

```bash
python -m pytest tests/
```

## Licence

The **code** is Apache-2.0 (`LICENSE`).

The **weights** are not. LGCount is a low-rank adapter for FLUX.3 Image
Klein, which makes it a *Derivative* under the **FLUX Kommunity License**
(`FLUX_KOMMUNITY_LICENSE.md`), and that licence's restrictions pass to it.

In short: non-commercial use, with a carve-out letting you use the *Outputs*
commercially if you and your affiliates earn under US$5M a year. Military
purposes, surveillance including research relating to it, and biometric
processing are prohibited by the backbone's licence, not merely by ours.
`WEIGHTS.md` summarises it and adds two narrower restrictions of our own;
`NOTICE.md` carries the attribution the licence requires.

## Citation

```bibtex
@inproceedings{lgcount,
  title     = {LGCount: Layout-Guided Diffusion for Zero-Shot Object Counting},
  booktitle = {CVPR},
  year      = {2027}
}
```
