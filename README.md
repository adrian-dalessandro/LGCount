![banner](./banner.jpeg)



[![HuggingFace Demo](https://img.shields.io/badge/HuggingFace-Demo-yellow?style=for-the-badge&logo=huggingface&logoColor=yellow)](https://huggingface.co/spaces/adriano-dalessandro/lgcount) &nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2611.33344-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2611.33344) &nbsp;
[![Weights](https://img.shields.io/badge/download-weights-brightgreen?style=for-the-badge)](https://drive.google.com/drive/folders/1Yg328F3AFhar0_D9jE7coXFWfGqswWx2?usp=drive_link) &nbsp;
[![Data](https://img.shields.io/badge/download-lookalikes-blue?style=for-the-badge)](https://dalessandro.dev/datasets/lookalikes/) 

> [!NOTE]
> The results from the paper are simply what I could achieve given the project timeline and dataset constraints. I think the model has a much higher performance bound with more data and better loss functions. I strongly encourage people to explore extensions to this work 🙂


# 🧾 LGCount: Layout-Guided Zero-Shot Object Counting

This project uses a vision-language model, known as the prompt upsampler, to write a structured layout for a specific image specifying what to count, where, and what to ignore. It then uses this layout as conditioning for a diffusion model adapted into a single-step counter, which turns that layout into a density map (i.e. it integrates to the count). This repository currently only provides the inference path, but we will add more infrastructure over time. 

```python
from lgcount import LGCounter, upsample

imgf = "basket.jpg"
target_name = "strawberries"
lora_weight = "lgcount_e5c.safetensors"

# STAGE 1 -- a VLM looks at the photograph and writes the layout.
# It runs on YOUR machine from downloaded weights, but requires that you download QWEN3.8.
# Note, you can write your own artisanal layout by hand, should you wish.
layout, vlm_count, _ = upsample.upsample(imgf, target_name,
                                         vlm="qwen3.8-27b")

# STAGE 2 -- the counter turns that layout into a density map.
counter = LGCounter(base_model="path/to/flux-3-image-klein", lora_path=lora_weight)
pred = counter.count(imgf, layout, upsampler_count=vlm_count)
print(pred.count)          # 63.9
pred.density.sum()         # the same number; the map IS the prediction
```
To get the full effect, Stage 1 needs the Qwen3.8-27B weights (~52 GB) and a GPU to put them on; a hosted backend exists for when you have neither. The two stages are separate models joined by text, so you can supply the layout from anywhere — a harvested JSON, your own detector, another VLM.


## 🎬 Upsampler-Free Demo Options



Don't want to download an upsampler (like QWEN3.8) to test out LGCount? Don't worry! We have provided two options for experimenting with the underlying counter. In this case, **YOU** would be the upsampler 🙂. There are also example images and their prompts, which can be found under `examples/lookalikes/`, with `.json` files containing the layouts for each respective image (again, there will be more than one).

### Hugging Face Upsampler-Free Demo (Run it in a Hugging Face Space)
We have provided a (somewhat limited) Huggingface Space to demonstrate the Counter. You can find the link below:

&nbsp;&nbsp;[![Weights](https://img.shields.io/badge/HuggingFace-Demo-yellow?style=for-the-badge&logo=huggingface&logoColor=yellow)](https://huggingface.co/spaces/adriano-dalessandro/lgcount)

To use the interface, the simplest option is to add an image from `examples/lookalikes/` and the companion layout as a `.json` file, which can be placed where the red arrow points in the example below. This will auto-populate all of the fields. You can otherwise add your own layout and descriptions, but it's slightly time consuming to fill it out yourself and an upsampler tends to provide better descriptions!

> [!WARNING]
> Dense mixed scenes with very visually similar categories are a known limitation of our method and we don't claim to perfectly solve this under all settings. Sometimes, it requires tweaking the prompt a bit to get it working, so if your handcrafted layout doesn't work for the demo below when analyzing very hard scenes, give it a few tries with different naming conventions and descriptions! 

![banner](./asset_demo_demo.png)

### Upsampler-Free Demo Code (Run It yourself)

We provide a demo script for counter-only inference for 10 example images, each holding two or more visually similar categories, and we supply multiple layouts for each image to show how the counting model modifies the density map based on the layout. This script provides the simplest inference process from the paper, excluding more computationally expensive inference techniques like tiling.

```bash
python demo_lookalikes.py --base_model /path/to/flux-3-image-klein \
    --lora weights/lgcount_e5c.safetensors
```



## 🛠️ Install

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

The following weights, `lgcount_e5c.safetensors` and `lgcount.json`, may be downloaded from the following release link:

&nbsp;&nbsp;[![Weights](https://img.shields.io/badge/download-weights-brightgreen?style=for-the-badge&logo=googledrive)](https://drive.google.com/drive/folders/1Yg328F3AFhar0_D9jE7coXFWfGqswWx2?usp=drive_link)

Put both in `weights/`, or anywhere, so long as they stay **beside each other**. `weights/README.md` has the
checksum.

### 3. The Upsampler

We recommend downloading `Qwen3.8-27B`, which our paper found provided the best results across the tested datasets. You can download the weights with the huggingface-cli as follows:

```bash
# once, about 52 GB
huggingface-cli download Qwen/Qwen3.8-27B --local-dir qwen3.8-27b
```

If you don't want to download Qwen3.8-27B, you can also use a hosted paid API provider (you need available credits). We've provided a convenience script for this:

**Get a token.** At <https://huggingface.co/settings/tokens>, create one with permission to call Inference Providers.

**Give it to the tool.** Log in to the Hugging Face CLI:
```bash
huggingface-cli login # prompts, stores in ~/.cache/huggingface/token
```

**Run it.**
```bash
# just the layout, as JSON on stdout
python -m lgcount.upsample bowl.jpg "Jalapeno Pepper" --backend router
```


## 🔢 Layout Construction: Specifying What to Count

The simplest request is a class name, which becomes a layout covering the whole image:

```python
from lgcount.layout import full_frame
layout = full_frame("strawberries") # Writes the simplest possible valid layout
```

A fuller layout is better, since it says more. Rows carry a role, a box and a description:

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

Three roles exist. A **group** row bounds the region to count inside, a **target** row marks an example of the thing being counted, and a **distractor** row marks something that is not it. Note that the rows compose freely and in any order: a layout may give a region alone, targets with no region, or all three.

`examples/lookalikes/{fname}.json` is a complete one, and `Layout.from_json` loads it.

### Coordinates

Boxes are `[y1, x1, y2, x2]` on a 0–1000 canvas normalised **per axis**: y by the image height, x by the image width, independently. The encoding is aspect-invariant and carries no shape information.

Two things go wrong here and both are silent:

* the axis order is **y first**, which is the opposite of most detectors and of every VLM we tried. `layout.from_xyxy` converts.
* boxes are not pixels. `layout.from_pixels` converts.

Either mistake puts boxes in a corner, which reads as a model that cannot localise rather than as a unit error.

## 🧱 Extended Inference Procedures

### Tiling

A forward pass sees a fixed number of tokens whatever the image, so the binding quantity is objects per token. Tiling raises the token budget per unit of image. It helps dense scenes and hurts sparse ones, which is why the deployed system takes a median rather than always tiling.

```bash
python demo.py --image shelf.jpg --category markers --tile \
    --upsampler_count 480 --base_model ... --lora ...
```
`--upsampler_count` does two jobs: it is the third member of the median, and it is the signal that selects the grid. Without it there is no gate and the median reduces to the single pass.

`--tile` turns it on; the thresholds are not command-line arguments. The grid, the overlap, the two gates and the clamp are fitted constants that live in the checkpoint's recipe, because choosing your own silently changes the method. Override them explicitly if you are experimenting:

```python
LGCounter(base, adapter, tile_gate_5=250.0)
```

### Super-resolving the crops

Tiling magnifies a crop back to the training resolution, so the crop's own detail is the ceiling on what magnification recovers. FSC-147 ships only a
384px edition, so a 9x9 grid often asks Lanczos to invent detail that was
never in the file.

```bash
python demo.py --image shelf.jpg --category markers --tile \
    --upsampler_count 1400 --upscale_dir upscales/ ...
```

The directory is matched by basename, and a miss falls back to the original **per image** rather than failing, which is how the deployed system behaves. The reported results used SeedVR2 upscales pre-computed for **137 of the 1190** FSC-147 test images, the dense tail
where magnification has something to work with. They were not applied to the rest.

| what you run | how it relates to the paper |
|---|---|
| no `--upscale_dir` | matches on the ~88% of images that had no upscale; under-reproduces the dense tail |
| the released upscale directory | matches |
| a different super-resolver, or the same one on every image | a different system, not a better-resourced one |

To build that directory, see **`tools/precompute_upscales.md`**. It gives the exact model and arguments the paper used.

No live super-resolver is bundled. A released SR model is a dependency most users will not want, and whichever one you pick is a deviation anyway, so pre-computing is both lighter and more honest. `upscale.Upscaler` has the hook if you want to wire one in.

## 🧮 Memory
If you're under a memory constraint, you can try the following configurations. All three configurations give identical counts.

| you have | run it this way | peak (measured) |
|---|---|---|
| **24 GB or more** | nothing extra | 20.4 GiB |
| **16 GB** | add `--low_memory` | 12.4 GiB |
| **16 GB, many images** | `--context`, below | 12.4 GiB, no encoder load |

```bash
python demo.py --image 13.jpg --layout 13__Gala_Apple.json --low_memory ...
```

`--low_memory` frees the text encoder once captions are encoded, so encode them all before any forward pass. 12 GiB is the floor at full precision and below that needs quantisation, which changes the numerics.

Another strategy would be to do the text encoder's work upfront. Take the layout, pass it to the text encoder, save it as a `.pt` file, and then pass that `.pt` file to the counter directly:

```bash
# 1. loads ONLY the text encoder -- the transformer is never constructed
python tools/encode_layouts.py --base_model ... --lora ... \
    --layouts examples/lookalikes --out contexts.pt

# 2. loads ONLY the VAE and transformer
python demo.py --image 13.jpg --context contexts.pt --key 13__Gala_Apple ...
```

A key is the layout's filename without `.json`, so `13__Gala_Apple.json` becomes `--key 13__Gala_Apple`. One file holds as many as you like, and
since a context is per-layout rather than per-image, the same entry serves every image you pair that layout with.

## Reference: every argument

Three entry points. Anything not listed is not a flag.

### `demo.py` — count one image

| | | |
|---|---|---|
| `--image` | the photograph | |
| `--base_model` | FLUX.3 Image Klein checkpoint directory | [install](#1-the-backbone) |
| `--lora` | the adapter `.safetensors` | [install](#2-the-adapter) |
| `--layout` | a layout JSON | [layouts](#layout-construction-specifying-what-to-count) |
| `--category` | class name only; builds a full-frame layout | [layouts](#layout-construction-specifying-what-to-count) |
| `--tile` | the deployed tiled recipe | [tiling](#tiling) |
| `--upsampler_count` | median member **and** grid gate; `--tile` is weaker without it | [tiling](#tiling) |
| `--upscale_dir` | pre-computed super-resolved crops | [super-resolution](#super-resolving-the-crops) |
| `--low_memory` | never hold both models at once | [memory](#memory) |
| `--context` | pre-encoded contexts `.pt`; the text encoder never loads | [memory](#memory) |
| `--key` | which context inside that file | [memory](#memory) |
| `--save_density` | write the density map as `.npy` | |
| `--device` | default `cuda` | |

### `demo_lookalikes.py` — the 10 bundled examples

`--base_model`, `--lora`, `--low_memory`, `--context`, `--device` as above, plus:

| | |
|---|---|
| `--only` | run one photograph, by filename |
| `--save_maps` | directory to write the density maps into |

### `python -m lgcount.upsample` — Stage 1, layout JSON out

| | | |
|---|---|---|
| `image` `category` | positional: the photograph, and what to count | [upsampler](#3-the-upsampler) |
| `-o` | write to a file instead of stdout | |
| `--backend` | `local` (default) or `router` | [upsampler](#3-the-upsampler) |
| `--vlm` | directory of downloaded Qwen3.8-27B weights | [upsampler](#3-the-upsampler) |
| `--allow_download` | let `--vlm` be a hub id and fetch ~52 GB | |
| `--dtype` | `bfloat16` by default | |
| `--sample` | sample instead of greedy; the paper's harvest sampled | |
| `--hf_token` | `--backend router` only; prefer `$HF_TOKEN` | [upsampler](#3-the-upsampler) |
| `--broad` | superordinate used only in the negatives clause | |
| `--family` | `fullcount` (layout + count) or `full` | |
| `--raw` | also write the model's unparsed reply | |
| `--show_prompt` | print the request and exit, calling nothing | |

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
@article{d2026lgcount,
  title={LGCount: Layout-Guided Diffusion for Zero-Shot Object Counting},
  author={D'Alessandro, Adriano and Mahdavi-Amiri, Ali and Hamarneh, Ghassan},
  journal={arXiv:2611.33344},
  year={2026}
}
```
