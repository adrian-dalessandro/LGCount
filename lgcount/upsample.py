"""Stage 1: a photograph and a class name become a grounded layout.

THE COUNTER DOES NOT DO THIS. The method is two models with a text interface
between them (`ARCHITECTURE.md`):

    STAGE 1  a vision-language model writes a LAYOUT -- which region to count
             inside, a few examples of the target, and its own negatives.
             It does the semantics, including the fine-grained call.
    STAGE 2  the counter turns that layout into a calibrated density map.
             It does not need to know what a quail egg is.

This module is Stage 1: **Qwen3.8-27B**, run EITHER from weights you
downloaded (`ask_local`, the default -- nothing leaves your machine, nothing
is billed, decoding is greedy so it repeats) OR through the Hugging Face
router (`ask_router` -- which uploads your image
to a third-party provider and bills your token).
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.request

from lgcount.layout import Layout, Row, singular, _stem
from lgcount import vlm_roles

ROUTER = "https://router.huggingface.co/v1/chat/completions"
MODEL = "Qwen/Qwen3.8-27B:novita"

# The deployed sampling parameters. Recorded so an end-to-end number is
# attributable; see note 2 above.
TEMPERATURE = 0.9
TOP_P = 0.95
MAX_TOKENS = 3072

# How many exemplars and negatives reach the layout.
MAX_EXEMPLARS = 6
MAX_NEGATIVES = 8


def _prompt_full(cname: str, broad: str) -> str:
    """The layout request, VERBATIM.

    * **"Describe the objects" first** -- describing is the thing every VLM
      does well, and it primes the rest.
    * **"If there are %s"** -- conditional, not asserted, so the model has a
      way to say no instead of inventing.
    * **"up to SIX"** -- "a box for EACH" made the model attempt 108 quail
      eggs, produce 63, and say in its own reasoning that enumerating them
      all was impractical. Completeness is the COUNTER's job.
    * **the `role` field** -- one of three distinct roles
    * **group box and negatives in the SAME call** -- the whole formula comes
      from one generation, so the parts cannot disagree with each other.
    """
    c = cname
    return (
        "Describe the objects in this image. If there are %s, give a "
        "bounding box for up to SIX individual %s -- the ones you can "
        "localise most confidently, spread across the image, not all of "
        "them -- and one group box around the whole cluster of %s. Identify "
        "any distractor objects as negatives, in particular any %s that are "
        "NOT %s. Label every box with a role: \"target\" for one individual "
        "%s, \"group\" for the cluster box, \"distractor\" for anything "
        "that is not %s. For every box give a confidence of high, med or "
        'low. Output ONLY JSON: [{"bbox_2d": [x1,y1,x2,y2], "desc": "<what '
        'it looks like>", "role": "target|group|distractor", '
        '"confidence": "high|med|low"}].'
        % (c, c, c, broad, c, c, c))


def _prompt_fullcount(cname: str, broad: str) -> str:
    """`full`, plus the total count in the same generation.

    Stage 1 used to be TWO calls per image: this one for the layout, and a second for the magnitude. Asking for both at once halves the requests, the wall time and the
    spend. The count is requested AFTER the JSON so box selection is not displaced by counting reasoning, and on its own line so it parses with a regex rather than by
    reading the JSON.
    """
    return (_prompt_full(cname, broad) +
            " Then, on a NEW LINE AFTER the JSON, state the total number of "
            "%s visible in the whole image -- not just the ones you boxed -- "
            "as exactly: COUNT: <integer>. Scan the image systematically to "
            "reach that total." % cname)


FAMILIES = {"full": _prompt_full, "fullcount": _prompt_fullcount}
DEFAULT_FAMILY = "fullcount"


def prompt(category: str, broad: str = "objects",
           family: str = DEFAULT_FAMILY) -> str:
    """The deployed Stage-1 request. """
    if family not in FAMILIES:
        raise ValueError("unknown prompt family %r; have %s"
                         % (family, sorted(FAMILIES)))
    return FAMILIES[family](category, broad)


def prompt_sha(family: str = DEFAULT_FAMILY) -> str:
    """The identity of a prompt family, as the harvest records stamp it.

    Twelve hex characters of the sha1 of the template with its slots
    unfilled, so it is a property of the PROMPT and not of the image.
    """
    import hashlib
    return hashlib.sha1(
        prompt("<cls>", "<broad>", family).encode()).hexdigest()[:12]


def parse_count(text: str):
    """-> int or None. The tagged form first, the last bare integer second."""
    t = str(text or "")
    m = re.findall(r"COUNT:\s*([\d,]+)", t)
    if m:
        return int(m[-1].replace(",", ""))
    tail = t.strip().split("\n")[-1] if t.strip() else ""
    m2 = re.findall(r"\b(\d{1,6})\b", tail)
    return int(m2[-1]) if m2 else None


def _token(explicit=None):
    """A Hugging Face token, from the argument, the env, or the CLI's cache."""
    if explicit:
        return explicit
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        return open(p).read().strip()
    raise RuntimeError(
        "no Hugging Face token. Set HF_TOKEN, or run `huggingface-cli login`. "
        "Stage 1 is a hosted call and is billed to your account.")


def ask_router(image_path: str, category: str, token=None, model=MODEL,
               broad="objects", family=DEFAULT_FAMILY, timeout=600,
               attempts=8) -> dict:
    """Ask a HOSTED copy. -> {"text", "size", "secs", ...} or raises.

    THIS SENDS YOUR IMAGE TO A THIRD PARTY AND BILLS YOU FOR IT. The default
    model string routes through Hugging Face to Novita, an external GPU
    provider; your token authenticates and pays. Nothing is downloaded and
    the photograph leaves your machine. `ask_local` is the default for good
    reason -- this exists because it is what produced the paper's numbers.

    The retry ladder is long because the router returned 503 on 74 of 84
    calls one afternoon, and a dropped harvest costs real money to redo.
    401 and 403 break out immediately: they are never transient, and
    retrying a bad token eight times with backoff costs 331 s per image and
    cannot succeed.
    """
    tok = _token(token)
    with open(image_path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    body = {"model": model, "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE, "top_p": TOP_P,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": prompt(category, broad, family)}]}]}
    last, t0 = "", time.time()
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                ROUTER, data=json.dumps(body).encode(),
                headers={"Authorization": "Bearer " + tok,
                         "Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            msg = r["choices"][0]["message"]
            # THE FRAME THIS BACKEND SENT. The file's bytes went up
            # unchanged, EXIF tag and all, so the raw `.size` is what the
            # harvest recorded and what every published number was parsed
            # against. See `upsample`.
            from PIL import Image
            with Image.open(image_path) as im:
                size = im.size
            return {"text": msg.get("content") or "",
                    "think": msg.get("reasoning_content"),
                    "model": model, "category": category,
                    "image": image_path, "family": family, "size": size,
                    "backend": "router",
                    "prompt_sha": prompt_sha(family),
                    "secs": round(time.time() - t0, 1)}
        except Exception as e:                       # noqa: BLE001
            last = str(e)[:200]
            if "401" in last or "403" in last:
                break
            if attempt < attempts - 1:
                time.sleep(min(60, 10 * (attempt + 1)))
    raise RuntimeError("upsampler call failed after %d attempt(s): %s"
                       % (attempt + 1, last))


# Loading a 52 GB model per image would be absurd, so keep it. Keyed on the
# directory AND the dtype, because asking for the same path in fp8 and in
# bf16 is asking for two different models.
_LOADED = {}


def load_local(model_dir: str, dtype="bfloat16", device_map="auto",
               allow_download=False):
    """Load the upsampler onto your own GPU(s). Cached per (dir, dtype).

    `model_dir` IS A DIRECTORY ON DISK, and by default it must already
    exist. Nothing here downloads 52 GB behind your back.

    That default is deliberate rather than fussy. `from_pretrained` accepts
    either a local path OR a hub repo id, and silently fetches the latter --
    so a plausible typo, `vlm="Qwen/Qwen3.8-27B"` instead of the directory
    you unpacked it into, starts a 52 GB download into
    `~/.cache/huggingface` with no prompt. On a metered connection, or a
    home directory near quota, that is a bad afternoon. Pass
    `allow_download=True` when you actually mean it.

    MEMORY, MEASURED: the bf16 checkpoint is ~52 GB on disk and wants an
    80 GB card or two 40 GB ones; the FP8 checkpoint is ~29 GB and fits one
    40 GB card. Stage 1 and Stage 2 never have to be resident together --
    write the layouts, free this, then count -- so the budget is the larger
    of the two, not the sum.

    FP8 IS NOT WHAT THE PAPER MEASURED. It changes the numerics, and the
    layouts it writes have not been compared against the bf16 ones.
    """
    # CHECK THE ARGUMENT BEFORE IMPORTING ANYTHING HEAVY. Written the other
    # way round, a mistyped path reports `No module named 'torch'` on a
    # machine that was never going to run the model anyway, and the useful
    # message below is unreachable.
    if not allow_download and not os.path.isdir(model_dir):
        raise FileNotFoundError(
            "no such directory: %r\n"
            "`vlm=` is a directory of already-downloaded weights, not a hub "
            "id. Fetch them once:\n"
            "    huggingface-cli download Qwen/Qwen3.8-27B "
            "--local-dir qwen3.8-27b\n"
            "then pass vlm='qwen3.8-27b'. About 52 GB; an FP8 build is "
            "about 29 GB and changes the numerics.\n"
            "Pass allow_download=True to let transformers fetch a hub id "
            "into ~/.cache instead, or backend='router' to call a hosted "
            "copy and download nothing." % (model_dir,))

    import torch
    key = (os.path.abspath(model_dir), str(dtype))
    if key in _LOADED:
        return _LOADED[key]
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as _Auto
    except ImportError as e:                                   # pragma: no cover
        raise RuntimeError(
            "transformers is too old for an image-text-to-text auto class; "
            "upgrade it, or use backend='router'") from e

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    kw = {"device_map": device_map, "trust_remote_code": True}
    if dtype:
        kw["torch_dtype"] = getattr(torch, dtype) if isinstance(dtype, str) \
            else dtype
    model = _Auto.from_pretrained(model_dir, **kw)

    bad = sorted({str(v) for v in (getattr(model, "hf_device_map", None)
                                   or {}).values()
                  if str(v) in ("cpu", "disk", "meta")})
    if bad:
        import warnings
        warnings.warn(
            "the upsampler is offloaded to %s -- it will run roughly 36x "
            "slower than it should, and any timing you take is meaningless. "
            "Use a larger card, more of them, or the FP8 checkpoint." % bad,
            RuntimeWarning, stacklevel=2)
    _LOADED[key] = (proc, model)
    return proc, model


def free_local():
    """Drop the upsampler so Stage 2 can have the GPU."""
    import gc
    _LOADED.clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:                                          # pragma: no cover
        pass


def ask_local(image_path: str, category: str, model_dir: str,
              broad="objects", family=DEFAULT_FAMILY,
              dtype="bfloat16", device_map="auto", allow_download=False,
              max_pixels=1536 * 1536, max_new_tokens=3072,
              do_sample=False, temperature=None, top_p=None,
              seed=0) -> dict:
    """Ask YOUR OWN copy. -> {"text", "size", "secs", ...}.

    Nothing leaves the machine and nothing is billed. This is the default.

    GREEDY BY DEFAULT, SO IT IS REPRODUCIBLE. The hosted path samples at
    temperature 0.9 because that is what the harvest did, and it therefore
    gives a different layout every call. Here `do_sample=False` means the
    same image and category return the same layout every time, which is
    almost always what you want from a released tool.
    """
    # LOAD FIRST, AND THEREFORE VALIDATE FIRST. `load_local` checks the
    # directory before it imports anything heavy; importing torch up here
    # instead puts a `No module named 'torch'` in front of that check and
    # buries the message that says what to do.
    proc, model = load_local(model_dir, dtype=dtype, device_map=device_map,
                             allow_download=allow_download)

    import torch
    from PIL import Image, ImageOps

    # DECODE IT OURSELVES, SO WE KNOW THE FRAME. Unlike the router -- which
    # gets the file's bytes and resolves EXIF somewhere we cannot see -- here
    # the model is handed a decoded, UPRIGHT image, so the frame it indexes
    # is this one and `exif_transpose` is correct rather than a guess.
    pil = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = pil.size
    if max_pixels and w * h > max_pixels:
        f = (max_pixels / float(w * h)) ** 0.5
        pil = pil.resize((max(1, int(w * f)), max(1, int(h * f))),
                         Image.LANCZOS)
    sent = pil.size          # what the model actually saw; parse against it

    msgs = [{"role": "user",
             "content": [{"type": "image", "image": pil},
                         {"type": "text",
                          "text": prompt(category, broad, family)}]}]
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt").to(model.device)

    gen_kw = {"do_sample": False}
    if do_sample:
        # SEED PER REQUEST, NOT PER RUN. Seeding once at import makes every
        # image's answer depend on how many ran before it, so re-running one
        # image silently changes it and the run stops matching itself.
        torch.manual_seed(seed)
        gen_kw = {"do_sample": True, "temperature": temperature or 0.9,
                  "top_p": top_p or 0.95}

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             **gen_kw)
    gen = out[0][inputs["input_ids"].shape[1]:]
    text = proc.decode(gen, skip_special_tokens=True).strip()

    # REASONING MUST BE CUT OFF, NOT HOPED OVER. `vlm_roles` matches
    # `bbox_2d` anywhere in the string, so a thinking trace that merely
    # DISCUSSES candidate coordinates would be parsed as detections. Take
    # the reasoning before stripping it, or the answer gets banked under the
    # name "think".
    think = ""
    if "</think>" in text:
        think = text.split("</think>")[0][:20000]
        text = text.rsplit("</think>", 1)[1].strip()

    return {"text": text, "think": think or None,
            "model": os.path.basename(os.path.abspath(model_dir)),
            "category": category, "image": image_path,
            "family": family, "size": sent, "backend": "local",
            "prompt_sha": prompt_sha(family),
            "tokens": int(gen.shape[0]),
            "secs": round(time.time() - t0, 1)}


def ask(image_path: str, category: str, backend: str = "local",
        vlm: str = None, **kw) -> dict:
    """Ask the upsampler, locally by default. -> the response dict.

    `backend="local"` runs YOUR copy of the weights and needs `vlm=<dir>`.
    `backend="router"` is the hosted call the paper used; it sends the image
    to a third party and bills your Hugging Face token.
    """
    if backend == "local":
        if not vlm:
            raise ValueError(
                "backend='local' needs vlm=<directory of the Qwen3.8-27B "
                "checkpoint>. Download it with:\n"
                "    huggingface-cli download Qwen/Qwen3.8-27B "
                "--local-dir qwen3.8-27b\n"
                "or pass backend='router' to use the hosted model instead "
                "(needs a token and is billed).")
        return ask_local(image_path, category, vlm, **kw)
    if backend == "router":
        kw.pop("dtype", None), kw.pop("device_map", None)
        return ask_router(image_path, category, **kw)
    raise ValueError("backend must be 'local' or 'router', not %r" % backend)


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


FULL = [0.0, 0.0, 1000.0, 1000.0]


def layout_from_response(text: str, category: str, width: int, height: int,
                         max_exemplars: int = MAX_EXEMPLARS,
                         max_negatives: int = MAX_NEGATIVES) -> Layout:
    """A raw upsampler response -> the Layout the counter was trained on.

    THIS IS A COMPONENT, NOT A POST-HOC FIX. The raw table does not drive the
    counter and the SAME BOXES re-emitted in the trained shape do.
    """
    p = vlm_roles.parse(text, width, height)
    rows_in = p["rows"]

    tg = [(r["bbox"], r["desc"], (r.get("confidence") or "").lower())
          for r in rows_in if r["role"] == "target"]
    ng = [(r["bbox"], r["desc"], (r.get("confidence") or "").lower())
          for r in rows_in if r["role"] == "distractor"]
    grp = [r["bbox"] for r in rows_in if r["role"] == "group"]

    plur = str(category)
    sing = singular(plur)
    stem = _stem(plur)

    # the declared group box, else the union of the targets, else everything
    gbox = grp[0] if grp else (_union([t[0] for t in tg]) if tg else list(FULL))

    # drop low-confidence exemplars only when something better remains
    hi = [t for t in tg if t[2] != "low"]
    if hi:
        tg = hi

    # a region that excludes its own exemplars is incoherent
    if tg:
        out = [t[0] for t in tg
               if not (gbox[0] <= (t[0][0] + t[0][2]) / 2 <= gbox[2]
                       and gbox[1] <= (t[0][1] + t[0][3]) / 2 <= gbox[3])]
        if out:
            gbox = [min([gbox[0]] + [b[0] for b in out]),
                    min([gbox[1]] + [b[1] for b in out]),
                    max([gbox[2]] + [b[2] for b in out]),
                    max([gbox[3]] + [b[3] for b in out])]

    rows = [Row(id="%s_group_1" % stem, role="group", bbox=gbox,
                desc="The group of %s in the scene." % plur)]

    if tg:
        srt = sorted(tg, key=lambda t: (t[0][0], t[0][1]))
        step = max(1, len(srt) // max(max_exemplars, 1))
        for i, (b, d, _c) in enumerate(srt[::step][:max_exemplars]):
            rows.append(Row(id="%s_%d" % (stem, i + 1), role="target",
                            bbox=b, desc=d or ("A %s." % sing)))

    if ng:
        area = lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1])   # noqa: E731
        for i, (b, d, _c) in enumerate(
                sorted(ng, key=area, reverse=True)[:max_negatives]):
            rows.append(Row(id="exclude_%d" % (i + 1), role="distractor",
                            bbox=b, desc=d or ("Not a %s." % sing)))

    return Layout(category=plur, rows=rows)


def upsample(image_path: str, category: str, backend: str = "local",
             vlm: str = None, size=None, **kw):
    """image + class name -> (Layout, count or None, raw response).

    The default runs the upsampler on YOUR machine; see `ask`.

        layout, count, _ = upsample("bowl.jpg", "Jalapeno Pepper",
                                    vlm="qwen3.8-27b")

    The count is Stage 1's own estimate. The counter uses it twice -- as one
    of the three numbers the deployed recipe takes the median of, and as the
    signal that decides whether and how finely to tile -- so it is returned
    rather than discarded. It may be None; the upsampler does not always
    give one, and the paper's FLUX.3 arm returns none on 29% of images.

    THE FRAME COMES FROM THE BACKEND THAT RAN, and this matters more than it
    looks. The dimensions are never drawn with: `vlm_roles.decide_frame`
    compares the model's coordinates against them to decide normalised vs
    pixels, and in both pixel branches rescales by 1000/W and 1000/H. Under
    EXIF orientation 6 or 8 the readings are TRANSPOSED, so the wrong one
    swaps the axes of a pixel-mode response.

      * `local` decodes the image itself and hands the model an upright,
        possibly downscaled PIL image, so it reports exactly what the model
        saw. No guessing.
      * `router` uploads the file's bytes with the EXIF tag intact and
        cannot observe what the far side did, so it reports the raw
        `.size` -- which is what the paper's harvest recorded and what every
        published number was parsed against.

    `size=(w, h)` overrides both.
    """
    r = ask(image_path, category, backend=backend, vlm=vlm, **kw)
    w, h = size if size is not None else r["size"]
    lay = layout_from_response(r["text"], category, w, h)
    return lay, parse_count(r["text"]), r


def to_json(layout, count=None) -> dict:
    """A Layout as the plain dict `Layout.from_json` reads back."""
    out = {"category": layout.category,
           "rows": [{"id": r.id, "role": r.role, "bbox": r.bbox,
                     "desc": r.desc} for r in layout.rows]}
    if count is not None:
        out["upsampler_count"] = count
    return out


def main(argv=None):
    """`python -m lgcount.upsample` -- a photograph in, a layout out.

    Stage 1 on its own. No counter, no backbone, no adapter, and through the
    hosted backend no torch either: the output is a grounded detection
    table, and nothing about it is specific to this counter.
    """
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m lgcount.upsample",
        description="Ask a VLM for a grounded layout. Prints JSON.")
    ap.add_argument("image")
    ap.add_argument("category", help='what to count, e.g. "Gala Apple"')
    ap.add_argument("-o", "--out", help="write here instead of stdout")
    ap.add_argument("--backend", default="local", choices=("local", "router"),
                    help="local runs weights you downloaded (--vlm). router "
                         "UPLOADS THE IMAGE to a hosted provider and bills "
                         "$HF_TOKEN.")
    ap.add_argument("--vlm", help="directory of downloaded weights "
                                  "(--backend local)")
    ap.add_argument("--broad", default="objects",
                    help='superordinate for the negatives clause; the paper '
                         'passed the literal "objects"')
    ap.add_argument("--family", default=DEFAULT_FAMILY,
                    choices=sorted(FAMILIES))
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--sample", action="store_true",
                    help="sample instead of greedy (local only); the hosted "
                         "harvest sampled at 0.9")
    ap.add_argument("--allow_download", action="store_true")
    ap.add_argument("--hf_token",
                    help="--backend router. Fine alone; on a SHARED machine "
                         "prefer $HF_TOKEN, since argv is world-readable "
                         "via /proc while the call runs.")
    ap.add_argument("--raw", help="also write the model's unparsed response")
    ap.add_argument("--show_prompt", action="store_true",
                    help="print what would be sent, and exit")
    a = ap.parse_args(argv)

    if a.show_prompt:
        print(prompt(a.category, a.broad, a.family))
        return 0

    # A FLAG THAT DOES NOTHING IS WORSE THAN A MISSING ONE: it is accepted,
    # it reads as enabled, and the run looks healthy. `--backend router
    # --dtype float16` suggests a precision control that does not exist on
    # that path, and `--backend local --hf_token ...` suggests the token
    # matters. Refuse the combination instead of dropping it.
    LOCAL_ONLY = ("vlm", "dtype", "sample", "allow_download")
    ROUTER_ONLY = ("hf_token",)
    ignored = ROUTER_ONLY if a.backend == "local" else LOCAL_ONLY
    passed = [n for n in ignored if getattr(a, n) != ap.get_default(n)]
    if passed:
        ap.error("--backend %s ignores %s"
                 % (a.backend, ", ".join("--" + n for n in passed)))

    kw = {"family": a.family, "broad": a.broad}
    if a.backend == "local":
        kw.update(vlm=a.vlm, dtype=a.dtype, do_sample=a.sample,
                  allow_download=a.allow_download)
    else:
        # SAY IT BEFORE DOING IT. The command reads as self-contained and is
        # not: this uploads the photograph to a third party and spends the
        # user's money. One line on stderr, so stdout stays pipeable.
        print("note: uploading %s to %s via %s, billed to your Hugging Face "
              "token" % (os.path.basename(a.image), MODEL.split(":")[-1],
                         ROUTER.split("/")[2]), file=sys.stderr)
        kw.update(token=a.hf_token)
    try:
        layout, count, r = upsample(a.image, a.category,
                                    backend=a.backend, **kw)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        raise SystemExit("%s" % e)

    if a.raw:
        with open(a.raw, "w") as fh:
            fh.write(r["text"])
    blob = json.dumps(to_json(layout, count), indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(blob + "\n")
        # Progress goes to stderr so `-o -` style piping stays clean and so
        # stdout is only ever the JSON.
        print("%s: %d rows, count %s -> %s"
              % (a.category, len(layout.rows), count, a.out), file=sys.stderr)
    else:
        print(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
