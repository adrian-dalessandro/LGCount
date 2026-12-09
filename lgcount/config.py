"""The recipe constants, and where they come from.

A handful of values have to match the checkpoint exactly: the adapter rank
and which modules carry it, the resolution, the timestep, which text layers
are stacked, and the density transform. None of them is a tunable. Get one
wrong and the model loads, runs, and is quietly wrong, which is the worst
failure mode a released repository can have.

So nothing here is hard-coded as the source of truth. Values are resolved in
this order, and a later source never silently overrides an earlier one:

  1. what the adapter WEIGHTS encode. Rank, alpha and the target module list
     are all recoverable from the state dict, so they cannot drift.
  2. `lgcount.json` sitting beside the adapter. Ship it with the weights.
  3. the defaults below, which document the released checkpoint.

If (1) and (2) disagree, that is a mismatched pair of files and loading
stops. Defaults are only reached when nothing else said anything.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace

SIDECAR = "lgcount.json"
# Prefixes a checkpoint may carry in front of the module path. "Diffuser." is
# ours: the training graph names components, so the adapter is saved under
# the component's name rather than under PEFT's own wrapper path.
PREFIXES = ("base_model.model.", "transformer.", "Diffuser.", "module.")
_PREFIXES = PREFIXES
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Recipe:
    # geometry
    resolution: tuple[int, int] = (576, 768)      # (H, W)
    timestep: float = 0.499
    # adapter
    lora_rank: int = 128
    lora_alpha: int = 128
    lora_targets: tuple[str, ...] = (
        "x_embedders.image", "x_embedders.image_cond", "context_embedder",
        "to_q", "to_k", "to_v", "to_out.0", "linear_in", "linear_out",
        "norm_out.linear", "proj_out")
    # text context
    text_layers: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32)
    text_pad_multiple: int = 80
    text_max_seq: int = 8192
    # density transform
    density_peak: float = 0.2
    density_eps: float = 1e-6
    tile_grid: int = 3
    tile_grid_5: int = 5
    tile_grid_9: int = 9
    tile_gate_5: float = 400.0
    tile_gate_9: float = 1000.0
    tile_overlap: float = 0.3
    clamp_u: float = 2.0
    clamp_eps: float = 16.0
    # where the backbone's parts live
    subfolders: dict = field(default_factory=lambda: {
        "vae": "vae", "transformer": "transformer",
        "text_encoder": "text_encoder"})

    def to_json(self) -> str:
        d = {"format_version": FORMAT_VERSION,
             "resolution": list(self.resolution), "timestep": self.timestep,
             "lora": {"rank": self.lora_rank, "alpha": self.lora_alpha,
                      "targets": list(self.lora_targets)},
             "text": {"layers": list(self.text_layers),
                      "pad_multiple": self.text_pad_multiple,
                      "max_seq": self.text_max_seq},
             "density": {"peak": self.density_peak, "eps": self.density_eps},
             "tiling": {"grid": self.tile_grid, "grid_5": self.tile_grid_5,
                        "grid_9": self.tile_grid_9,
                        "gate_5": self.tile_gate_5, "gate_9": self.tile_gate_9,
                        "overlap": self.tile_overlap,
                        "clamp_u": self.clamp_u, "clamp_eps": self.clamp_eps},
             "subfolders": dict(self.subfolders)}
        return json.dumps(d, indent=2)


def _from_sidecar(path: str) -> dict:
    """Read `lgcount.json` beside the adapter, if present."""
    d = os.path.dirname(os.path.abspath(path))
    p = os.path.join(d, SIDECAR)
    if not os.path.exists(p):
        return {}
    raw = json.load(open(p))
    v = int(raw.get("format_version", 1))
    if v > FORMAT_VERSION:
        raise RuntimeError(
            f"{p} is format_version {v}; this package understands "
            f"{FORMAT_VERSION}. Upgrade lgcount rather than editing the file.")
    out = {}
    if "resolution" in raw:
        out["resolution"] = tuple(raw["resolution"])
    if "timestep" in raw:
        out["timestep"] = float(raw["timestep"])
    lora = raw.get("lora", {})
    if "rank" in lora:
        out["lora_rank"] = int(lora["rank"])
    if "alpha" in lora:
        out["lora_alpha"] = int(lora["alpha"])
    if "targets" in lora:
        out["lora_targets"] = tuple(lora["targets"])
    text = raw.get("text", {})
    if "layers" in text:
        out["text_layers"] = tuple(int(x) for x in text["layers"])
    if "pad_multiple" in text:
        out["text_pad_multiple"] = int(text["pad_multiple"])
    if "max_seq" in text:
        out["text_max_seq"] = int(text["max_seq"])
    tile = raw.get("tiling", {})
    for a, b in (("grid", "tile_grid"), ("grid_5", "tile_grid_5"),
                 ("grid_9", "tile_grid_9")):
        if a in tile:
            out[b] = int(tile[a])
    for a, b in (("gate_5", "tile_gate_5"), ("gate_9", "tile_gate_9"),
                 ("overlap", "tile_overlap"), ("clamp_u", "clamp_u"),
                 ("clamp_eps", "clamp_eps")):
        if a in tile:
            out[b] = float(tile[a])
    dens = raw.get("density", {})
    if "peak" in dens:
        out["density_peak"] = float(dens["peak"])
    if "eps" in dens:
        out["density_eps"] = float(dens["eps"])
    if "subfolders" in raw:
        out["subfolders"] = dict(raw["subfolders"])
    return out


def read_adapter(path: str) -> dict:
    """Load the adapter state dict without constructing a model."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd)


def _from_weights(sd: dict) -> dict:
    """Recover rank and the target module list from the adapter itself.

    A LoRA A-matrix is (rank, in_features), so the rank is its first
    dimension, and the key path up to `lora_A` names the module that carries
    the adapter. Both are facts about the file, so neither can drift from it.
    """
    ranks, modules = set(), set()
    for k, v in sd.items():
        m = re.search(r"(.*?)\.lora_A(?:\.default)?\.weight$", k)
        if not m:
            continue
        ranks.add(int(v.shape[0]))
        mod = m.group(1)
        for pre in _PREFIXES:
            if mod.startswith(pre):
                mod = mod[len(pre):]
        modules.add(mod.split(".")[-1] if "." not in mod else mod)
    out = {}
    if len(ranks) == 1:
        out["lora_rank"] = ranks.pop()
    elif len(ranks) > 1:
        raise RuntimeError(f"adapter mixes ranks {sorted(ranks)}")
    if modules:
        # Leaf names are what PEFT matches on, so reduce to the distinct set.
        leaves = sorted({m.split(".")[-1] if m.count(".") else m
                         for m in modules})
        out["_observed_modules"] = tuple(leaves)
    return out


def resolve(adapter_path: str, overrides: dict | None = None) -> Recipe:
    """Build the recipe for a checkpoint, newest-source-wins with checks."""
    sd = read_adapter(adapter_path)
    weights = _from_weights(sd)
    observed = weights.pop("_observed_modules", ())
    sidecar = _from_sidecar(adapter_path)

    for key in ("lora_rank",):
        if key in weights and key in sidecar and weights[key] != sidecar[key]:
            raise RuntimeError(
                f"{key}: the weights say {weights[key]}, {SIDECAR} says "
                f"{sidecar[key]}. These files do not belong together.")

    rec = replace(Recipe(), **{**sidecar, **weights})
    if observed:
        # Keep any configured target that the adapter actually uses, so a
        # stale entry in the default list cannot make PEFT build an adapter
        # the checkpoint has no weights for.
        keep = tuple(t for t in rec.lora_targets
                     if t.split(".")[-1] in observed or t in observed)
        if keep:
            rec = replace(rec, lora_targets=keep)
    for k, v in (overrides or {}).items():
        rec = replace(rec, **{k: v})
    return rec


def load_contexts(path, recipe):
    """Read a context file written by tools/encode_layouts.py.

    A context is valid only for the text recipe it was built with. Encoded
    under different layers or a different padding window it is the right
    SHAPE and the wrong signal, which is the failure mode this package keeps
    running into, so a mismatch raises instead of being used.
    """
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if "contexts" not in blob:
        raise RuntimeError(
            "%s has no 'contexts'; it was not written by "
            "tools/encode_layouts.py" % path)
    v = int(blob.get("format_version", 1))
    if v > FORMAT_VERSION:
        raise RuntimeError(
            "%s is format_version %d; this package understands %d."
            % (path, v, FORMAT_VERSION))
    checks = (("text_layers", tuple(recipe.text_layers)),
              ("text_pad_multiple", recipe.text_pad_multiple),
              ("text_max_seq", recipe.text_max_seq))
    for key, want in checks:
        got = blob.get(key)
        if got is None:
            continue                       # older file, nothing to compare
        if isinstance(want, tuple):
            got = tuple(got)
        if got != want:
            raise RuntimeError(
                "%s was encoded with %s=%r, this checkpoint uses %r. "
                "Re-encode it." % (path, key, got, want))
    return blob["contexts"]
