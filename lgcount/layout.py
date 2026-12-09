"""A layout, and how it becomes the string the counter reads.

A layout is a list of rows. Each row has an id, a role, a box and a free-text
description. Three roles exist:

    group      the region to count inside
    target     an example of the thing being counted
    distractor an object that is not the thing being counted

THE CAPTION GRAMMAR IS PART OF THE MODEL. The counter was trained on one
phrasing, and a layout rendered differently is a different conditioning
signal even when it carries identical boxes. `render_caption` reproduces the
training grammar exactly. If you change it, measure the change.

COORDINATES. Boxes are `[y1, x1, y2, x2]` on a 0-1000 canvas normalised PER
AXIS, meaning y is divided by the image height and x by the image width,
independently. The encoding is therefore aspect-invariant and carries no
shape information. Two consequences:

  * the axis ORDER is y-first, which is the opposite of most detectors and of
    every VLM we have tried. `from_xyxy` converts.
  * a box is not in pixels. `from_pixels` converts.

Getting either wrong produces boxes that cluster in a corner, which reads as
a model that cannot localise rather than as a unit error.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

Role = Literal["group", "target", "distractor"]
CANVAS = 1000.0


def from_xyxy(box: Sequence[float]) -> list[float]:
    """[x1, y1, x2, y2] -> [y1, x1, y2, x2]. Order only, no rescaling."""
    x1, y1, x2, y2 = box
    return [float(y1), float(x1), float(y2), float(x2)]


def from_pixels(box: Sequence[float], width: int, height: int,
                xyxy: bool = True) -> list[float]:
    """Pixel box -> the 0-1000 per-axis canvas, in [y1, x1, y2, x2] order."""
    x1, y1, x2, y2 = box if xyxy else (box[1], box[0], box[3], box[2])
    return [y1 / height * CANVAS, x1 / width * CANVAS,
            y2 / height * CANVAS, x2 / width * CANVAS]


@dataclass
class Row:
    id: str
    role: Role
    bbox: list[float]                      # [y1, x1, y2, x2] on 0-1000
    desc: str = ""

    def to_dict(self) -> dict:
        b = [round(float(v), 1) for v in self.bbox]
        return {"id": self.id, "from": "ref_image_0", "role": self.role,
                "src_bbox": b, "tgt_bbox": b, "desc": self.desc}


@dataclass
class Layout:
    """What to count, where, and what to ignore."""
    category: str
    rows: list[Row] = field(default_factory=list)

    def by_role(self, role: Role) -> list[Row]:
        return [r for r in self.rows if r.role == role]

    @classmethod
    def from_json(cls, path_or_obj) -> "Layout":
        obj = (json.load(open(path_or_obj))
               if isinstance(path_or_obj, (str, bytes)) else path_or_obj)
        return cls(category=obj["category"],
                   rows=[Row(id=r["id"], role=r["role"],
                             bbox=list(r["bbox"]), desc=r.get("desc", ""))
                         for r in obj["rows"]])


# ---------------------------------------------------------------------------
# Pluralisation fixes.
#
# The unit word is the one token that tells the counter what a single object is, and a
# plausible-looking rewrite diverges on the cases that matter: "sunglasses"
# has no singular and must become "a pair of sunglasses", "potatoes" must not become
# "potatoe", and "cactus" must not become "cactu".
# ---------------------------------------------------------------------------
_PAIR_NOUNS = frozenset(
    "sunglasses glasses eyeglasses goggles spectacles scissors shears "
    "pliers tongs tweezers pants trousers jeans shorts binoculars "
    "headphones chopsticks".split())

_IRREGULAR_SING = {
    # -ves
    "leaves": "leaf", "knives": "knife", "loaves": "loaf",
    "shelves": "shelf", "wolves": "wolf", "halves": "half",
    "calves": "calf", "hooves": "hoof", "scarves": "scarf",
    # vowel-change and -en
    "geese": "goose", "mice": "mouse", "teeth": "tooth",
    "feet": "foot", "children": "child", "people": "person",
    "men": "man", "women": "woman", "oxen": "ox",
    # -oes. NOT a general rule: "shoes" -> "shoe" is already correct, so
    # only the names whose singular genuinely drops the whole "es".
    "potatoes": "potato", "tomatoes": "tomato", "mangoes": "mango",
    "dominoes": "domino", "buffaloes": "buffalo", "volcanoes": "volcano",
    "torpedoes": "torpedo", "echoes": "echo", "heroes": "hero",
}


def _sing(plural):
    """'Pint Glass' must NOT become 'Pint Glas'. Class names are a mix of
    singular and plural ('Pint Glass', 'cups', 'ants'), so strip only when the
    final -s is genuinely a plural marker."""
    p = plural.strip()
    low = p.lower()
    head = low.split()[-1] if low.split() else low
    if head in _PAIR_NOUNS:
        # Keep the modifiers: "safety glasses" -> "pair of safety glasses".
        return "pair of %s" % p
    if head in _IRREGULAR_SING:
        rest = p.split()[:-1]
        return " ".join(rest + [_IRREGULAR_SING[head]])
    if low.endswith("ss") or low.endswith("us"):
        return p                                   # glass, cactus, bus
    if low.endswith("ies"):
        return p[:-3] + "y"
    if low.endswith(("ches", "shes", "xes", "zes")):
        return p[:-2]
    return p[:-1] if low.endswith("s") else p


def singular(name: str) -> str:
    """`_sing` plus the "A of B" construction.

    `_sing` singularises the LAST word, which is right for "green peas" and
    wrong for "bottles of nail polish": there the head noun is "bottles" and
    the tail is a modifier, so the prompt would read "each individual bottles
    of nail polish".
    """
    t = str(name).strip()
    m = re.match(r"^(.*?)\s+(of\s+.*)$", t, re.I)
    if m:
        return "%s %s" % (_sing(m.group(1)), m.group(2))
    return _sing(t)


def _stem(name: str) -> str:
    """The identifier stem used in row ids and in the prose tags.

    From the SINGULAR, lowercased. `re.sub` on a string that still has
    capitals would strip them, so "Granny_Smith" must be lowered first.
    """
    return re.sub(r"[^a-z0-9]+", "_",
                  singular(name).lower()).strip("_") or "target"


def render_caption(layout: Layout, max_targets: int = 6,
                   max_distractors: int = 8) -> str:
    """The exact string the counter was trained to read.

    Prose first, then the element table as JSON. The prose names the tags that
    appear in the table, and the counter uses both: removing the table leaves
    dangling tags, and removing the prose leaves the table with no instruction.
    """
    # `plur` is the category string AS GIVEN. Lowercasing it writes
    # "are not almond" where training wrote "are not Almond".
    plur = str(layout.category)
    sing = singular(plur)
    stem = _stem(plur)

    group = layout.by_role("group")
    targets = layout.by_role("target")[:max_targets]
    distractors = layout.by_role("distractor")[:max_distractors]

    rows: list[Row] = []
    if group:
        g = group[0]
        rows.append(Row(id=f"{stem}_group_1", role="group", bbox=g.bbox,
                        desc=g.desc or f"The group of {plur} in the scene."))
    cited = []
    for i, r in enumerate(targets):
        rid = f"{stem}_{i + 1}"
        cited.append(rid)
        rows.append(Row(id=rid, role="target", bbox=r.bbox,
                        desc=r.desc or f"A {sing}."))
    excluded = []
    for i, r in enumerate(distractors):
        rid = f"exclude_{i + 1}"
        excluded.append(rid)
        rows.append(Row(id=rid, role="distractor", bbox=r.bbox,
                        desc=r.desc or f"Not a {sing}."))

    p = ("Place one soft, semi-transparent white Gaussian blob "
         f"centered over each individual {sing}")
    if group:
        p += (f" inside the group <{stem}_group_1>" if cited
              else f" in the group <{stem}_group_1>")
    if cited:
        p += (" -- for example " + " ".join(f"<{c}>" for c in cited) +
              f" -- and every other {sing} matching them")
    p += "."
    if excluded:
        p += (" The regions " + " ".join(f"<{e}>" for e in excluded) +
              f" are not {plur}.")
    p += " Keep every other region identical to this image, pixel for pixel. "
    return p + json.dumps([r.to_dict() for r in rows])


def full_frame(category: str, desc: str = "") -> Layout:
    """The minimum specification: the whole image, and a class name.

    THIS IS NOT THE UPSAMPLER. It calls nothing, looks at no pixels and
    needs no network -- it wraps a class name in a full-frame group row.
    Stage 1 is `lgcount.upsample`, which asks a VLM to look at the
    photograph and returns a region, worked examples and its own negatives.

    Use this when no upsampler output is available. It is a real fallback
    and it works but costs performance.
    """
    return Layout(category=category,
                  rows=[Row(id="group", role="group",
                            bbox=[0.0, 0.0, CANVAS, CANVAS], desc=desc)])
