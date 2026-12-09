"""LGCount: layout-guided counting with a single-step diffusion counter.

IMPORTING THIS MUST NOT REQUIRE TORCH. Stage 1 -- getting a layout out of a
VLM, or reading one from JSON -- is useful on its own, and through the hosted
backend it needs nothing heavier than `urllib` and Pillow. Dragging
`counter.py` in at import time would make `pip install torch diffusers` a
precondition for asking a question about a photograph, which it is not.

So the counter is resolved lazily, on first attribute access. `LGCounter`
still works exactly as before; it just does not cost anything until used.
"""
# Pure stdlib, so these are free.
from lgcount.layout import Layout, Row, full_frame, render_caption

# `upsample` is deliberately NOT imported here either. It is a submodule, so
# `from lgcount import upsample` finds it on demand, and it has no top-level
# torch import -- only `ask_local` needs one, inside the function.

_LAZY = {"LGCounter": "lgcount.counter", "Prediction": "lgcount.counter"}


def __getattr__(name):                     # PEP 562
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


__all__ = ["LGCounter", "Prediction", "Layout", "Row", "full_frame",
           "render_caption"]
__version__ = "0.2.0"
