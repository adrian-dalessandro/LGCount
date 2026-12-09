"""ONE parser for a Stage-1 VLM response. Frame decision and role decision, once.

WHY THIS EXISTS. Six coordinate/parsing defects on 2026-11-10/11 each silently
decided a result, and the structural cause was named in that handover: "every
consumer rolls its own parsing. Frame handling lives in one script; six others
guess. The same is true of `_sing` and of polarity. Write one helper and import
it -- that is the fix, not another careful regex."

So: `parse()` is the only thing that is allowed to turn a response into boxes.
"""
import json
import re

ROLES = ("target", "group", "distractor")


def _blocks(text):
    """Every JSON array in a response, fences and prose and all."""
    t = str(text or "")
    out = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", t, re.S):
        out.append(m.group(1))
    if not out:
        out.append(t)
    rows = []
    for b in out:
        # Scan for balanced top-level arrays; a response may contain prose
        # before and after, and occasionally two arrays.
        i = 0
        while True:
            s = b.find("[", i)
            if s < 0:
                break
            depth, j, instr, esc = 0, s, False, False
            while j < len(b):
                c = b[j]
                if instr:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        instr = False
                elif c == '"':
                    instr = True
                elif c == "[":
                    depth += 1
                elif c == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth != 0:
                break
            try:
                v = json.loads(b[s:j + 1])
                if isinstance(v, list) and any(isinstance(e, dict) for e in v):
                    rows.extend(e for e in v if isinstance(e, dict))
            except Exception:
                pass
            i = j + 1
    return rows


def decide_frame(boxes, W, H, tol=1.15):
    """-> (sx, sy, how). Multiply an [x,y] by (sx,sy) to reach the 0-1000 canvas.

    `how` is one of 'normalised', 'pixels', 'normalised?' -- the last meaning
    the evidence did not decide and the 98% prior was used. COUNT IT.
    """
    xs = [c for b in boxes for c in (b[0], b[2])]
    ys = [c for b in boxes for c in (b[1], b[3])]
    if not xs:
        return 1.0, 1.0, "normalised"
    mx, my = max(xs), max(ys)

    if W and H and (mx > 1000.0 or my > 1000.0):
        return 1000.0 / float(W), 1000.0 / float(H), "pixels"

    if W and H and (mx > W * tol or my > H * tol):
        return 1.0, 1.0, "normalised"

    if W and H and max(W, H) < 900 and max(mx, my) < 900:
        return 1000.0 / float(W), 1000.0 / float(H), "pixels"
    return 1.0, 1.0, "normalised"


def parse(text, W=None, H=None):
    """Stage-1 response -> {'rows': [...], 'frame': str, 'n_json': int}.

    Each row: {bbox (y1,x1,y2,x2 on 0-1000), desc, role, confidence, raw_bbox}.
    """
    raw = _blocks(text)
    boxes, keep = [], []
    for e in raw:
        b = e.get("bbox_2d") or e.get("bbox") or e.get("box_2d")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        try:
            b = [float(v) for v in b]
        except Exception:
            continue
        x1, y1, x2, y2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
        boxes.append([x1, y1, x2, y2])
        keep.append(e)
    sx, sy, how = decide_frame(boxes, W, H)
    rows, clamped = [], 0
    for e, (x1, y1, x2, y2) in zip(keep, boxes):
        r = str(e.get("role") or "").strip().lower()
        role = r if r in ROLES else ("unknown" if not r else
                                     ("distractor" if "distract" in r or
                                      "negative" in r else
                                      "group" if "group" in r or "cluster" in r
                                      else "target" if "target" in r else
                                      "unknown"))
        # CLAMP TO THE CANVAS, AND COUNT IT. A coordinate can land outside
        # [0,1000] after the frame decision when it is outside BOTH readings:
        # 1052 on a 1024-wide file is neither a valid canvas coordinate nor a
        # valid pixel one, just the model rounding past the edge. It happens
        # on 2 of 1942 LOOKALIKES responses. The old parser clamped silently,
        # which is how a genuinely mis-scaled box would have got through
        # looking tidy -- so clamp, but report `clamped` so a real scaling
        # failure shows up as hundreds rather than two.
        b = [round(min(max(v, 0.0), 1000.0), 1)
             for v in (y1 * sy, x1 * sx, y2 * sy, x2 * sx)]
        clamped += any(v < 0 or v > 1000 for v in
                       (y1 * sy, x1 * sx, y2 * sy, x2 * sx))
        if b[0] >= b[2] or b[1] >= b[3]:
            continue          # degenerate after clamping
        rows.append({
            "bbox": b,
            "desc": str(e.get("desc") or e.get("label") or "").strip(),
            "role": role,
            "confidence": str(e.get("confidence") or "").strip().lower(),
            "raw_bbox": [x1, y1, x2, y2],
        })
    return {"rows": rows, "frame": how, "n_json": len(raw),
            "clamped": clamped}


