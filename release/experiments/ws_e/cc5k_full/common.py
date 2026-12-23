"""Plan list and reference geometry of the full CubiCasa5K test experiment."""
import json, math, os, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EXP, "p01_p10"))
import build_package as bp  # noqa: E402

MASKS = os.environ.get("CC5K_MASKS", os.path.join(EXP, "ws_e", "cc5k", "masks_mo"))


def plans():
    """The 387 test plans the Stage-1 evaluation uses (400 listed, 13 excluded: walls outside the image)."""
    E = json.load(open(os.path.join(EXP, "stage1_retrain", "mo_s0", "eval_test.json")))
    excl = {"/" + e["id"].strip("/") + "/" for e in E["excluded"]}
    allp = [l.strip() for l in open(os.path.join(bp.ROOT, "test.txt")) if l.strip()]
    out = [p for p in allp if p not in excl]
    assert len(out) == E["n_used"] == 387, len(out)
    return out


def key(folder):
    return folder.strip("/").replace("/", "_")


def image_path(folder):
    return os.path.join(bp.ROOT, folder.strip("/").replace("/", os.sep), "F1_scaled.png")


def mask_path(folder):
    return os.path.join(MASKS, key(folder) + "_s1.png")


def seg_from_poly(poly):
    """Centreline of a wall quad (as release/submitted_version/analysis/bench_stage2.py): endpoints, length, thickness (px)."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(poly, np.float32))
    L, t = max(w, h), min(w, h)
    if L < 5.0 or t < 1.0:
        return None
    a = math.radians(ang if w >= h else ang + 90.0)
    d = np.array([math.cos(a), math.sin(a)]); c = np.array([cx, cy])
    return dict(p1=c - d * L / 2, p2=c + d * L / 2, L=L, t=t)


def reference(folder, shape):
    """Annotated walls on the F1_scaled canvas: wall mask minus doors and windows (the Stage-1 label),
    the opening mask, and the wall centreline segments."""
    _, items, _ = bp.parse(folder)
    wall = np.zeros(shape[:2], np.uint8); opening = np.zeros(shape[:2], np.uint8); segs = []
    for h, _, P in items:
        if h == "Wall":
            cv2.fillPoly(wall, [np.round(P).astype(np.int32)], 255)
            s = seg_from_poly(P)
            if s:
                segs.append(s)
        elif h in ("Door", "Window"):
            cv2.fillPoly(opening, [np.round(P).astype(np.int32)], 255)
    label = wall.copy(); label[opening > 0] = 0
    return label, opening, segs
