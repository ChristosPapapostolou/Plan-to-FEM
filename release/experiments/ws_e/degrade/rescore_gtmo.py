"""Rescore the perception metrics of a finished sweep against the annotated walls with doors and windows removed
(the wall_minus_openings label of the deployed Stage 1).

For every <runs>/<code>/<cond>/record.json: rebuild the degradation transform (degrade() is seeded by code/cond),
then recompute
  stage1_wall_iou : output_mask.png against the wall polygons minus the Door and Window polygons;
  cl_*            : the Stage-2 centrelines against the annotated centrelines with the pixels inside an opening removed;
  gt_wall_len_m   : the annotated centreline length outside the openings.
The structural fields are copied unchanged. Output: <runs>_gtmo/<code>/<cond>/record.json (read by degrade_summary.py).
Usage: python rescore_gtmo.py [runs_dir]
"""
import json, math, os, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import degrade_sweep as ds  # noqa: E402
import build_package as bp  # noqa: E402  (degrade_sweep puts p01_p10/ on the path)

RUNS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs_mo"))
OUT = RUNS + "_gtmo"


def geometry(folder, A, shape):
    _, items, _ = bp.parse(folder)
    wall = np.zeros(shape[:2], np.uint8); opening = np.zeros(shape[:2], np.uint8); segs = []
    for h, _, P in items:
        Q = ds.tf(P, A)
        if h == "Wall":
            cv2.fillPoly(wall, [np.round(Q).astype(np.int32)], 255)
            (cx, cy), (w, hh), ang = cv2.minAreaRect(Q.astype(np.float32))
            L = max(w, hh); th = math.radians(ang if w >= hh else ang + 90)
            d = np.array([math.cos(th), math.sin(th)]) * L / 2
            segs.append((np.array([cx, cy]) - d, np.array([cx, cy]) + d))
        elif h in ("Door", "Window"):
            cv2.fillPoly(opening, [np.round(Q).astype(np.int32)], 255)
    return wall, opening, segs


def prf(pred_segs, G, shape, tol_px):
    P = np.zeros(shape[:2], np.uint8)
    for a, b in pred_segs:
        cv2.line(P, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 255, 1)
    if not P.any() or not G.any():
        return 0.0, 0.0, 0.0
    dG = cv2.distanceTransform(255 - G, cv2.DIST_L2, 5); dP = cv2.distanceTransform(255 - P, cv2.DIST_L2, 5)
    p = float((dG[P > 0] <= tol_px).mean()); r = float((dP[G > 0] <= tol_px).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def one(code, cond):
    src = os.path.join(RUNS, code, cond); rec = json.load(open(os.path.join(src, "record.json")))
    dst = os.path.join(OUT, code, cond); os.makedirs(dst, exist_ok=True)
    if rec.get("error") or not os.path.exists(os.path.join(src, "output_mask.png")):
        json.dump(rec, open(os.path.join(dst, "record.json"), "w"), indent=1); return rec
    d = os.path.join(bp.ROOT, rec["folder"].strip("/").replace("/", os.sep))
    deg, A, s = ds.degrade(cv2.imread(os.path.join(d, "F1_scaled.png")), code, cond)
    chk = cv2.imread(os.path.join(src, "input.png"))
    assert chk.shape == deg.shape, (code, cond)
    wall, opening, segs = geometry(rec["folder"], A, deg.shape)
    old_gm = cv2.imread(os.path.join(src, "gt_mask.png"), cv2.IMREAD_GRAYSCALE)
    agree = float(((old_gm > 127) == (wall > 127)).mean())        # the rebuilt transform reproduces the stored label
    gm = wall.copy(); gm[opening > 0] = 0
    pm = cv2.imread(os.path.join(src, "output_mask.png"), cv2.IMREAD_GRAYSCALE)
    if pm.shape != gm.shape:
        pm = cv2.resize(pm, (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST)
    a, b = pm > 127, gm > 127
    out = dict(rec, stage1_wall_iou_wall=rec.get("stage1_wall_iou"), cl_f1_wall=rec.get("cl_f1"),
               cl_recall_wall=rec.get("cl_recall"), cl_precision_wall=rec.get("cl_precision"),
               gt_wall_len_m_wall=rec.get("gt_wall_len_m"), label_agreement=round(agree, 5))
    out["stage1_wall_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
    F = json.load(open(os.path.join(src, "floor_output.json")))
    pred = []
    for wl in F.get("walls", []):
        if wl.get("rejected"):
            continue
        pts = {p["id"]: p for p in wl.get("points", [])}
        for r_ in wl.get("rects", []):
            p1, p2 = pts.get(r_["p1_id"]), pts.get(r_["p2_id"])
            if p1 and p2:
                pred.append((np.array([p1["x"], p1["y"]]) / s, np.array([p2["x"], p2["y"]]) / s))
    G = np.zeros(deg.shape[:2], np.uint8)
    for a_, b_ in segs:
        cv2.line(G, tuple(int(round(v)) for v in a_), tuple(int(round(v)) for v in b_), 255, 1)
    n_all = int((G > 0).sum()); G[opening > 0] = 0; keep = int((G > 0).sum()) / max(n_all, 1)
    P_, R_, F1 = prf(pred, G, deg.shape, ds.TOL_M / s)
    gL = sum(np.linalg.norm(b_ - a_) for a_, b_ in segs) * s
    out.update(cl_precision=round(P_, 4), cl_recall=round(R_, 4), cl_f1=round(F1, 4), gt_wall_len_m=round(gL * keep, 2))
    json.dump(out, open(os.path.join(dst, "record.json"), "w"), indent=1, default=str)
    return out


if __name__ == "__main__":
    worst = 1.0
    for code in sorted(os.listdir(RUNS)):
        for cond in ds.CONDS:
            if os.path.exists(os.path.join(RUNS, code, cond, "record.json")):
                r = one(code, cond)
                worst = min(worst, r.get("label_agreement", 1.0))
        print(code, flush=True)
    print("lowest agreement of the rebuilt plain-wall label with the stored gt_mask.png:", worst)
