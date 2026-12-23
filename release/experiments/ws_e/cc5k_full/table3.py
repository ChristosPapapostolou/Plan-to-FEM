"""Table 3 (Stage 2 against the CubiCasa5K wall annotations) from the full test experiment, both arms.

Reads runs/<key>/<arm>/floor_output.json (the Stage-2 output at the supplied 0.01 m/px) and recomputes the measures of
the submitted Table 3 (release/submitted_version/analysis/bench_stage2.py), with the junction definition of cc5k_full.junctions:
  centreline deviation : mean perpendicular offset of a matched predicted segment from its annotated centreline (px),
                         median over all matched pairs
  endpoint error       : annotated segments matched by exactly one predicted segment, mean distance of its two endpoints
                         to the nearer annotated endpoints (px), median over segments
  segment P / R / F1   : pooled over plans (as submitted) and median over plans
  thickness error      : |t_pred - t_gt| / t_gt over matched pairs, median
  plan dimensions      : relative error of the x / y extent of the centreline endpoints, median over plans
  junction P / R       : median and mean over plans
  segments per annotated wall : n_pred / n_gt, median over plans
Matching: angle <= 15 deg, perpendicular offset <= 10 px, overlap >= 50% of the shorter segment, greedy by overlap.
  python table3.py  ->  table3.json, prints the table
"""
import json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C  # noqa: E402
import cc5k_full as X  # noqa: E402


def pairs(gt, pr):
    cand = []
    for i, p in enumerate(pr):
        ap = X.seg_angle(p["p1"], p["p2"])
        for j, g in enumerate(gt):
            if X.ang_diff(ap, X.seg_angle(g["p1"], g["p2"])) > X.ANG_TOL:
                continue
            d, ov = X.perp_and_overlap(p, g)
            if d <= X.TAU and ov >= X.OVERLAP:
                cand.append((ov, -d, i, j))
    cand.sort(reverse=True); used, out, mm = set(), [], {}
    for ov, nd, i, j in cand:
        if i in used:
            continue
        used.add(i); out.append((i, j, -nd)); mm.setdefault(j, []).append(i)
    return out, mm


res = {}
for arm in ("gt", "img"):
    A = dict(tp=0, n_pred=0, n_gt=0, mg=0); perp, endp, thick, dx, dy, P, R, F, JP, JR, frag = ([] for _ in range(11))
    P30 = []
    for folder in C.plans():
        d = os.path.join(HERE, "runs", C.key(folder), arm)
        Fo = json.load(open(os.path.join(d, "floor_output.json")))
        img = cv2.imread(C.image_path(folder))
        _, _, gt = C.reference(folder, img.shape)
        pr = X.pred_segments(Fo)
        pp, mm = pairs(gt, pr)
        A["tp"] += len(pp); A["n_pred"] += len(pr); A["n_gt"] += len(gt); A["mg"] += len(mm)
        p_ = len(pp) / max(len(pr), 1); r_ = len(mm) / max(len(gt), 1)
        P.append(p_); R.append(r_); F.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        long_ = [k for k, s in enumerate(pr) if s["L"] >= 30]
        P30.append(sum(1 for i, _, _ in pp if pr[i]["L"] >= 30) / max(len(long_), 1))
        frag.append(len(pr) / max(len(gt), 1))
        for i, j, dev in pp:
            perp.append(dev)
            if gt[j]["t"] > 1e-6 and pr[i]["t"] > 0:
                thick.append(abs(pr[i]["t"] - gt[j]["t"]) / gt[j]["t"])
        for j, ids in mm.items():
            if len(ids) == 1:
                p, g = pr[ids[0]], gt[j]
                e1 = min(np.linalg.norm(p["p1"] - g["p1"]), np.linalg.norm(p["p1"] - g["p2"]))
                e2 = min(np.linalg.norm(p["p2"] - g["p1"]), np.linalg.norm(p["p2"] - g["p2"]))
                endp.append((e1 + e2) / 2)
        jp, jr, _, _ = X.junction_pr(gt, pr)
        if jp is not None:
            JP.append(jp); JR.append(jr)
        gp = np.array([q for s in gt for q in (s["p1"], s["p2"])]); ppt = np.array([q for s in pr for q in (s["p1"], s["p2"])])
        gw, gh = np.ptp(gp[:, 0]), np.ptp(gp[:, 1]); pw, ph = np.ptp(ppt[:, 0]), np.ptp(ppt[:, 1])
        dx.append(abs(pw - gw) / gw); dy.append(abs(ph - gh) / gh)
    Pp, Rp = A["tp"] / A["n_pred"], A["mg"] / A["n_gt"]
    res[arm] = dict(n_plans=len(P), n_pairs=len(perp), perp_dev_px_median=float(np.median(perp)),
                    perp_dev_px_mean=float(np.mean(perp)), endpoint_err_px_median=float(np.median(endp)),
                    seg_precision_pooled=Pp, seg_recall_pooled=Rp, seg_f1_pooled=2 * Pp * Rp / (Pp + Rp),
                    seg_precision_median=float(np.median(P)), seg_recall_median=float(np.median(R)),
                    seg_f1_median=float(np.median(F)), seg_precision_ge30cm_median=float(np.median(P30)),
                    thickness_rel_err_median=float(np.median(thick)),
                    dim_err_x_median=float(np.median(dx)), dim_err_y_median=float(np.median(dy)),
                    junction_precision_median=float(np.median(JP)), junction_recall_median=float(np.median(JR)),
                    junction_precision_mean=float(np.mean(JP)), junction_recall_mean=float(np.mean(JR)), n_junction_plans=len(JP),
                    segments_per_gt_median=float(np.median(frag)))
json.dump(res, open(os.path.join(HERE, "table3.json"), "w"), indent=1)
for k in res["gt"]:
    print(f"{k:32s} {res['gt'][k]:10.4f} {res['img'][k]:10.4f}")
