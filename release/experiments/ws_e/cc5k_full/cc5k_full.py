"""Full CubiCasa5K test experiment: Stages 2-5 on all 387 test plans, from the annotated walls and
from the Stage-1 prediction, with the drawing scale supplied (0.01 m/px).

Arms (same reference for both):
  gt  : annotated walls with the door and window polygons removed (the Stage-1 training label)
  img : the deployed Stage-1 mask (masks_gpu.py)
Per run: Stage-1 IoU (img), vectorization against the annotated wall centrelines (segment P/R/F1 and junction P/R (bench_stage2.py criteria, junctions
including T-junctions, see junctions()); pixel centreline P/R/F1 within 0.15 m with the opening pixels removed; wall length over
the annotated length outside openings), graph size, coherence score and checks, model metrics (ws_b.model_metrics),
and the OpenSees gross and cracked runs (settings of p01_p10/run_pipeline.py).
Scale: 1 px = 1 cm is confirmed from room dimensions on 306 plans (ws_e/cc5k_scale.test_plans); flagged per plan.

  python cc5k_full.py [workers] [limit]      -> runs/<key>/<arm>/record.json (resumable), records.csv
"""
import csv, json, math, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

EXP = C.EXP
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
WSB = os.path.join(EXP, "ws_b")
PY = sys.executable
RUNS = os.path.join(HERE, "runs")
SCALE, STOREYS, STOREY_H, TOL_M = 0.01, 3, 3.0, 0.15
ANG_TOL, OVERLAP, TAU, JUNC_TAU = 15.0, 0.50, 10.0, 15.0          # bench_stage2.py criteria (px at 1 cm/px)
JUNC_MIN_LEN = 30.0                                                 # px: 0.30 m
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True)


def sh(cmd, timeout=1800):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(cmd[0] + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


# ------------------------------------------------------------------ vectorization metrics (bench_stage2.py)
def seg_angle(p1, p2):
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0


def ang_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def perp_and_overlap(pred, gt):
    g1, g2 = gt["p1"], gt["p2"]; v = g2 - g1; Lg = float(np.linalg.norm(v))
    if Lg < 1e-6:
        return 1e9, 0.0
    u = v / Lg; n = np.array([-u[1], u[0]])
    d1 = abs(float(np.dot(pred["p1"] - g1, n))); d2 = abs(float(np.dot(pred["p2"] - g1, n)))
    t1 = float(np.dot(pred["p1"] - g1, u)); t2 = float(np.dot(pred["p2"] - g1, u))
    lo, hi = min(t1, t2), max(t1, t2)
    ov = max(0.0, min(hi, Lg) - max(lo, 0.0)); denom = max(min(Lg, abs(hi - lo)), 1e-6)
    return (d1 + d2) / 2.0, ov / denom


def seg_match(gt_segs, pr_segs):
    cand = []
    for i, p in enumerate(pr_segs):
        ap = seg_angle(p["p1"], p["p2"])
        for j, g in enumerate(gt_segs):
            if ang_diff(ap, seg_angle(g["p1"], g["p2"])) > ANG_TOL:
                continue
            d, ov = perp_and_overlap(p, g)
            if d <= TAU and ov >= OVERLAP:
                cand.append((ov, -d, i, j))
    cand.sort(reverse=True); used, matched = set(), set()
    for ov, nd, i, j in cand:
        if i not in used:
            used.add(i); matched.add(j)
    P = len(used) / max(len(pr_segs), 1); R = len(matched) / max(len(gt_segs), 1)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def junctions(segs, tau=JUNC_TAU, min_len=JUNC_MIN_LEN):
    """Wall junctions (L, T and X): an endpoint of one centreline that lies within tau + half the thickness of another
    centreline at more than 30 degrees (a collinear continuation is not a junction). The junction is placed at the endpoint's projection onto that centreline, so annotated walls (whose
    centrelines stop at the face of the wall they meet) and Stage-2 walls (which share a point) are located alike.
    Segments shorter than min_len (jamb returns at openings) take no part. Points within tau are merged. (bench_stage2.py clustered endpoints only, which misses annotated T-junctions.)"""
    segs = [s for s in segs if s["L"] >= min_len]
    if len(segs) < 2:
        return np.zeros((0, 2))
    A = np.array([s["p1"] for s in segs]); B = np.array([s["p2"] for s in segs]); V = B - A
    VV = np.maximum((V * V).sum(1), 1e-9); T = np.array([s.get("t", 0.0) for s in segs])
    ang = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 180.0
    pts = []
    for i, s in enumerate(segs):
        dang = np.abs(ang - ang[i]) % 180.0; collinear = np.minimum(dang, 180.0 - dang) < 30.0
        for e in (s["p1"], s["p2"]):
            t = np.clip(((e - A) * V).sum(1) / VV, 0, 1); proj = A + t[:, None] * V
            d = np.linalg.norm(proj - e, axis=1); d[collinear] = np.inf
            j = int(np.argmin(d))
            if d[j] <= tau + T[j] / 2:
                pts.append(proj[j])
    if not pts:
        return np.zeros((0, 2))
    P = np.array(pts); used = np.zeros(len(P), bool); out = []
    for i in range(len(P)):
        if used[i]:
            continue
        idx = np.where((np.linalg.norm(P - P[i], axis=1) <= tau) & (~used))[0]; used[idx] = True
        out.append(P[idx].mean(axis=0))
    return np.array(out)


def junction_pr(gt_segs, pr_segs):
    G, P = junctions(gt_segs), junctions(pr_segs)
    if not len(G) or not len(P):
        return None, None, len(G), len(P)
    D = np.linalg.norm(G[:, None, :] - P[None, :, :], axis=2)
    return float((D.min(axis=0) <= JUNC_TAU).mean()), float((D.min(axis=1) <= JUNC_TAU).mean()), len(G), len(P)


def centreline_prf(pr_segs, gt_segs, opening, shape, tol_px):
    import cv2

    def draw(segs):
        c = np.zeros(shape[:2], np.uint8)
        for s in segs:
            cv2.line(c, tuple(int(round(v)) for v in s["p1"]), tuple(int(round(v)) for v in s["p2"]), 255, 1)
        return c
    Pm, G = draw(pr_segs), draw(gt_segs)
    n_all = int((G > 0).sum()); G[opening > 0] = 0; keep = int((G > 0).sum()) / max(n_all, 1)
    if not Pm.any() or not G.any():
        return 0.0, 0.0, 0.0, keep
    dG = cv2.distanceTransform(255 - G, cv2.DIST_L2, 5); dP = cv2.distanceTransform(255 - Pm, cv2.DIST_L2, 5)
    p = float((dG[Pm > 0] <= tol_px).mean()); r = float((dP[G > 0] <= tol_px).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), keep


def pred_segments(F):
    s = float(F.get("scale_m_per_px") or SCALE); out = []
    for wl in F.get("walls", []):
        if wl.get("rejected"):
            continue
        pts = {p["id"]: p for p in wl.get("points", [])}
        for r_ in wl.get("rects", []):
            a, b = pts.get(r_["p1_id"]), pts.get(r_["p2_id"])
            if a and b:
                p1 = np.array([a["x"], a["y"]]) / s; p2 = np.array([b["x"], b["y"]]) / s
                if np.linalg.norm(p2 - p1) > 1e-6:
                    out.append(dict(p1=p1, p2=p2, L=float(np.linalg.norm(p2 - p1)),
                                    t=float(r_.get("thickness_m") or 0.0) / s))
    return out


def sw_ratio(model, area):
    """Story-1 shear-wall area per direction over the floor area, % (as ws_e/degrade/degrade_sweep.py)."""
    M = json.load(open(model)); N = {n["id"]: n for n in M["nodes"]}; ax = ay = 0.0
    for p in M["wall_panels"]:
        if p.get("story", 0) != 0 or p.get("role") != "shear":
            continue
        n = [N[i] for i in p["nodes"]]; zs = min(q["z"] for q in n)
        b = [q for q in n if abs(q["z"] - zs) < 1e-6][:2]
        dx, dy = b[1]["x"] - b[0]["x"], b[1]["y"] - b[0]["y"]; A = math.hypot(dx, dy) * p["thickness_m"]
        if abs(dx) >= abs(dy):
            ax += A
        else:
            ay += A
    return 100 * ax / area, 100 * ay / area


# ------------------------------------------------------------------ one run
def run_one(job):
    folder, arm, confirmed = job
    import cv2
    out = os.path.join(RUNS, C.key(folder), arm); w = lambda f: os.path.join(out, f)  # noqa: E731
    if os.path.exists(w("record.json")):
        r = json.load(open(w("record.json")))
        if not r.get("error"):
            return r
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    rec = dict(key=C.key(folder), folder=folder, arm=arm, category=folder.strip("/").split("/")[0],
               scale_confirmed=confirmed)
    t0 = time.time()
    try:
        img = cv2.imread(C.image_path(folder))
        label, opening, gsegs = C.reference(folder, img.shape)
        rec["n_gt_walls"] = len(gsegs)
        if arm == "gt":
            cv2.imwrite(w("mask.png"), label)
        else:
            pm = cv2.imread(C.mask_path(folder), cv2.IMREAD_GRAYSCALE)
            if pm is None:
                raise FileNotFoundError(C.mask_path(folder))
            if pm.shape != label.shape:
                pm = cv2.resize(pm, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_NEAREST)
            a, b = pm > 127, label > 127
            rec["stage1_wall_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
            cv2.imwrite(w("mask.png"), pm)
        sh(["stages/stage_2/stage_2.py", "-i", w("mask.png"), "-o", w("floor_output.json"),
            "-v", w("floor_vis.png"), "--scale", str(SCALE)])
        F = json.load(open(w("floor_output.json")))
        psegs = pred_segments(F)
        sp, sr, sf = seg_match(gsegs, psegs)
        jp, jr, ngj, npj = junction_pr(gsegs, psegs)
        cp, cr, cf, keep = centreline_prf(psegs, gsegs, opening, img.shape, TOL_M / SCALE)
        gL = sum(s["L"] for s in gsegs) * SCALE * keep
        rec.update(n_segments=len(psegs), seg_precision=round(sp, 4), seg_recall=round(sr, 4), seg_f1=round(sf, 4),
                   junction_precision=None if jp is None else round(jp, 4),
                   junction_recall=None if jr is None else round(jr, 4), n_gt_junctions=ngj, n_pred_junctions=npj,
                   cl_precision=round(cp, 4), cl_recall=round(cr, 4), cl_f1=round(cf, 4),
                   wall_len_m=round(sum(s["L"] for s in psegs) * SCALE, 2), gt_wall_len_m=round(gL, 2),
                   median_wall_thickness_m=F.get("median_wall_thickness_m"))
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        K = json.load(open(w("floor_consolidated.json")))
        rec.update(n_walls_consolidated=len(K.get("walls", [])),
                   n_rects_consolidated=sum(len(x.get("rects", [])) for x in K.get("walls", [])),
                   n_points_consolidated=sum(len(x.get("points", [])) for x in K.get("walls", [])))
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--sw-threshold", "0.10"])
        sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(STOREYS),
            "--floor-height", str(STOREY_H)])
        sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
        S = json.load(open(w("sanity_report.json")))
        rec.update(score=S.get("score"), n_warn=S.get("n_warn"), n_fail=S.get("n_fail"),
                   checks={c["name"]: c["status"] for c in S.get("checks", [])})
        sys.path.insert(0, WSB); sys.path.insert(0, os.path.join(REPO, "tools"))
        import ws_b, opensees_check as oc
        rec.update(ws_b.model_metrics(w("model_fem.json")))
        if rec.get("area_m2"):
            rec["sw_ratio_X"], rec["sw_ratio_Y"] = (round(v, 3) for v in sw_ratio(w("model_fem.json"), rec["area_m2"]))
        so = oc.analyse(w("model_fem.json"), **CHECK)
        sc = oc.analyse(w("model_fem.json"), **dict(CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False))
        keep_k = ("ok", "n_float_members", "T1", "T_X", "T_Y", "max_beam_mid_mm", "min_span_over_defl", "roof_drift_X",
                  "roof_drift_Y", "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc", "torsion_ratio_Y_acc",
                  "wall_shear_share_X", "wall_shear_share_Y", "n_hanging_nodes", "W_seismic_kN", "n_degenerate_shells")
        rec.update({k: so.get(k) for k in keep_k})
        rec.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y")})
        for f in ("floor_vis.png", "enrich_vis.png"):            # keep the disk use of 774 runs modest
            if os.path.exists(w(f)):
                os.remove(w(f))
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-600:]
    rec["seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, WSB)
    import ws_b
    rec = ws_b._jsonable(rec)
    json.dump(rec, open(w("record.json"), "w"), indent=1, default=str)
    return rec


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    sys.path.insert(0, os.path.dirname(HERE))
    import cc5k_scale
    conf = set(cc5k_scale.test_plans())
    P = C.plans()[:lim]
    missing = [p for p in P if not os.path.exists(C.mask_path(p))]
    if missing:
        sys.exit(f"{len(missing)} Stage-1 masks missing; run masks_gpu.py first")
    jobs = [(p, arm, p in conf) for p in P for arm in ("gt", "img")]
    t0 = time.time(); recs = []
    with ProcessPoolExecutor(n) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            recs.append(r)
            if i % 20 == 0 or r.get("error"):
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", r["key"], r["arm"], (r.get("error") or "")[:160],
                      flush=True)
    keys = sorted({k for r in recs for k in r if not isinstance(r[k], dict)}, key=lambda k: (k not in ("key", "arm"), k))
    with open(os.path.join(HERE, "records.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(recs)
    json.dump(recs, open(os.path.join(HERE, "records.json"), "w"), indent=1, default=str)
    print("DONE", len(recs), "runs,", sum(1 for r in recs if r.get("error")), "errors,", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
