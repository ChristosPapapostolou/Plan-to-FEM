"""Robustness of the full chain to drawing degradation.

30 CubiCasa5K test plans (P01-P10 + X01-X20 drawn from the same 100 eligible plans,
seed 2027, same area bins; plans.csv) x 13 conditions (clean + 12 degradations) of F1_scaled.png (1 px = 1 cm):

  clean            the drawing as is (the paired reference)
  noise15, noise35 additive Gaussian noise, sigma 15 / 35 grey levels
  blur1, blur2     Gaussian blur, sigma 1 / 2 px
  jpeg30, jpeg10   JPEG re-encoding at quality 30 / 10
  rot2, rot4, rot8 skew by 2 / 4 / 8 deg, same canvas, white fill (Stage 2 rotates into the principal frame only
                   above 5 deg, so rot2/rot4 test the axis snapping and rot8 the principal frame)
  half             half resolution (1 px = 2 cm), INTER_AREA
  scan_mild        scan simulation: illumination ramp 0.85, sigma 8 noise, blur 0.8, 0.2% speckle, JPEG 50, 1 deg
  scan_strong      illumination ramp 0.65, sigma 20 noise, blur 1.4, 1% speckle, JPEG 25, 3 deg

Chain per run, as deployed (the drawing scale is a user input): Stage 1 on the degraded image ->
Stage 2 with --scale 0.01 (0.02 for `half`) -> consolidate -> Stage 4 -> export (revision defaults, 3 storeys x 3.0 m)
-> sanity -> OpenSees revision check + cracked solve. Code: PLAN2FEM_REPO (see README, code versions).

Per run: completion, Stage-1 wall IoU against the annotated walls (transformed with the image), wall-centreline
precision / recall / F1 of the Stage-2 vectorization against the annotated wall centrelines (tolerance 0.15 m),
total wall length, then the structural outputs (score, checks, columns, shear-wall ratio, concrete, periods, drift,
torsion). Paired differences against `clean` are in degrade_summary.py.
  python degrade_sweep.py [workers] [code,code,...] [cond,cond,...]   ->  runs/<code>/<cond>/record.json
"""
import csv, hashlib, json, math, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
ENG = os.path.join(EXP, "p01_p10")
WSB = os.path.join(EXP, "ws_b")
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
PY = sys.executable
sys.path.insert(0, ENG)
STOREYS, STOREY_H, TOL_M = 3, 3.0, 0.15
RUNS_DIR = os.environ.get("DEGRADE_RUNS", "runs")
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True)
CONDS = ["clean", "noise15", "noise35", "blur1", "blur2", "jpeg30", "jpeg10", "rot2", "rot4", "rot8", "half",
         "scan_mild", "scan_strong"]
SCAN = {"scan_mild": dict(ramp=0.85, sigma=8, blur=0.8, speck=0.002, q=50, rot=1.0),
        "scan_strong": dict(ramp=0.65, sigma=20, blur=1.4, speck=0.010, q=25, rot=3.0)}


def sh(cmd, timeout=1800):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(cmd[0] + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


def rng_for(code, cond):
    return np.random.default_rng(int(hashlib.sha1(f"{code}/{cond}".encode()).hexdigest()[:8], 16))


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def rot_matrix(shape, deg):
    h, w = shape[:2]
    return cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)


def degrade(img, code, cond):
    """Returns (degraded image, 2x3 affine image->degraded, scale m/px of the degraded image)."""
    I = np.eye(3)[:2].copy()
    r = rng_for(code, cond)
    f = img.astype(np.float32)
    if cond == "clean":
        return img, I, 0.01
    if cond.startswith("noise"):
        f = f + r.normal(0, float(cond[5:]), f.shape)
        return np.clip(f, 0, 255).astype(np.uint8), I, 0.01
    if cond.startswith("blur"):
        return cv2.GaussianBlur(img, (0, 0), float(cond[4:])), I, 0.01
    if cond.startswith("jpeg"):
        return jpeg(img, int(cond[4:])), I, 0.01
    if cond.startswith("rot"):
        M = rot_matrix(img.shape, float(cond[3:]))
        out = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                             borderValue=(255, 255, 255))
        return out, M, 0.01
    if cond == "half":
        out = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        return out, np.array([[0.5, 0, 0], [0, 0.5, 0]]), 0.02
    if cond in SCAN:
        p = SCAN[cond]
        h, w = img.shape[:2]
        a = r.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (np.cos(a) * xx / w + np.sin(a) * yy / h); t = (t - t.min()) / max(np.ptp(t), 1e-6)
        f = f * (1.0 - (1.0 - p["ramp"]) * t)[..., None]
        f = f + r.normal(0, p["sigma"], f.shape)
        f = np.clip(f, 0, 255).astype(np.uint8)
        f = cv2.GaussianBlur(f, (0, 0), p["blur"])
        sp = r.random((h, w))
        f[sp < p["speck"] / 2] = 0; f[sp > 1 - p["speck"] / 2] = 255
        M = rot_matrix(img.shape, p["rot"] * (1 if r.random() < 0.5 else -1))
        f = cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
        return jpeg(f, p["q"]), M, 0.01
    raise ValueError(cond)


def tf(P, A):
    P = np.asarray(P, float)
    return P @ A[:, :2].T + A[:, 2]


def gt_geometry(folder, A, shape):
    """Annotated walls on the degraded canvas: filled mask and centreline segments (px)."""
    import build_package as bp
    _, items, _ = bp.parse(folder)
    m = np.zeros(shape[:2], np.uint8); segs = []
    for h, _, P in items:
        if h != "Wall":
            continue
        Q = tf(P, A)
        cv2.fillPoly(m, [np.round(Q).astype(np.int32)], 255)
        (cx, cy), (w, hh), ang = cv2.minAreaRect(Q.astype(np.float32))
        L = max(w, hh); th = math.radians(ang if w >= hh else ang + 90)
        d = np.array([math.cos(th), math.sin(th)]) * L / 2
        segs.append((np.array([cx, cy]) - d, np.array([cx, cy]) + d))
    return m, segs


def centreline_prf(pred_segs, gt_segs, shape, tol_px):
    def draw(segs):
        c = np.zeros(shape[:2], np.uint8)
        for a, b in segs:
            cv2.line(c, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 255, 1)
        return c
    P, G = draw(pred_segs), draw(gt_segs)
    if not P.any() or not G.any():
        return 0.0, 0.0, 0.0
    dG = cv2.distanceTransform(255 - G, cv2.DIST_L2, 5); dP = cv2.distanceTransform(255 - P, cv2.DIST_L2, 5)
    prec = float((dG[P > 0] <= tol_px).mean()); rec = float((dP[G > 0] <= tol_px).mean())
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def sw_ratio(model, area):
    M = json.load(open(model)); N = {n["id"]: n for n in M["nodes"]}; ax = ay = 0.0
    for p in M["wall_panels"]:
        if p.get("story", 0) != 0 or p.get("role") != "shear":
            continue
        n = [N[i] for i in p["nodes"]]; zs = min(q["z"] for q in n)
        b = [q for q in n if abs(q["z"] - zs) < 1e-6][:2]
        dx, dy = b[1]["x"] - b[0]["x"], b[1]["y"] - b[0]["y"]; A = math.hypot(dx, dy) * p["thickness_m"]
        if abs(dx) >= abs(dy): ax += A
        else: ay += A
    return 100 * ax / area, 100 * ay / area


def run_one(job):
    code, folder, cond = job
    import build_package as bp
    out = os.path.join(HERE, RUNS_DIR, code, cond); os.makedirs(out, exist_ok=True)
    w = lambda f: os.path.join(out, f)  # noqa: E731
    rec = dict(code=code, folder=folder, cond=cond)
    t0 = time.time()
    try:
        d = os.path.join(bp.ROOT, folder.strip("/").replace("/", os.sep))
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        deg, A, s = degrade(img, code, cond)
        cv2.imwrite(w("input.png"), deg)
        gm, gsegs = gt_geometry(folder, A, deg.shape)
        cv2.imwrite(w("gt_mask.png"), gm)
        rec["scale_m_per_px"] = s
        sh(["stages/stage_1/stage_1.py", "-i", w("input.png"), "--out-dir", out])
        pm = cv2.imread(w("output_mask.png"), cv2.IMREAD_GRAYSCALE)
        if pm.shape != gm.shape:
            pm = cv2.resize(pm, (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST)
        a, b = pm > 127, gm > 127
        rec["stage1_wall_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
        sh(["stages/stage_2/stage_2.py", "-i", w("output_mask.png"), "-o", w("floor_output.json"),
            "-v", w("floor_vis.png"), "--scale", str(s)])
        F = json.load(open(w("floor_output.json")))
        rec["principal_rot_deg"] = (F.get("principal_frame") or {}).get("mask_rotation_deg", 0.0)
        rec["median_wall_thickness_m"] = F.get("median_wall_thickness_m")
        pts_segs, Lsum = [], 0.0
        for wl in F.get("walls", []):
            if wl.get("rejected"):
                continue
            pts = {p["id"]: p for p in wl.get("points", [])}
            for r_ in wl.get("rects", []):
                p1, p2 = pts.get(r_["p1_id"]), pts.get(r_["p2_id"])
                if p1 and p2:
                    pts_segs.append((np.array([p1["x"], p1["y"]]) / s, np.array([p2["x"], p2["y"]]) / s))
                    Lsum += math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])
        gL = sum(np.linalg.norm(b_ - a_) for a_, b_ in gsegs) * s
        P_, R_, F1 = centreline_prf(pts_segs, gsegs, deg.shape, TOL_M / s)
        rec.update(cl_precision=round(P_, 4), cl_recall=round(R_, 4), cl_f1=round(F1, 4),
                   wall_len_m=round(Lsum, 2), gt_wall_len_m=round(gL, 2), n_walls_s2=len(pts_segs))
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--sw-threshold", "0.10"])
        sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(STOREYS),
            "--floor-height", str(STOREY_H)])
        sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
        S = json.load(open(w("sanity_report.json")))
        rec.update(score=S.get("score"), checks={c["name"]: c["status"] for c in S.get("checks", [])})
        sys.path.insert(0, WSB); sys.path.insert(0, os.path.join(REPO, "tools"))
        import ws_b, opensees_check as oc
        rec.update(ws_b.model_metrics(w("model_fem.json")))
        if rec.get("area_m2"):
            rec["sw_ratio_X"], rec["sw_ratio_Y"] = (round(v, 3) for v in sw_ratio(w("model_fem.json"), rec["area_m2"]))
        so = oc.analyse(w("model_fem.json"), **CHECK)
        sc = oc.analyse(w("model_fem.json"), **dict(CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False))
        keep = ("ok", "n_float_members", "T1", "T_X", "T_Y", "max_beam_mid_mm", "roof_drift_X", "roof_drift_Y",
                "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "wall_shear_share_X", "wall_shear_share_Y",
                "n_hanging_nodes", "W_seismic_kN")
        rec.update({k: so.get(k) for k in keep})
        rec.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y")})
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-600:]
    rec["seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, WSB)
    import ws_b
    rec = ws_b._jsonable(rec)
    json.dump(rec, open(w("record.json"), "w"), indent=1, default=str)
    return rec


def main():
    plans = list(csv.DictReader(open(os.path.join(HERE, "plans.csv"), encoding="utf-8")))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    codes = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else [p["code"] for p in plans]
    conds = sys.argv[3].split(",") if len(sys.argv) > 3 else CONDS
    jobs = [(p["code"], p["folder"], c) for p in plans if p["code"] in codes for c in conds
            if not os.path.exists(os.path.join(HERE, RUNS_DIR, p["code"], c, "record.json"))]
    print(f"{len(jobs)} runs, {n} workers", flush=True)
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(run_one, jobs):
            done += 1
            print(f"{done}/{len(jobs)} {r['code']} {r['cond']} " + (("ERROR " + r["error"][:160]) if r.get("error") else
                  f"IoU {r.get('stage1_wall_iou')} F1 {r.get('cl_f1')} score {r.get('score')} cols {r.get('n_cols')} "
                  f"crT1 {r.get('cr_T1')}") + f" {r['seconds']}s  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
