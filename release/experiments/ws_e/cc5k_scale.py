"""CubiCasa5K scale test: the thickness-based scale estimator of Stage 2, with the prior taken from
train/val and evaluated on test, where the true scale is known (F1_scaled.png: 1 px = 1 cm).

Stage 2 assumes 10 mm/px and calibrates: k = 0.20 m / t_med, applied only if |k - 1| > 0.50 (auto_calibrate_floor),
where t_med is the length-weighted median wall thickness of the traced walls at the assumed scale. Each run records
t_med (captured inside Stage 2, before calibration), so any prior (target, deadband) can be evaluated offline.

Jobs (one Stage-2 run each, in process):
  trainval / gt / 1.0 : annotated walls of a random train+val sample (prior calibration)
  test / gt / r       : annotated walls of the test plans, mask resized by r (true scale 0.01 / r m/px)
  test / img / r      : F1_scaled.png resized by r, then Stage 1 and Stage 2 (the deployed chain)
Test plans: those whose room dimension labels confirm 1 SVG unit = 1 cm (p01_p10/cc5k_test_survey.csv).

  python cc5k_scale.py <arms: gt,img,trainval> <jobs> [n_trainval] [img ratios, e.g. 1.0,0.5,2.0]
Output: ws_e/cc5k/<split>_<arm>_<r>/<plan>.json; masks cached in ws_e/cc5k/masks/.
"""
import contextlib, csv, importlib.util, io, json, logging, os, random, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
ROOT = os.environ.get("CUBICASA_DIR", "cubicasa5k")   # folder with train.txt, val.txt, test.txt
OUT = os.environ.get("CC5K_OUT", os.path.join(HERE, "cc5k"))   # e.g. cc5k_fix: the same test with another Stage 2
MASKS = os.environ.get("CC5K_MASKS", os.path.join(HERE, "cc5k", "masks"))   # cc5k/masks_s0: retrained Stage 1
GT_RATIOS = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0)
PY = sys.executable
_M = {}


def _init():
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, os.path.join(EXP, "p01_p10"))
    spec = importlib.util.spec_from_file_location("stage_2_inproc", os.path.join(REPO, "stages", "stage_2", "stage_2.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["stage_2_inproc"] = m; spec.loader.exec_module(m)
    orig = m.auto_calibrate_floor

    def capture(data, **kw):
        ths, wts = [], []
        for w in data.get("walls", []):
            if w.get("rejected"):
                continue
            for r in w.get("rects", []):
                ths.append(float(r.get("thickness_m", 0.0))); wts.append(max(float(r.get("length_m", 0.0)), 1e-3))
        if ths:
            o = np.argsort(ths); t = np.asarray(ths)[o]; c = np.cumsum(np.asarray(wts)[o])
            _M["t_med"] = float(t[int(np.searchsorted(c, c[-1] / 2.0))])
            _M["n_rects"] = len(ths); _M["wall_len"] = float(sum(wts))
        out = orig(data, **kw)
        _M["k"] = out[1]
        return out
    m.auto_calibrate_floor = capture
    _M["s2"] = m


def gt_mask(folder):
    p = os.path.join(MASKS, folder.strip("/").replace("/", "_") + "_gt.png")
    if not os.path.exists(p):
        import cv2
        import build_package as bp
        d, items, _ = bp.parse(folder)
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        m = np.zeros(img.shape[:2], np.uint8)
        for h, _, P in items:
            if h == "Wall":
                cv2.fillPoly(m, [np.round(P).astype(np.int32)], 255)
        cv2.imwrite(p, m)
    return p


def s1_mask(folder, ratio=1.0):
    key = folder.strip("/").replace("/", "_") + ("" if ratio == 1.0 else f"_r{ratio:g}")
    p = os.path.join(MASKS, key + "_s1.png")
    if not os.path.exists(p):
        tmp = os.path.join(MASKS, "_s1_" + key); os.makedirs(tmp, exist_ok=True)
        src = os.path.join(ROOT, folder.strip("/").replace("/", os.sep), "F1_scaled.png")
        if ratio != 1.0:
            import cv2
            im = cv2.imread(src)
            src = os.path.join(tmp, "input.png")
            cv2.imwrite(src, cv2.resize(im, (round(im.shape[1] * ratio), round(im.shape[0] * ratio)),
                                        interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC))
        r = subprocess.run([PY, "stages/stage_1/stage_1.py", "-i", src, "--out-dir", tmp], cwd=REPO, capture_output=True,
                           text=True, timeout=1800, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode:
            raise RuntimeError("stage_1: " + (r.stderr or r.stdout)[-300:])
        os.replace(os.path.join(tmp, "output_mask.png"), p)
    return p


def one(job):
    split, folder, arm, ratio = job
    od = os.path.join(OUT, f"{split}_{arm}_{ratio:g}"); os.makedirs(od, exist_ok=True)
    rp = os.path.join(od, folder.strip("/").replace("/", "_") + ".json")
    if os.path.exists(rp):
        return None
    import cv2
    rec = dict(split=split, folder=folder, arm=arm, ratio=ratio, true_m_per_px=0.01 / ratio); t0 = time.time()
    w = os.path.join(OUT, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    try:
        src = gt_mask(folder) if arm == "gt" else s1_mask(folder, ratio)
        if arm == "img":   # Stage-1 mask vs the annotation, at the annotation's resolution
            gm = cv2.imread(gt_mask(folder), 0); pm = cv2.imread(src, 0)
            if pm.shape != gm.shape:
                pm = cv2.resize(pm, (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST)
            rec["stage1_wall_iou"] = float(((pm > 127) & (gm > 127)).sum() / max(((pm > 127) | (gm > 127)).sum(), 1))
        m = cv2.imread(src, 0)
        if ratio != 1.0 and arm == "gt":
            m = cv2.resize(m, (max(1, round(m.shape[1] * ratio)), max(1, round(m.shape[0] * ratio))),
                           interpolation=cv2.INTER_AREA)
            m = np.where(m >= 128, 255, 0).astype(np.uint8)
        mp = os.path.join(w, "mask.png"); cv2.imwrite(mp, m)
        for k in ("t_med", "k", "n_rects", "wall_len"):
            _M.pop(k, None)
        old = sys.argv
        sys.argv = ["stage_2", "-i", mp, "-o", os.path.join(w, "fo.json"), "-v", os.path.join(w, "fo.png")]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _M["s2"].main()
        finally:
            sys.argv = old
        F = json.load(open(os.path.join(w, "fo.json")))
        rec.update(t_med_at_prior=_M.get("t_med"), k=_M.get("k"), n_rects=_M.get("n_rects"), est_m_per_px=F.get("scale_m_per_px"),
                   mask_px=list(m.shape))
        rec["ratio_est_true"] = rec["est_m_per_px"] / rec["true_m_per_px"] if rec["est_m_per_px"] else None
        # implied true drawn thickness (m): t_med at the assumed 0.01 m/px, times true/assumed
        rec["t_med_true_m"] = _M["t_med"] * rec["true_m_per_px"] / 0.01 if _M.get("t_med") else None
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-400:]
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(rp, "w"), indent=1)
    return folder, arm, ratio, rec.get("error")


def test_plans():
    S = list(csv.DictReader(open(os.path.join(EXP, "p01_p10", "cc5k_test_survey.csv"), encoding="utf-8")))
    ok = []
    for r in S:
        try:
            s, sp = float(r["scale_m_per_unit"]), float(r["scale_spread"])
        except ValueError:
            continue
        if abs(s / 0.01 - 1) <= 0.02 and sp <= 0.05:
            ok.append(r["folder"])
    return ok


def main():
    arms = sys.argv[1].split(","); jobs = int(sys.argv[2])
    n_tv = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    img_r = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.0]
    os.makedirs(MASKS, exist_ok=True)
    T = test_plans(); J = []
    if "trainval" in arms:
        tv = [x.strip() for f in ("train.txt", "val.txt") for x in open(os.path.join(ROOT, f)) if x.strip()]
        random.Random(2026).shuffle(tv)
        J += [("trainval", f, "gt", 1.0) for f in tv[:n_tv]]
    if "gt" in arms:
        J += [("test", f, "gt", r) for f in T for r in GT_RATIOS]
    if "img" in arms:
        J += [("test", f, "img", r) for r in img_r for f in T]
    print(f"{len(T)} test plans with confirmed 1 cm units; {len(J)} jobs; {jobs} workers; repo {REPO}", flush=True)
    t0 = time.time(); n = 0
    with Pool(jobs, initializer=_init, maxtasksperchild=100) as pool:
        for res in pool.imap_unordered(one, J):
            n += 1
            if res and (res[3] or n % 100 == 0):
                print(f"{n}/{len(J)} {res[0]} {res[1]} {res[2]} {res[3] or ''} {time.time() - t0:.0f}s", flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
