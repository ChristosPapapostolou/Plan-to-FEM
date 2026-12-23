"""Wall-thickness sensitivity: effect of a +-25 / +-50 mm thickness error on the revision system.

Two arms per plan and offset d in {-50, -25, 0, +25, +50} mm:
  pipeline : the drawn thickness of every wall in the Stage-4 input is changed by d (at least 0.05 m), then Stage 4
             (revision selector), export, check and solve. Captures threshold effects: the partition filter
             (<= 0.125 m), the budget counted at the structural thickness (<= 0.25 m), the EN 1998 wall/column rule.
  model    : the d = 0 model with the thickness of every wall panel (shear and gravity walls) changed by d (at least
             0.10 m); layout fixed. Isolates the stiffness and mass effect.
Response per run: sanity (score, eccentricity verdict), storey-1 shear-wall ratio per direction, columns, concrete,
revision check (conform, beam_sub 4, acc. ecc. 0.05): T1, torsion ratios; cracked solve (0.5): T1, roof drift.

Plan sets:
  P   : CubiCasa5K test plans P01-P10, deployed image arm (p01_p10/runs/<code>_image/floor_consolidated.json),
        3 storeys x 3.0 m.
  MSD : random MSD plans (seed 2026) at the true scale (msd_full/stage4in_true), 4 storeys x 3.0 m.

  python thickness_sens.py <P|MSD|P,MSD> <jobs> [n_msd]
Output: ws_e/thick/<set>_<plan>.json; summary by thickness_summary.py.
"""
import contextlib, copy, importlib.util, io, json, logging, os, random, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
OUT = os.path.join(HERE, "thick")
DELTAS = (-0.050, -0.025, 0.0, 0.025, 0.050)
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=False)
STOREYS = {"P": 3, "MSD": 4}
_M = {}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def _init():
    logging.disable(logging.CRITICAL)
    for d in ("etabs", "tools"):
        sys.path.insert(0, os.path.join(REPO, d))
    sys.path.insert(0, os.path.join(EXP, "ws_b"))
    _M["S4"] = _load("stage_4_inproc", os.path.join(REPO, "stages", "stage_4", "stage_4.py"))
    for f in ("visualize", "visualize_predictions", "visualize_gnn_graph"):
        if hasattr(_M["S4"], f):
            setattr(_M["S4"], f, lambda *a, **k: None)
    _M["X"] = _load("export", os.path.join(REPO, "etabs", "export.py"))
    _M["SN"] = _load("sanity", os.path.join(REPO, "etabs", "sanity.py"))
    _M["O"] = _load("opensees_check", os.path.join(REPO, "tools", "opensees_check.py"))
    _M["W"] = _load("ws_b", os.path.join(EXP, "ws_b", "ws_b.py"))
    from reselect import strip
    _M["strip"] = strip


def _main(mod, argv):
    old = sys.argv; sys.argv = ["x"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return mod.main()
    finally:
        sys.argv = old


def sw_ratio(model):
    M = json.load(open(model)); N = {n["id"]: np.array([n["x"], n["y"], n["z"]], float) for n in M["nodes"]}
    slabs0 = [s for s in M.get("slabs", []) if s.get("story") == 0]
    A = sum(_M["W"].poly_area([N[i][:2] for i in s["nodes"]]) for s in slabs0)
    q = {"X": 0.0, "Y": 0.0}
    for wp in M["wall_panels"]:
        if wp["story"] != 0 or not wp.get("is_shear_wall"):
            continue
        P = np.array([N[i] for i in wp["nodes"]]); b = P[np.abs(P[:, 2] - P[:, 2].min()) < 1e-3][:, :2]
        d = b[-1] - b[0]; q["X" if abs(d[0]) >= abs(d[1]) else "Y"] += float(np.hypot(*d)) * wp["thickness_m"]
    return {f"sw_ratio_{o}": v / A if A else None for o, v in q.items()}


def evaluate(model, sanity, n_storeys):
    r = {}
    _main(_M["SN"], ["-i", model, "-o", sanity])
    S = json.load(open(sanity))
    r.update(score=S["score"], checks={c["name"]: c["status"] for c in S["checks"]},
             ecc_value=next((c.get("value") for c in S["checks"] if c["name"] == "eccentricity"), None))
    mm = _M["W"].model_metrics(model, n_storeys=n_storeys)
    r.update({k: mm.get(k) for k in ("area_m2", "n_cols", "conc_m3_per_m2", "n_sw_panels")})
    r.update(sw_ratio(model))
    with contextlib.redirect_stdout(io.StringIO()):
        so = _M["O"].analyse(model, **CHECK)
        sc = _M["O"].analyse(model, **dict(CHECK, crack=0.5, acc_ecc=0.0))
    r.update({k: so.get(k) for k in ("ok", "T1", "T_X", "T_Y", "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc",
                                      "torsion_ratio_Y_acc", "wall_shear_share_X", "wall_shear_share_Y", "W_seismic_kN",
                                      "n_float_members")})
    r.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "roof_drift_X", "roof_drift_Y")})
    return r


def one(job):
    sset, pid, src = job
    rp = os.path.join(OUT, f"{sset}_{pid}.json")
    if os.path.exists(rp):
        return None
    w = os.path.join(OUT, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    W = lambda f: os.path.join(w, f)  # noqa: E731
    ns = STOREYS[sset]; rec = dict(set=sset, plan=pid, src=src, runs=[]); t0 = time.time()
    base_in = _M["strip"](json.load(open(src)))
    for d in DELTAS:                                     # pipeline arm
        run = dict(arm="pipeline", delta=d)
        try:
            E = copy.deepcopy(base_in); n_clamp = 0
            for wl in E["walls"]:
                for r in wl.get("rects", []):
                    t = r["thickness_m"] + d
                    n_clamp += t < 0.05
                    r["thickness_m"] = round(max(t, 0.05), 4)
            run["n_clamped"] = n_clamp
            json.dump(E, open(W("in.json"), "w"))
            if _main(_M["S4"], ["-i", W("in.json"), "-o", W("fe.json"), "--sw-threshold", "0.10", "-v", os.devnull,
                                "--pred-vis", os.devnull, "--graph-vis", os.devnull]) == 2:
                raise RuntimeError("Stage 4: empty graph")
            sel = json.load(open(W("fe.json"))).get("sw_selection") or {}
            run.update(n_partitions=sel.get("n_partitions"), n_balanced=sel.get("n_balanced"))
            m = W(f"m_{d:+.3f}.json")
            _main(_M["X"], ["-i", W("fe.json"), "-o", m, "--stories", str(ns), "--floor-height", "3.0"])
            run.update(evaluate(m, W("s.json"), ns))
        except Exception as e:  # noqa: BLE001
            run["error"] = repr(e)[-400:]
        rec["runs"].append(run)
    base = W("m_+0.000.json")
    for d in DELTAS:                                     # model arm (d = 0 is the pipeline base)
        if d == 0.0:
            continue
        run = dict(arm="model", delta=d)
        try:
            M = json.load(open(base)); n_clamp = 0
            for wp in M["wall_panels"]:
                t = wp["thickness_m"] + d; n_clamp += t < 0.10
                wp["thickness_m"] = round(max(t, 0.10), 4)
            run["n_clamped"] = n_clamp
            m = W(f"mm_{d:+.3f}.json"); json.dump(M, open(m, "w"))
            run.update(evaluate(m, W("s.json"), ns))
        except Exception as e:  # noqa: BLE001
            run["error"] = repr(e)[-400:]
        rec["runs"].append(run)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(_M["W"]._jsonable(rec), open(rp + ".tmp", "w"), default=str); os.replace(rp + ".tmp", rp)
    return sset, pid, rec["seconds"], sum(1 for r in rec["runs"] if r.get("error"))


def jobs_for(sets, n_msd):
    J = []
    if "P" in sets:
        for k in range(1, 11):
            c = f"P{k:02d}"
            J.append(("P", c, os.path.join(EXP, "p01_p10", os.environ.get("P_RUNS", "runs"), f"{c}_image",
                                           "floor_consolidated.json")))   # P_RUNS=runs_scaled: scale supplied
    if "MSD" in sets:
        d = os.path.join(EXP, "msd_full", "stage4in_true")
        ids = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
        random.Random(2026).shuffle(ids)
        J += [("MSD", i, os.path.join(d, f"{i}.json")) for i in ids[:n_msd]]
    return J


def main():
    sets = sys.argv[1].split(","); jobs = int(sys.argv[2]); n_msd = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    os.makedirs(os.path.join(OUT, "_w"), exist_ok=True)
    J = jobs_for(sets, n_msd)
    print(f"{len(J)} plans, {jobs} workers, repo {REPO}", flush=True)
    t0 = time.time()
    with Pool(jobs, initializer=_init, maxtasksperchild=10) as pool:
        for res in pool.imap_unordered(one, J):
            if res:
                print(f"{res[0]} {res[1]} {res[2]}s errors {res[3]}  elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
