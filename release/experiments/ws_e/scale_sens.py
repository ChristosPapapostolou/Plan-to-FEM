"""Scale-error sensitivity: a +-10 / +-20% error in the drawing scale, in two arms.

For e in {-0.20, -0.10, 0, +0.10, +0.20}:
  pipeline : the Stage-4 input (Stage-2 vectorization) is scaled by (1 + e) - coordinates, lengths and drawn
             thicknesses, as a wrong m/px would scale them - then Stage 4 (revision selector), export, check and
             solve. Member selection can change (budget, partition filter, grid spacing, EN 1998 wall/column rule).
  model    : the e = 0 model scaled geometrically in plan by (1 + e) (node x, y); members, sections, storey height
             unchanged. Pure similarity, no threshold effects.
The vectorization itself is not rerun: Stage-2 tolerances act on the pixel layout and are left out (stated).
Also recorded: whether the deployed Stage-2 calibration would have caught the error (|0.20 / t_med - 1| > 0.50,
t_med = length-weighted median drawn thickness after scaling), and the agreement of the shear-wall layout with the
e = 0 layout (length F1 within 0.30 m, after scaling back by 1 / (1 + e)).

Plans: the same sets as thickness_sens.py (P01-P10 image arm, 3 storeys; MSD at the true scale, seed 2026, 4 storeys).

  python scale_sens.py <P|MSD|P,MSD> <jobs> [n_msd]
Output: ws_e/scale/<set>_<plan>.json
"""
import copy, json, os, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(EXP, "ws_c"))
import thickness_sens as TS  # noqa: E402

OUT = os.path.join(HERE, "scale")
ERRS = (-0.20, -0.10, 0.0, 0.10, 0.20)


def t_med(E):
    ths, wts = [], []
    for w in E["walls"]:
        if w.get("rejected"):
            continue
        for r in w.get("rects", []):
            ths.append(r["thickness_m"]); wts.append(max(r["length_m"], 1e-3))
    o = np.argsort(ths); t = np.asarray(ths)[o]; c = np.cumsum(np.asarray(wts)[o])
    return float(t[int(np.searchsorted(c, c[-1] / 2.0))])


def segs(model, f=1.0):
    import structgan_compare as SG
    return [(a / f, b / f, o, t) for a, b, o, t in SG.sw_segments(model)]


def agreement(model, base, f):
    import structgan_compare as SG
    A, B = segs(model, f), segs(base)
    ta, ha = SG._covered(A, B, SG.MATCH_TOL); tb, hb = SG._covered(B, A, SG.MATCH_TOL)
    P = ha / ta if ta else None; R = hb / tb if tb else None
    return dict(sw_f1_vs_base=2 * P * R / (P + R) if P and R else 0.0, sw_len_m=ta)


def one(job):
    sset, pid, src = job
    rp = os.path.join(OUT, f"{sset}_{pid}.json")
    if os.path.exists(rp):
        return None
    w = os.path.join(OUT, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    W = lambda f: os.path.join(w, f)  # noqa: E731
    ns = TS.STOREYS[sset]; rec = dict(set=sset, plan=pid, src=src, runs=[]); t0 = time.time()
    base_in = TS._M["strip"](json.load(open(src)))
    base = W("m_+0.00.json")
    for e in (0.0,) + tuple(x for x in ERRS if x != 0.0):   # base first: the agreement needs it
        f = 1.0 + e; run = dict(arm="pipeline", err=e)
        try:
            E = copy.deepcopy(base_in)
            for wl in E["walls"]:
                for p in wl.get("points", []):
                    p["x"] = round(p["x"] * f, 4); p["y"] = round(p["y"] * f, 4)
                for r in wl.get("rects", []):
                    r["length_m"] = round(r["length_m"] * f, 4); r["thickness_m"] = round(r["thickness_m"] * f, 4)
            E["scale_m_per_px"] = float(E.get("scale_m_per_px") or 0.01) * f
            tm = t_med(E); k = 0.20 / tm
            run.update(t_med=tm, calib_k=k, calib_would_trigger=abs(k - 1) > 0.50)
            json.dump(E, open(W("in.json"), "w"))
            if TS._main(TS._M["S4"], ["-i", W("in.json"), "-o", W("fe.json"), "--sw-threshold", "0.10", "-v", os.devnull,
                                      "--pred-vis", os.devnull, "--graph-vis", os.devnull]) == 2:
                raise RuntimeError("Stage 4: empty graph")
            sel = json.load(open(W("fe.json"))).get("sw_selection") or {}
            run.update(n_partitions=sel.get("n_partitions"), n_balanced=sel.get("n_balanced"))
            m = W(f"m_{e:+.2f}.json")
            TS._main(TS._M["X"], ["-i", W("fe.json"), "-o", m, "--stories", str(ns), "--floor-height", "3.0"])
            run.update(TS.evaluate(m, W("s.json"), ns))
            run.update(agreement(m, base, f))
        except Exception as ex:  # noqa: BLE001
            run["error"] = repr(ex)[-400:]
        rec["runs"].append(run)
    for e in ERRS:                                           # model arm
        if e == 0.0:
            continue
        f = 1.0 + e; run = dict(arm="model", err=e)
        try:
            M = json.load(open(base))
            for n in M["nodes"]:
                n["x"] = n["x"] * f; n["y"] = n["y"] * f
            m = W(f"mm_{e:+.2f}.json"); json.dump(M, open(m, "w"))
            run.update(TS.evaluate(m, W("s.json"), ns))
        except Exception as ex:  # noqa: BLE001
            run["error"] = repr(ex)[-400:]
        rec["runs"].append(run)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(TS._M["W"]._jsonable(rec), open(rp + ".tmp", "w"), default=str); os.replace(rp + ".tmp", rp)
    return sset, pid, rec["seconds"], sum(1 for r in rec["runs"] if r.get("error"))


def main():
    sets = sys.argv[1].split(","); jobs = int(sys.argv[2]); n_msd = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    os.makedirs(os.path.join(OUT, "_w"), exist_ok=True)
    J = TS.jobs_for(sets, n_msd)
    print(f"{len(J)} plans, {jobs} workers, repo {TS.REPO}", flush=True)
    t0 = time.time()
    with Pool(jobs, initializer=TS._init, maxtasksperchild=10) as pool:
        for res in pool.imap_unordered(one, J):
            if res:
                print(f"{res[0]} {res[1]} {res[2]}s errors {res[3]}  elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
