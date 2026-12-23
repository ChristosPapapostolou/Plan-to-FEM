"""Supplement table: sensitivity to the PSW thickness threshold (replaces the submitted Table S2, which used the old
evaluation drawings). P01-P10 from the image (p01_p10/runs_scaled_gtmo, Stage-2 output reused) and the ten real
drawings (eval10/runs/true), Stage 4 rerun at each threshold, then export and checks.
  python psw_sweep.py [workers]  ->  runs/<set>/<plan>/<thr>/, psw_sweep.csv, PSW_SWEEP.md
"""
import csv, json, math, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(os.path.dirname(HERE))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))); PY = sys.executable
THR = [0.06, 0.08, 0.10, 0.12, 0.15]
STOREYS = {"houseA": 2, "houseB": 2, "apartment": 3, "villa": 1}


def jobs():
    J = []
    for c in [f"P{i:02d}" for i in range(1, 11)]:
        J.append(("P01-P10", c, os.path.join(EXP, "p01_p10", "runs_scaled_gtmo", f"{c}_image", "floor_consolidated.json"), 3))
    R = os.path.join(EXP, "eval10", "runs", "true")
    for p in sorted(os.listdir(R)):
        J.append(("real", p[:7], os.path.join(R, p, "floor_consolidated.json"), STOREYS[p.split("_")[2]]))
    return [(g, c, src, n, t) for g, c, src, n in J for t in THR]


def sh(args):
    p = subprocess.run([PY] + args, cwd=REPO, capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-800:])


def one(job):
    g, c, src, n, t = job
    d = os.path.join(HERE, "runs", g, c, f"{t:.2f}"); os.makedirs(d, exist_ok=True); w = lambda f: os.path.join(d, f)  # noqa
    rec = dict(set=g, plan=c, thr=t)
    try:
        sh([os.path.join(HERE, "stage4_psw.py"), str(t), w("graph.json"), "-i", src, "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--pred-vis", w("pred_vis.png"), "--graph-vis", w("graph_vis.png"), "--sw-threshold", "0.10"])
        sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(n), "--floor-height", "3.0"])
        sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity.json")])
        G = json.load(open(w("graph.json"))); bt = G.get("by_type", {})
        M = json.load(open(w("model_fem.json"))); N = {x["id"]: x for x in M["nodes"]}; L = 0.0; k = 0
        for p in M["wall_panels"]:
            if p.get("story", 0) != 0 or p.get("role") != "shear":
                continue
            q = [N[i] for i in p["nodes"]]; zs = min(v["z"] for v in q); b = [v for v in q if abs(v["z"] - zs) < 1e-6][:2]
            L += math.hypot(b[1]["x"] - b[0]["x"], b[1]["y"] - b[0]["y"]); k += 1
        S = json.load(open(w("sanity.json")))
        cols = sum(1 for f in M["frame_members"] if f["type"] == "column" and f.get("story") == 0)
        rec.update(n_edges=G.get("n_edges"), psw=bt.get("PSW", 0), openings=bt.get("INDOOR_DW", 0) + bt.get("OUTDOOR_D", 0),
                   sw_panels=k, sw_len_m=round(L, 2), cols=cols, score=S.get("score"))
        for f in ("enrich_vis.png", "pred_vis.png", "graph_vis.png"):
            if os.path.exists(w(f)): os.remove(w(f))
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-300:]
    return rec


if __name__ == "__main__":
    recs = list(ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3).map(one, jobs()))
    keys = ["set", "plan", "thr", "error", "n_edges", "psw", "openings", "sw_panels", "sw_len_m", "cols", "score"]
    with open(os.path.join(HERE, "psw_sweep.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(recs)
    L = ["# PSW thickness threshold (Supplement)", "", "Mean per plan. Change against 0.06 m in brackets for PSW edges and selected length.", ""]
    for g in ("P01-P10", "real"):
        L += [f"## {g}", "", "| PSW threshold (m) | graph edges | PSW edges | opening edges | storey-1 shear-wall panels | selected length (m) | storey-1 columns | score |", "|---|---|---|---|---|---|---|---|"]
        base = {r["plan"]: r for r in recs if r["set"] == g and r["thr"] == 0.06 and not r.get("error")}
        for t in THR:
            R = [r for r in recs if r["set"] == g and r["thr"] == t and not r.get("error")]
            m = lambda k: np.mean([r[k] for r in R])  # noqa
            dp = 100 * (m("psw") / np.mean([base[r["plan"]]["psw"] for r in R]) - 1)
            dl = 100 * (m("sw_len_m") / np.mean([base[r["plan"]]["sw_len_m"] for r in R]) - 1)
            L.append(f"| {t:.2f}{' (deployed)' if t == 0.06 else ''} | {m('n_edges'):.1f} | {m('psw'):.1f} ({dp:+.0f}%) | {m('openings'):.1f} | "
                     f"{m('sw_panels'):.1f} | {m('sw_len_m'):.1f} ({dl:+.1f}%) | {m('cols'):.1f} | {m('score'):.3f} |")
        L.append("")
    L.append("Errors: " + str(sum(1 for r in recs if r.get("error"))))
    open(os.path.join(HERE, "PSW_SWEEP.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
