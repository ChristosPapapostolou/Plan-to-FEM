"""Per-stage wall-clock times of the full pipeline, joint-connectivity step included.

Sets
  P01-P10 : CubiCasa5K evaluation plans, F1_scaled.png, known scale, 3 storeys (p01_p10/selection.csv)
  real    : the ten real drawings (eval10/images), known scale 0.020 m/px, storeys per project
Each plan is run REPEATS times, one plan at a time, every stage as its own process (as a user runs it),
timed with perf_counter around the process (interpreter start and imports included).
Stage 1 runs on the CPU (plan2fem conda env, torch +cpu) and, as an extra row, on the GPU (plan2fem-gpu venv).
Export runs through export_timed.py so the connectivity step is also timed inside the process.

Output: times.csv (one row per plan, repeat and stage), summary.md
Usage:  python time_pipeline.py [repeats]
"""
import csv, json, os, shutil, statistics as st, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
PY_CPU = os.environ.get("PY_CPU", sys.executable)
PY_GPU = os.environ.get("PY_GPU", sys.executable)   # an environment with a CUDA build of torch
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
WORK = os.path.join(HERE, "work")
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PLAN2FEM_REPO=REPO,
           PLAN2FEM_S1_WEIGHTS=os.path.join(REPO, "stages", "stage_1", "stage1_cc5k_mitb4_mo_s0.pth"))
STOREYS_REAL = {"houseA": 2, "houseB": 2, "apartment": 3, "villa": 1}


def jobs():
    sys.path.insert(0, os.path.join(EXP, "p01_p10"))
    import build_package as bp
    out = []
    for r in csv.DictReader(open(os.path.join(EXP, "p01_p10", "selection.csv"), encoding="utf-8")):
        img = os.path.join(bp.ROOT, r["folder"].strip("/").replace("/", os.sep), "F1_scaled.png")
        out.append(("P01-P10", r["code"], img, float(r["scale_m_per_px"]), 3))
    imgs = os.path.join(EXP, "eval10", "images")
    for f in sorted(os.listdir(imgs)):
        if f.endswith(".png"):
            out.append(("real", f[:7], os.path.join(imgs, f), 0.020, STOREYS_REAL[f[:-4].split("_")[2]]))
    return out


def run(py, args):
    t = time.perf_counter()
    p = subprocess.run([py] + args, cwd=REPO, capture_output=True, text=True, env=ENV, timeout=1800)
    dt = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(" ".join(args[:1]) + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return dt


def one(job, rep):
    group, code, img, scale, n_st = job
    d = os.path.join(WORK, group, code); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    w = lambda f: os.path.join(d, f)  # noqa: E731
    T = {}
    s1 = os.path.join(HERE, "stage1_timed.py")
    T["stage1_gpu"] = run(PY_GPU, [s1, w("s1_gpu.json"), "-i", img, "--out-dir", w("gpu")])
    G = json.load(open(w("s1_gpu.json"))); assert G["device"] == "cuda", G
    T["stage1"] = run(PY_CPU, [s1, w("s1_cpu.json"), "-i", img, "--out-dir", d])
    C = json.load(open(w("s1_cpu.json")))
    T["stage1_run_inproc"], T["stage1_startup_inproc"] = C["run_s"], C["startup_s"]
    T["stage1_gpu_run_inproc"], T["stage1_gpu_startup_inproc"] = G["run_s"], G["startup_s"]
    T["python_start"] = run(PY_CPU, ["-c", "pass"])
    T["stage2"] = run(PY_CPU, ["stages/stage_2/stage_2.py", "-i", w("output_mask.png"), "-o", w("floor_output.json"),
                               "-v", w("floor_vis.png"), "--scale", str(scale)])
    T["consolidate"] = run(PY_CPU, ["stages/stage_2/consolidate.py", "-i", w("floor_output.json"),
                                    "-o", w("floor_consolidated.json")])
    T["stage3_4"] = run(PY_CPU, ["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"),
                                 "-o", w("floor_enriched.json"), "-v", w("enrich_vis.png"),
                                 "--pred-vis", w("floor_predictions_vis.png"), "--graph-vis", w("gnn_graph_vis.png"),
                                 "--sw-threshold", "0.10"])
    T["stage5_export"] = run(PY_CPU, [os.path.join(HERE, "export_timed.py"), w("export_times.json"),
                                      "-i", w("floor_enriched.json"), "-o", w("model_fem.json"),
                                      "--stories", str(n_st), "--floor-height", "3.0"])
    X = json.load(open(w("export_times.json")))
    T["connect_inproc"], T["build_inproc"] = X["connect_s"], X.get("build_s")
    T["render"] = run(PY_CPU, ["etabs/fem_viz.py", "-i", w("model_fem.json"), "-o", w("model_fem_vis.png")])
    T["checks"] = run(PY_CPU, ["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
    T["opensees"] = run(PY_CPU, [os.path.join(HERE, "solve_timed.py"), w("model_fem.json"), w("solve_times.json")])
    S = json.load(open(w("solve_times.json")))
    T["opensees_analyse_inproc"] = S["analyse_s"]
    M = json.load(open(w("model_fem.json")))
    rec = dict(group=group, code=code, rep=rep, storeys=n_st, nodes=len(M["nodes"]),
               members=len(M.get("frame_members", [])), shells=len(M.get("wall_panels", [])), solve_ok=S["ok"])
    rec.update({k: round(v, 3) if v is not None else None for k, v in T.items()})
    rec["total"] = round(sum(T[k] for k in ("stage1", "stage2", "consolidate", "stage3_4", "stage5_export",
                                            "render", "checks")), 3)
    rec["total_with_solve"] = round(rec["total"] + T["opensees"], 3)
    return rec


def main():
    J = jobs()
    recs = []
    out = os.path.join(HERE, "times.csv")
    for rep in range(1, REPEATS + 1):
        for job in J:
            try:
                r = one(job, rep)
            except Exception as e:  # noqa: BLE001
                r = dict(group=job[0], code=job[1], rep=rep, error=repr(e)[-400:])
            recs.append(r)
            print(rep, job[0], job[1], r.get("error", "")[:200] or
                  f"total {r['total']:.1f}s s1 {r['stage1']:.1f} gpu {r['stage1_gpu']:.1f} conn {r['connect_inproc']:.2f} "
                  f"solve {r['opensees']:.1f}", flush=True)
            keys = sorted({k for x in recs for k in x}, key=lambda k: (k not in ("group", "code", "rep"), k))
            with open(out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(recs)


if __name__ == "__main__":
    main()
