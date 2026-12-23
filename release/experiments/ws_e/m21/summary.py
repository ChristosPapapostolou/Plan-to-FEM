"""Per-stage timing table from times.csv.  python summary.py -> summary.md"""
import csv, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = [r for r in csv.DictReader(open(os.path.join(HERE, "times.csv"), encoding="utf-8")) if not r.get("error")]
ROWS = [("Stage 1, wall segmentation (CPU)", "stage1"), ("  of which start-up: imports, model, weights", "stage1_startup_inproc"),
        ("  of which segmentation (two forward passes, post-processing)", "stage1_run_inproc"),
        ("Stage 1 on the GPU (RTX 4050 Laptop), whole process", "stage1_gpu"),
        ("  of which segmentation", "stage1_gpu_run_inproc"),
        ("Stage 2, vectorization", "stage2"), ("Stage 2, consolidation", "consolidate"),
        ("Stages 3–4, graph, grid, GNN, shear-wall selection", "stage3_4"),
        ("Stage 5, model assembly and export", "stage5_export"), ("  of which joint connectivity", "connect_inproc"),
        ("Model rendering", "render"), ("Coherence checks and torsional classification", "checks"),
        ("Complete pipeline (CPU)", "total"), ("Complete pipeline without rendering", "_norender"),
        ("OpenSees solve (modal and static), whole process", "opensees"), ("  of which analysis", "opensees_analyse_inproc"),
        ("Complete pipeline with the OpenSees solve", "total_with_solve"),
        ("Python interpreter start (empty process)", "python_start")]


def val(r, k):
    if k == "_norender":
        return float(r["total"]) - float(r["render"])
    return float(r[k])


L = ["# Pipeline timing", "",
     f"`time_pipeline.py`: {len({(r['group'], r['code']) for r in R})} plans × {len({r['rep'] for r in R})} repeats, one plan at a "
     "time, each stage its own process (interpreter start and imports included). Seconds.", ""]
for grp in ("all", "P01-P10", "real"):
    S = [r for r in R if grp == "all" or r["group"] == grp]
    L += [f"## {grp} ({len(S)} runs)", "", "| Stage | median | p25 | p75 | max |", "|---|---|---|---|---|"]
    for lab, k in ROWS:
        x = np.array([val(r, k) for r in S])
        L.append(f"| {lab} | {np.median(x):.2f} | {np.percentile(x, 25):.2f} | {np.percentile(x, 75):.2f} | {x.max():.2f} |")
    L.append("")
x = np.array([float(r["connect_inproc"]) / float(r["total"]) for r in R])
L.append(f"Connectivity step as a share of the pipeline: median {100 * np.median(x):.2f}%, max {100 * x.max():.2f}%.")
m = [(int(r["nodes"]), int(r["members"]), int(r["shells"])) for r in R if r["rep"] == "1"]
L.append(f"Model size (rep 1): nodes {min(a for a, _, _ in m)}–{max(a for a, _, _ in m)}, frame members "
         f"{min(b for _, b, _ in m)}–{max(b for _, b, _ in m)}, wall panels {min(c for _, _, c in m)}–{max(c for _, _, c in m)}.")
open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
