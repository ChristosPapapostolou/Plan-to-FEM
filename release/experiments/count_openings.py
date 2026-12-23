"""Openings detected by Stage 3 (non-PSW edges in floor_enriched.json) per plan, across Stage-1 checkpoints.
  python count_openings.py  ->  openings_by_checkpoint.md"""
import json, os
X = os.path.dirname(os.path.abspath(__file__))
SETS = [("real drawings, true scale", [(t, os.path.join(X, "eval10", d, "true")) for t, d in
         (("published", "runs_s1published"), ("retrain wall", "runs_s0wall"), ("retrain wall − openings", "runs"))]),
        ("P01–P10 from the image", [(t, os.path.join(X, "p01_p10", d)) for t, d in
         (("published", "runs_scaled_s1published"), ("retrain wall", "runs_scaled_s0wall"), ("retrain wall − openings", "runs_scaled"))])]
def n_open(f):
    if not os.path.exists(f): return None
    E = json.load(open(f)).get("edge_predictions") or {}
    return sum(1 for v in E.values() if not v.get("is_psw"))
L = ["# Openings detected by Stage 3, by Stage-1 checkpoint", ""]
for name, cols in SETS:
    L += [f"## {name}", "", "| plan | " + " | ".join(t for t, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    if name.startswith("real"):
        plans = sorted(os.listdir(cols[-1][1])); paths = lambda d, p: os.path.join(d, p, "floor_enriched.json")
    else:
        plans = [f"P{k:02d}" for k in range(1, 11)]; paths = lambda d, p: os.path.join(d, f"{p}_image", "floor_enriched.json")
    tot = [[] for _ in cols]
    for p in plans:
        v = [n_open(paths(d, p)) for _, d in cols]
        for i, x in enumerate(v):
            if x is not None: tot[i].append(x)
        L.append(f"| {p} | " + " | ".join("–" if x is None else str(x) for x in v) + " |")
    L.append("| range | " + " | ".join(f"{min(t)}–{max(t)}" if t else "–" for t in tot) + " |"); L.append("")
if os.path.isdir(os.path.join(X, "p01_p10", "runs_scaled")):
    g = [n_open(os.path.join(X, "p01_p10", "runs_scaled", f"P{k:02d}_gt", "floor_enriched.json")) for k in range(1, 11)]
    L.append(f"Annotated walls (P01–P10 gt arm, CubiCasa5K wall polygons): {min(g)}–{max(g)} openings per plan.")
open(os.path.join(X, "openings_by_checkpoint.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
