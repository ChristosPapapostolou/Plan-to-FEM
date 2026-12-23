"""Run Stage 4 with another PSW thickness threshold (fixed at 0.06 m in stage_4.py) and record the graph's edge counts.
Usage: python stage4_psw.py <threshold_m> <graph_stats.json> <stage_4.py arguments...>   (PLAN2FEM_REPO = repo root)
"""
import collections, json, os, runpy, sys
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
T, OUT = float(sys.argv[1]), sys.argv[2]
sys.path[:0] = [os.path.join(REPO, "stages", "stage_3"), os.path.join(REPO, "stages", "stage_4"), REPO]
os.chdir(REPO)
import stage_3  # noqa: E402
_b = stage_3.build_graph
STATS = {}


def build(*a, **k):
    k["psw_min_thickness"] = T
    g = _b(*a, **k)
    c = collections.Counter(d.get("edge_type_name", "unknown") for _, _, d in g.edges(data=True))
    STATS.update(n_edges=sum(c.values()), by_type=dict(c))
    return g


stage_3.build_graph = build
sys.argv = ["stages/stage_4/stage_4.py"] + sys.argv[3:]
try:
    runpy.run_path(os.path.join(REPO, "stages", "stage_4", "stage_4.py"), run_name="__main__")
finally:
    json.dump(STATS, open(OUT, "w"))
