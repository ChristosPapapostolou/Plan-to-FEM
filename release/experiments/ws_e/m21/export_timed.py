"""Run etabs/export.py in-process and time build_model and its joint-connectivity step (_connect_joints).

Usage: python export_timed.py <times.json> <export.py arguments...>   (PLAN2FEM_REPO = repository root)
"""
import json, os, sys, time
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path[:0] = [os.path.join(REPO, "etabs"), REPO]
os.chdir(REPO)
import export  # noqa: E402

T = {"connect_s": 0.0}
_conn, _build = export.ETABSExporter._connect_joints, export.ETABSExporter.build_model


def conn(self, *a, **k):
    t = time.perf_counter(); r = _conn(self, *a, **k); T["connect_s"] += time.perf_counter() - t; return r


def build(self, *a, **k):
    t = time.perf_counter(); r = _build(self, *a, **k); T["build_s"] = time.perf_counter() - t; return r


export.ETABSExporter._connect_joints, export.ETABSExporter.build_model = conn, build
out = sys.argv[1]
sys.argv = ["etabs/export.py"] + sys.argv[2:]
export.main()
json.dump(T, open(out, "w"))
