"""Models of the ten real drawings (eval10, true scale) for the FE-items study on the final code.

Re-exports the stored Stage-4 output of each plan (eval10/runs/true/<plan>/floor_enriched.json) with the eval10
export arguments (storeys per project, 3.0 m) and the current repository:
  eval10_models/aci/<plan>/model_fem.json : --concrete aci (base of the study, so that variant C isolates EC2)
  eval10_models/ec2/<plan>/model_fem.json : default EC2, compared with the stored eval10 model as a consistency check

Usage: python export_eval10_models.py
"""
import json, os, subprocess, sys

REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(os.path.dirname(HERE), "eval10", "runs", "true")
OUT = os.path.join(HERE, "eval10_models")
STOREYS = {"houseA": 2, "houseB": 2, "apartment": 3, "villa": 1}


def export(src, dst, extra):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    p = subprocess.run([sys.executable, "etabs/export.py", "-i", src, "-o", dst, "--stories", str(n_st),
                        "--floor-height", "3.0"] + extra, cwd=REPO, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])


def counts(path):
    M = json.load(open(path))
    fm = M.get("frame_members", [])
    return dict(nodes=len(M["nodes"]), walls=len(M.get("wall_panels", [])),
                cols=sum(f["type"] == "column" for f in fm), beams=sum(f["type"] == "beam" for f in fm),
                E=M["materials"][0]["E_mpa"])


for plan in sorted(os.listdir(EVAL)):
    n_st = STOREYS[plan.split("_")[2]]
    src = os.path.join(EVAL, plan, "floor_enriched.json")
    a = os.path.join(OUT, "aci", plan, "model_fem.json")
    e = os.path.join(OUT, "ec2", plan, "model_fem.json")
    export(src, a, ["--concrete", "aci"])
    export(src, e, [])
    ce, cs, ca = counts(e), counts(os.path.join(EVAL, plan, "model_fem.json")), counts(a)
    same = {k: ce[k] == cs[k] for k in ce}
    print(plan, n_st, "aci", ca, "| ec2 vs stored:", "identical" if all(same.values()) else (ce, cs))
