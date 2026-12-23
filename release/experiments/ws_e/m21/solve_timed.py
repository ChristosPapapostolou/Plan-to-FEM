"""Time the OpenSees solve of an exported model with the settings of the evaluation runs (gross run as reported).

Usage: python solve_timed.py <model_fem.json> <times.json>
"""
import json, os, sys, time
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path.insert(0, os.path.join(REPO, "tools"))
t = time.perf_counter()
import opensees_check as oc  # noqa: E402
t_imp = time.perf_counter() - t
t = time.perf_counter()
r = oc.analyse(sys.argv[1], conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True)
json.dump(dict(import_s=t_imp, analyse_s=time.perf_counter() - t, ok=bool(r.get("ok")), T1=r.get("T1")),
          open(sys.argv[2], "w"))
