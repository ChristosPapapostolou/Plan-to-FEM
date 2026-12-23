"""Run Stage 1 in-process and split its time into start-up (imports, model build, weight load) and run()
(two forward passes, post-processing, mask writes).

Usage: python stage1_timed.py <times.json> -i <image> --out-dir <dir>   (PLAN2FEM_REPO = repository root)
"""
import json, os, sys, time
t0 = time.perf_counter()
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path.insert(0, os.path.join(REPO, "stages", "stage_1"))
os.chdir(REPO)
out, img, odir = sys.argv[1], sys.argv[sys.argv.index("-i") + 1], sys.argv[sys.argv.index("--out-dir") + 1]
import stage_1  # noqa: E402
t1 = time.perf_counter()
stage_1.run(img, odir)
t2 = time.perf_counter()
json.dump(dict(startup_s=t1 - t0, run_s=t2 - t1, device=stage_1.DEVICE), open(out, "w"))
