"""Stage-1 masks (deployed checkpoint) of the 387 test plans at the drawing resolution, one GPU process.
Same file names as ws_e/cc5k_s1masks_gpu.py (<key>_s1.png, raw output_mask.png), so the 306 already in masks_mo are reused.
  python masks_gpu.py            (GPU environment; PLAN2FEM_REPO = repository root)
"""
import contextlib, importlib.util, io, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C  # noqa: E402
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
os.makedirs(C.MASKS, exist_ok=True); os.chdir(REPO)
spec = importlib.util.spec_from_file_location("stage_1_inproc", os.path.join(REPO, "stages", "stage_1", "stage_1.py"))
S1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S1)
print("device", S1.DEVICE, "weights", S1.WEIGHTS_PATH, flush=True)
t0 = time.time(); n = 0
for folder in C.plans():
    p = C.mask_path(folder)
    if os.path.exists(p):
        continue
    tmp = os.path.join(C.MASKS, "_s1_" + C.key(folder)); os.makedirs(tmp, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        S1.run(C.image_path(folder), tmp)
    os.replace(os.path.join(tmp, "output_mask.png"), p); shutil.rmtree(tmp, ignore_errors=True); n += 1
print("DONE", n, "new masks", round(time.time() - t0), "s", flush=True)
