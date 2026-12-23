"""Stage-1 masks of the 306 CubiCasa5K scale-test plans with the deployed (retrained) checkpoint, in one GPU process.
Same inputs and file names as cc5k_scale.s1_mask (resize by r with INTER_AREA / INTER_CUBIC, then stage_1.run; the raw
output_mask.png is kept), so cc5k_scale.py with CC5K_MASKS=<out> finds them cached.
  python cc5k_s1masks_gpu.py <out_dir> [ratios, default 1.0,0.5,2.0]     (run with the GPU environment)
"""
import importlib.util, os, shutil, sys, time
import cv2
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, HERE)
os.environ.setdefault("PLAN2FEM_REPO", REPO)
import cc5k_scale as C  # noqa: E402  (test_plans, ROOT)
OUT = sys.argv[1]; RATIOS = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1.0, 0.5, 2.0]
os.makedirs(OUT, exist_ok=True)
os.chdir(REPO)
spec = importlib.util.spec_from_file_location("stage_1_inproc", os.path.join(REPO, "stages", "stage_1", "stage_1.py"))
S1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S1)
print("device", S1.DEVICE, "weights", S1.WEIGHTS_PATH, flush=True)
plans = C.test_plans(); t0 = time.time(); n = 0
for ratio in RATIOS:
    for folder in plans:
        key = folder.strip("/").replace("/", "_") + ("" if ratio == 1.0 else f"_r{ratio:g}")
        p = os.path.join(OUT, key + "_s1.png")
        if os.path.exists(p):
            continue
        tmp = os.path.join(OUT, "_s1_" + key); os.makedirs(tmp, exist_ok=True)
        src = os.path.join(C.ROOT, folder.strip("/").replace("/", os.sep), "F1_scaled.png")
        if ratio != 1.0:
            im = cv2.imread(src); src = os.path.join(tmp, "input.png")
            cv2.imwrite(src, cv2.resize(im, (round(im.shape[1] * ratio), round(im.shape[0] * ratio)),
                                        interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC))
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            S1.run(src, tmp)
        os.replace(os.path.join(tmp, "output_mask.png"), p); shutil.rmtree(tmp, ignore_errors=True); n += 1
        if n % 50 == 0:
            print(f"{n} masks  r {ratio}  {time.time() - t0:.0f}s", flush=True)
print("DONE", n, round(time.time() - t0), flush=True)
