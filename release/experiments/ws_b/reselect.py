"""Re-run Stage 4 on a stored enriched layout (Stage-4 output) after stripping the previous enrichment.

The MSD sweep stored only the Stage-4 output (msd_full/enriched_v5). Its walls, points and rects are the Stage-2
consolidated layout in the drawing frame; Stage 4 adds per-rect selection fields, edge_predictions, columns and the
principal frame. Stripping those gives back the Stage-4 input, so a changed shear-wall selector can be applied to the
whole corpus without re-running Stages 1-2.

  python reselect.py <repo> <in_dir> <out_dir> <ids.txt|all> <jobs> [stage-4 args ...]
"""
import contextlib, importlib.util, io, json, logging, os, sys, time
from multiprocessing import Pool

RECT_KEYS = ("is_shear_wall", "pier_id", "pier_len_m", "sw_extent", "sw_ratio", "eng_thickness_m", "eng_length_m", "rene_features")
TOP_KEYS = ("edge_predictions", "columns", "principal_frame")
_S4 = {}


def strip(e):
    e = {k: v for k, v in e.items() if k not in TOP_KEYS}
    for w in e.get("walls", []):
        for r in w.get("rects", []):
            for k in RECT_KEYS:
                r.pop(k, None)
    return e


def _init(repo):
    logging.disable(logging.CRITICAL)
    spec = importlib.util.spec_from_file_location("stage_4_inproc", os.path.join(repo, "stages", "stage_4", "stage_4.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["stage_4_inproc"] = m; spec.loader.exec_module(m)
    for f in ("visualize", "visualize_predictions", "visualize_gnn_graph"):
        if hasattr(m, f):
            setattr(m, f, lambda *a, **k: None)
    _S4["m"] = m


def one(job):
    src, dst, extra = job
    if os.path.exists(dst):
        return None
    tmp = dst + f".in{os.getpid()}.json"
    json.dump(strip(json.load(open(src))), open(tmp, "w"))
    old = sys.argv
    sys.argv = ["stage_4", "-i", tmp, "-o", dst + ".tmp", "--sw-threshold", "0.10", "-v", os.devnull,
                "--pred-vis", os.devnull, "--graph-vis", os.devnull] + list(extra)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _S4["m"].main()
        if rc == 2 or not os.path.exists(dst + ".tmp"):
            return f"{os.path.basename(src)}: no output"
        os.replace(dst + ".tmp", dst)
    except Exception as ex:  # noqa: BLE001
        return f"{os.path.basename(src)}: {ex!r}"[-300:]
    finally:
        sys.argv = old
        if os.path.exists(tmp):
            os.remove(tmp)
    return None


if __name__ == "__main__":
    repo, src_dir, out_dir, ids_arg, jobs = sys.argv[1:6]
    extra = sys.argv[6:]
    os.makedirs(out_dir, exist_ok=True)
    ids = sorted(f[:-5] for f in os.listdir(src_dir) if f.endswith(".json")) if ids_arg == "all" \
        else open(ids_arg).read().split()
    work = [(os.path.join(src_dir, f"{i}.json"), os.path.join(out_dir, f"{i}.json"), extra) for i in ids]
    t0 = time.time(); errs = []
    with Pool(int(jobs), initializer=_init, initargs=(repo,)) as pool:
        for k, e in enumerate(pool.imap_unordered(one, work, chunksize=4), 1):
            if e:
                errs.append(e)
            if k % 500 == 0:
                print(k, round(time.time() - t0), flush=True)
    print("done", len(work), "in", round(time.time() - t0), "s; errors", len(errs), flush=True)
    for e in errs[:20]:
        print("  ", e)
