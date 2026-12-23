"""Torsional classification over the true-scale MSD corpus: re-export the stored Stage-4 outputs
(no solve) for the new system (msd_full/enriched_true_new, revision defaults) and the published system
(msd_full/enriched_true_pub, published recipe), then etabs/sanity.torsion_classification (r / l_s, EN 1998-1
4.2.3.2(6)). Joined later with the solved torsion ratios in ws_b/msd_full_true_new and msd_full_true_published.
The slab-coverage rule only adds columns, so it is switched off here (walls and slab are unchanged).

  PLAN2FEM_REPO=<live repo> [TORS_OUT=corpus] python tors_corpus.py <jobs> [n: random sample]
Output: torsion/<TORS_OUT>/<arm>_<id>.json (shear-flexible pier stiffness; *_flex: flexural t L^3)
"""
import contextlib, importlib.util, io, json, logging, os, sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
OUT = os.path.join(HERE, os.environ.get("TORS_OUT", "corpus"))
PUB = ["--published-columns", "--slab-outline", "hull", "--facade-walls", "drop", "--keep-overlapping-beams",
       "--keep-overlapping-walls", "--concrete", "aci", "--sw-max-thickness", "0"]
ARMS = {"new": (os.path.join(EXP, "msd_full", "enriched_true_new"), ["--slab-cover", "0"]),
        "pub": (os.path.join(EXP, "msd_full", "enriched_true_pub"), PUB)}
_M = {}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def _init():
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, os.path.join(REPO, "etabs")); sys.path.insert(0, os.path.join(REPO, "tools"))
    _M["X"] = _load("export", os.path.join(REPO, "etabs", "export.py"))
    _M["SN"] = _load("sanity", os.path.join(REPO, "etabs", "sanity.py"))


def one(job):
    arm, i = job
    rp = os.path.join(OUT, f"{arm}_{i}.json")
    if os.path.exists(rp):
        return None
    src, extra = ARMS[arm]
    w = os.path.join(OUT, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    m = os.path.join(w, "m.json")
    rec = dict(id=i, arm=arm)
    old = sys.argv
    try:
        sys.argv = ["x", "-i", os.path.join(src, f"{i}.json"), "-o", m, "--stories", "4", "--floor-height", "3.0"] + extra
        with contextlib.redirect_stdout(io.StringIO()):
            _M["X"].main()
        model = json.load(open(m))
        SN = _M["SN"]
        nodes, _deg = SN._principal_frame(model, SN._nodes_xyz(model))
        rec.update(SN.torsion_classification(model, nodes))
        fx = SN.torsion_classification(model, nodes, stiffness="flexural")     # the flexural variant, for comparison
        rec.update(r_over_ls_flex=fx.get("r_over_ls"), flexible_flex=fx.get("flexible"), regular_flex=fx.get("regular"))
        rec["footprint"] = model.get("metadata", {}).get("footprint")
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-300:]
    finally:
        sys.argv = old
    json.dump(rec, open(rp, "w"), default=float)
    return arm, i


def main():
    jobs = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ids = sorted(int(f[:-5]) for f in os.listdir(ARMS["new"][0]) if f.endswith(".json"))
    if n:                                   # random sample (seed 2026)
        import random; random.Random(2026).shuffle(ids); ids = sorted(ids[:n])
    todo = [(a, i) for i in ids for a in ARMS]
    os.makedirs(os.path.join(OUT, "_w"), exist_ok=True)
    print(f"{len(todo)} exports, {jobs} workers, repo {REPO}", flush=True)
    with Pool(jobs, initializer=_init, maxtasksperchild=50) as pool:
        for k, _r in enumerate(pool.imap_unordered(one, todo, chunksize=4), 1):
            if k % 200 == 0:
                print(k, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
