"""Rerun cc5k_scale.py's annotated-mask jobs (test / gt / r) only for the plan-resolution pairs where two earlier
outputs differ (scale estimate or traced thickness), with the Stage 2 given by PLAN2FEM_REPO, into CC5K_OUT.

Used for the Stage-2 pre-check window: cc5k (no pre-check) vs cc5k_fix (pre-check window 2.5 m) -> rerun the
changed pairs with the 1.0 m window into cc5k_fix2. A narrower window can only lower the pre-check median, so the
plans it triggers on are a subset of those the 2.5 m window triggered on; unchanged pairs stay unchanged.

  CC5K_OUT=... PLAN2FEM_REPO=... python cc5k_subset.py <dir A> <dir B> <jobs>
"""
import glob, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cc5k_scale as C  # noqa: E402

RATIOS = ("0.5", "0.67", "0.8", "1", "1.25", "1.5", "2")


def changed(a, b):
    J = []
    for r in RATIOS:
        A = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(HERE, a, f"test_gt_{r}", "*.json"))}
        for f in glob.glob(os.path.join(HERE, b, f"test_gt_{r}", "*.json")):
            x, y = json.load(open(f)), A.get(os.path.basename(f))
            if y is None:
                continue
            d = lambda k: abs((x.get(k) or 0) - (y.get(k) or 0)) > 1e-6  # noqa: E731
            if d("ratio_est_true") or d("t_med_at_prior"):
                J.append(("test", x["folder"], "gt", float(r)))
    return J


def main():
    J = changed(sys.argv[1], sys.argv[2]); jobs = int(sys.argv[3])
    print(f"{len(J)} changed pairs; {jobs} workers; repo {C.REPO}; out {C.OUT}", flush=True)
    t0 = time.time(); n = 0
    with Pool(jobs, initializer=C._init, maxtasksperchild=100) as pool:
        for res in pool.imap_unordered(C.one, J):
            n += 1
            if res and (res[3] or n % 25 == 0):
                print(f"{n}/{len(J)} {res[0]} {res[2]} {res[3] or ''} {time.time() - t0:.0f}s", flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
