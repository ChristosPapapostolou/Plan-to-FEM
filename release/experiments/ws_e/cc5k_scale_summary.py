"""Summary of cc5k_scale.py: the Stage-2 scale estimator on CubiCasa5K, prior from train/val, test on test.

The estimator: k = target / t_med, applied if |k - 1| > deadband (deployed: target 0.20 m, deadband 0.50), where
t_med is the length-weighted median traced wall thickness at the assumed 10 mm/px. Each run stores t_med, so a prior
can be re-evaluated offline: estimated / true scale = r * k_applied (r = resolution ratio, true m/px = 0.01 / r).

Priors evaluated on test:
  deployed  : target 0.20 m, deadband 0.50
  trainval  : target = median t_med of the train/val sample; deadband = max |target / t - 1| over its 5-95% range
  no band   : the train/val target, always applied
Writes cc5k_scale_summary.md.
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, os.environ.get("CC5K_OUT", "cc5k"))
RATIOS = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0)


# CC5K_EXCLUDE=1: drop the 13 test plans excluded from every evaluation (walls outside the image; listed in
# stage1_retrain/mo_s0/eval_test.json, key "excluded"). 11 of them are among the 306 scale-confirmed plans.
EXCL = set()
if os.environ.get("CC5K_EXCLUDE"):
    _e = json.load(open(os.path.join(os.path.dirname(HERE), "stage1_retrain", "mo_s0", "eval_test.json")))["excluded"]
    EXCL = {"/" + x["id"].strip("/") + "/" for x in _e}


def load(name):
    X = [json.load(open(f)) for f in glob.glob(os.path.join(D, name, "*.json"))]
    return [x for x in X if x.get("folder") not in EXCL]


def est_ratio(t, r, target, band, clamp=(0.2, 6.0)):
    k = min(max(target / t, clamp[0]), clamp[1])
    return r * (k if abs(k - 1) > band else 1.0)


def stats(v):
    v = np.asarray(v, float)
    return dict(med=np.median(v), p10=np.percentile(v, 10), p90=np.percentile(v, 90),
                w10=np.mean(np.abs(v - 1) <= 0.10), w20=np.mean(np.abs(v - 1) <= 0.20))


def main():
    L = ["# CubiCasa5K scale test\n"]
    tv = load("trainval_gt_1"); t_tv = np.array([x["t_med_at_prior"] for x in tv])
    target = float(np.median(t_tv)); lo, hi = np.percentile(t_tv, [5, 95])
    band = float(max(abs(target / lo - 1), abs(target / hi - 1)))
    L.append(f"**Prior from train/val** ({len(tv)} random plans, annotated walls, true scale): traced median wall "
             f"thickness median {target:.3f} m, 5–95% {lo:.3f}–{hi:.3f} m, IQR {np.percentile(t_tv, 25):.3f}–"
             f"{np.percentile(t_tv, 75):.3f} m. Derived prior: target {target:.2f} m, deadband ±{band:.2f} "
             f"(the deployed prior is 0.20 m, ±0.50).\n")
    priors = [("deployed (0.20 m, ±0.50)", 0.20, 0.50), (f"train/val ({target:.2f} m, ±{band:.2f})", target, band),
              (f"train/val target, no deadband", target, 0.0)]
    L.append("## Annotated walls, test plans, drawing resolution r × the true 1 cm/px\n")
    L.append("Estimated / true scale: median (10–90%), and share of plans within ±10% / ±20%. "
             "r < 1: coarser drawing (true m/px > 0.01); r > 1: finer.\n")
    L.append("| r | true m/px | traced t_med at 10 mm/px, median | " + " | ".join(p[0] for p in priors) + " |")
    L.append("|---|---|---|" + "---|" * len(priors))
    for r in RATIOS:
        X = load(f"test_gt_{r:g}")
        t = np.array([x["t_med_at_prior"] for x in X])
        cells = []
        for _, tg, b in priors:
            s = stats([est_ratio(ti, r, tg, b) for ti in t])
            cells.append(f"{s['med']:.2f} ({s['p10']:.2f}–{s['p90']:.2f}); {s['w10']:.0%} / {s['w20']:.0%}")
        # consistency: the deployed prior offline vs what Stage 2 actually did
        act = np.array([x["ratio_est_true"] for x in X]); off = np.array([est_ratio(ti, r, 0.20, 0.50) for ti in t])
        assert np.allclose(act, off, rtol=0.02), f"offline estimator differs from Stage 2 at r={r}"
        L.append(f"| {r:g} | {0.01 / r:.4f} | {np.median(t):.3f} | " + " | ".join(cells) + " |")
    X1 = load("test_gt_1"); X2 = load("test_gt_2")
    t1 = {x["folder"]: x["t_med_at_prior"] for x in X1}; t2 = {x["folder"]: x["t_med_at_prior"] for x in X2}
    q = np.array([t2[f] / (2 * t1[f]) for f in t1 if f in t2])
    L.append(f"\nAt r = 2 the traced thickness is {np.median(q):.2f} × the expected 2 × t (median)" +
             (": Stage 2 drops traced segments thicker than 0.50 m at the assumed scale, so thick walls vanish from "
              "the estimate." if np.median(q) < 0.9 else
              ": the thickness filter no longer removes the thick walls before calibration."))
    for r in (1.0, 0.5, 2.0):
        img = [x for x in load(f"test_img_{r:g}") if x.get("t_med_at_prior")]
        if not img:
            continue
        tgr = {x["folder"]: x["t_med_at_prior"] for x in load(f"test_gt_{r:g}")}
        ti = np.array([x["t_med_at_prior"] for x in img]); iou = np.array([x.get("stage1_wall_iou", np.nan) for x in img])
        tg = np.array([tgr.get(x["folder"], np.nan) for x in img])
        L.append(f"\n## Stage-1 masks (image arm: the drawing resized by r = {r:g}, then Stage 1 and Stage 2; "
                 f"{len(img)} plans)\n")
        L.append(f"Wall IoU against the annotation median {np.nanmedian(iou):.2f}. Traced thickness on the predicted "
                 f"mask / on the annotated mask at the same r: median {np.nanmedian(ti / tg):.2f} (10–90% "
                 f"{np.nanpercentile(ti / tg, 10):.2f}–{np.nanpercentile(ti / tg, 90):.2f}).\n")
        L.append("| prior | estimated / true: median (10–90%) | within ±10% / ±20% | rescaled |")
        L.append("|---|---|---|---|")
        act = np.array([x["ratio_est_true"] for x in img]); off = np.array([est_ratio(t_, r, 0.20, 0.50) for t_ in ti])
        assert np.allclose(act, off, rtol=0.02), f"offline estimator differs from Stage 2 (image arm, r={r})"
        for name, tg_, b in priors:
            v = [est_ratio(t_, r, tg_, b) for t_ in ti]; s = stats(v)
            L.append(f"| {name} | {s['med']:.2f} ({s['p10']:.2f}–{s['p90']:.2f}) | {s['w10']:.0%} / {s['w20']:.0%} | "
                     f"{np.mean(np.abs(np.array(v) / r - 1) > 1e-9):.0%} |")
    open(os.path.join(HERE, os.path.basename(D) + ("_scale_summary_295.md" if EXCL else "_scale_summary.md")), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
