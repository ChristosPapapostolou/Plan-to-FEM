"""Tables of the degradation sweep (degrade_sweep.py).  python degrade_summary.py [runs_dir]  ->  degrade_summary.md

Per condition over the 30 plans: completion, Stage-1 wall IoU, Stage-2 wall-centreline F1 (0.15 m), wall length
over the annotated length, coherence score, and paired changes against the clean drawing of the same plan:
columns, shear-wall ratio, concrete, cracked T1, torsion ratio. Paired medians with 95% bootstrap CIs over plans
(2,000 resamples).
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "degrade_summary.md" if len(sys.argv) <= 2 else sys.argv[2])
sys.path.insert(0, HERE)
from degrade_sweep import CONDS  # noqa: E402

rng = np.random.default_rng(0)


def ci(x, f=np.median):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return "–"
    b = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
    return f"{f(x):+.3g} [{np.percentile(b, 2.5):+.3g}, {np.percentile(b, 97.5):+.3g}]"


def med(x, fmt="{:.3f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return fmt.format(np.median(x)) if x else "–"


def main():
    R = {}
    for code in sorted(os.listdir(RUNS)):
        for c in CONDS:
            p = os.path.join(RUNS, code, c, "record.json")
            if os.path.exists(p):
                try:
                    R[(code, c)] = json.load(open(p))
                except ValueError:
                    pass
    codes = sorted({k[0] for k in R})
    g = lambda r, k: (r.get(k) if r and not r.get("error") else None)  # noqa: E731
    tor = lambda r: (max(r["torsion_ratio_X_acc"], r["torsion_ratio_Y_acc"])  # noqa: E731
                     if r and not r.get("error") and r.get("torsion_ratio_X_acc") is not None else None)
    L = ["# Degradation sweep: full chain on 30 CubiCasa5K test plans", "",
         f"`degrade_sweep.py`, runs in `{os.path.relpath(RUNS, HERE)}/`. Median over plans; paired = against the clean "
         "drawing of the same plan, median [95% bootstrap CI].", "",
         "## Completion and vectorization", "",
         "| Condition | runs | complete | solved, no floating member | hanging joints (plans) | principal frame applied | "
         "Stage-1 wall IoU | centreline P / R / F1 | wall length / annotated | coherence (mean) | plans with a failed check |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for c in CONDS:
        rs = [R.get((k, c)) for k in codes]; rs = [r for r in rs if r]
        ok = [r for r in rs if not r.get("error")]
        solved = [r for r in ok if r.get("ok") and r.get("cr_ok") and not r.get("n_float_members")]
        hang = sum(1 for r in ok if r.get("n_hanging_nodes"))
        pf = sum(1 for r in ok if abs(r.get("principal_rot_deg") or 0) > 0)
        fails = sum(1 for r in ok if any(v == "fail" for v in (r.get("checks") or {}).values()))
        lr = [g(r, "wall_len_m") / g(r, "gt_wall_len_m") for r in ok if g(r, "gt_wall_len_m")]
        L.append(f"| {c} | {len(rs)} | {len(ok)} | {len(solved)} | {hang} | {pf} | {med([g(r, 'stage1_wall_iou') for r in ok])} | "
                 f"{med([g(r, 'cl_precision') for r in ok], '{:.2f}')} / {med([g(r, 'cl_recall') for r in ok], '{:.2f}')} / "
                 f"{med([g(r, 'cl_f1') for r in ok], '{:.2f}')} | {med(lr, '{:.2f}')} | "
                 f"{np.mean([g(r, 'score') for r in ok]) if ok else float('nan'):.3f} | {fails} |")
    L += ["", "## Paired changes against the clean drawing", "",
          "| Condition | Stage-1 IoU | centreline F1 | storey-1 columns (ratio) | shear-wall ratio X / Y (pp) | "
          "concrete (m³/m²) | cracked T1 (%) | plans with cracked T1 within ±10% | torsion ratio (acc., abs.) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS[1:]:
        P = [(R.get((k, "clean")), R.get((k, c))) for k in codes]
        P = [(a, b) for a, b in P if a and b and not a.get("error") and not b.get("error")]
        d = lambda k, rel=False: [((g(b, k) / g(a, k) - 1) * 100 if rel else g(b, k) - g(a, k))  # noqa: E731
                                  for a, b in P if g(a, k) is not None and g(b, k) is not None and (not rel or g(a, k))]
        cr = d("cr_T1", True)
        within = f"{sum(abs(v) <= 10 for v in cr)}/{len(cr)}" if cr else "–"
        colr = [g(b, "n_cols") / g(a, "n_cols") for a, b in P if g(a, "n_cols")]
        tt = [tor(b) - tor(a) for a, b in P if tor(a) is not None and tor(b) is not None]
        L.append(f"| {c} | {ci(d('stage1_wall_iou'))} | {ci(d('cl_f1'))} | {ci(colr)} | "
                 f"{ci(d('sw_ratio_X'))} / {ci(d('sw_ratio_Y'))} | {ci(d('conc_m3_per_m2'))} | {ci(cr)} | {within} | {ci(tt)} |")
        rows.append(dict(cond=c, n=len(P), cr_T1_abs_med=float(np.median(np.abs(cr))) if cr else None))
    L += ["", "Median absolute change of cracked T1 against clean (%): " +
          ", ".join(f"{r['cond']} {r['cr_T1_abs_med']:.1f}" for r in rows if r["cr_T1_abs_med"] is not None)]
    errs = [(k, c, r["error"][:120]) for (k, c), r in R.items() if r.get("error")]
    if errs:
        L += ["", "## Errors", ""] + [f"- {k} {c}: `{e}`" for k, c, e in errs]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    keys = ["code", "cond", "error", "stage1_wall_iou", "cl_precision", "cl_recall", "cl_f1", "wall_len_m", "gt_wall_len_m",
            "principal_rot_deg", "median_wall_thickness_m", "score", "n_cols", "sw_ratio_X", "sw_ratio_Y", "conc_m3_per_m2",
            "area_m2", "T1", "cr_T1", "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "n_float_members", "n_hanging_nodes",
            "ok", "cr_ok", "seconds"]
    with open(OUT.replace(".md", ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        w.writerows(R[k] for k in sorted(R))
    print("\n".join(L))


if __name__ == "__main__":
    main()
