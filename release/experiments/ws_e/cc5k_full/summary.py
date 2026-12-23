"""Tables of the full CubiCasa5K test experiment (cc5k_full.py).  python summary.py  ->  CC5K_FULL_RESULTS.md

Per arm: completion, solved without floating members, hanging joints, perception and vectorization medians, structure.
Paired (img - gt, same plan): median [95% bootstrap CI over plans, 2,000 resamples]; cracked T1 ratio img/gt with the
share of plans within +-10% / +-20%; strata by drawing style and by scale confirmation.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
rng = np.random.default_rng(0)
R = {}
for k in sorted(os.listdir(RUNS)):
    for arm in ("gt", "img"):
        p = os.path.join(RUNS, k, arm, "record.json")
        if os.path.exists(p):
            R.setdefault(k, {})[arm] = json.load(open(p))


def ok(r):
    return r is not None and not r.get("error")


def num(r, f):
    v = r.get(f) if r else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def med(x, fmt="{:.3f}"):
    x = [v for v in x if v is not None]
    return (fmt.format(np.median(x)) + f" ({fmt.format(np.percentile(x, 10))}–{fmt.format(np.percentile(x, 90))})") if x else "–"


def ci(x, fmt="{:+.3f}"):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return "–"
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
    return f"{fmt.format(np.median(x))} [{fmt.format(np.percentile(b, 2.5))}, {fmt.format(np.percentile(b, 97.5))}]"


def tors(r):
    a, b = num(r, "torsion_ratio_X_acc"), num(r, "torsion_ratio_Y_acc")
    return max(a, b) if a is not None and b is not None else None


def sw(r):
    a, b = num(r, "sw_ratio_X"), num(r, "sw_ratio_Y")
    return (a + b) / 2 if a is not None and b is not None else None


def wl(r):
    a, b = num(r, "wall_len_m"), num(r, "gt_wall_len_m")
    return a / b if a is not None and b else None


def failed(r):
    return int((r.get("n_fail") or 0) > 0)


L = ["# Full CubiCasa5K test experiment", "",
     "`cc5k_full.py`: Stages 2–5 on the 387 test plans from the annotated walls (doors and windows removed, `gt`) and from "
     "the deployed Stage-1 mask (`img`), scale supplied (0.01 m/px), 3 storeys × 3.0 m. Medians (10–90%).", ""]
keys = sorted(R)
L += ["## Completion", "", "| | gt | img |", "|---|---|---|"]
for lab, f in [("runs", lambda r: r is not None), ("complete", ok),
               ("solved (gross and cracked), no floating member",
                lambda r: ok(r) and r.get("ok") and r.get("cr_ok") and not r.get("n_float_members")),
               ("hanging joints (plans)", lambda r: ok(r) and bool(r.get("n_hanging_nodes"))),
               ("a failed check (plans)", lambda r: ok(r) and failed(r))]:
    L.append(f"| {lab} | {sum(bool(f(R[k].get('gt'))) for k in keys)} | {sum(bool(f(R[k].get('img'))) for k in keys)} |")
errs = [(k, a, R[k][a]["error"][:140]) for k in keys for a in R[k] if R[k][a].get("error")]
if errs:
    L += ["", "Errors:"] + [f"- {k} {a}: `{e}`" for k, a, e in errs[:30]]

both = [k for k in keys if ok(R[k].get("gt")) and ok(R[k].get("img"))]
F = [("Stage-1 wall IoU", lambda r: num(r, "stage1_wall_iou"), "{:.3f}"),
     ("segment precision", lambda r: num(r, "seg_precision"), "{:.3f}"),
     ("segment recall", lambda r: num(r, "seg_recall"), "{:.3f}"),
     ("segment F1", lambda r: num(r, "seg_f1"), "{:.3f}"),
     ("junction precision", lambda r: num(r, "junction_precision"), "{:.3f}"),
     ("junction recall", lambda r: num(r, "junction_recall"), "{:.3f}"),
     ("centreline F1 (0.15 m, openings removed)", lambda r: num(r, "cl_f1"), "{:.3f}"),
     ("wall length / annotated", wl, "{:.2f}"),
     ("consolidated rects (graph size)", lambda r: num(r, "n_rects_consolidated"), "{:.0f}"),
     ("coherence score", lambda r: num(r, "score"), "{:.3f}"),
     ("story-1 columns", lambda r: num(r, "n_cols"), "{:.0f}"),
     ("columns per 100 m²", lambda r: num(r, "cols_per_100m2"), "{:.1f}"),
     ("shear-wall ratio, mean of X and Y (%)", sw, "{:.2f}"),
     ("concrete (m³/m²)", lambda r: num(r, "conc_m3_per_m2"), "{:.3f}"),
     ("gross T1 (s)", lambda r: num(r, "T1"), "{:.3f}"),
     ("cracked T1 (s)", lambda r: num(r, "cr_T1"), "{:.3f}"),
     ("torsion ratio, ±0.05 L, max of X and Y", tors, "{:.2f}")]
L += ["", f"## Per arm and paired ({len(both)} plans with both arms complete)", "",
      "| Quantity | gt | img | paired img − gt, median [95% CI] |", "|---|---|---|---|"]
for lab, f, fmt in F:
    g = [f(R[k]["gt"]) for k in both]; i = [f(R[k]["img"]) for k in both]
    d = [b - a if a is not None and b is not None else None for a, b in zip(g, i)]
    L.append(f"| {lab} | {med(g, fmt)} | {med(i, fmt)} | {ci(d, '{:+.3f}') if lab != 'Stage-1 wall IoU' else '–'} |")


def t1_block(ks, title):
    rt = [num(R[k]["img"], "cr_T1") / num(R[k]["gt"], "cr_T1") for k in ks
          if num(R[k]["img"], "cr_T1") and num(R[k]["gt"], "cr_T1")]
    rt = np.asarray(rt)
    if not len(rt):
        return f"| {title} | 0 | – | – | – | – | – |"
    dev = np.abs(rt - 1)
    dt = [tors(R[k]["img"]) - tors(R[k]["gt"]) for k in ks if tors(R[k]["img"]) is not None and tors(R[k]["gt"]) is not None]
    return (f"| {title} | {len(rt)} | {np.median(rt):.3f} | {100 * np.median(dev):.0f}% / {100 * np.percentile(dev, 90):.0f}% | "
            f"{100 * (dev <= 0.10).mean():.0f}% / {100 * (dev <= 0.20).mean():.0f}% | "
            f"{np.median(np.abs(dt)):.2f} / {np.percentile(np.abs(dt), 90):.2f} | "
            f"{np.median([num(R[k]['img'], 'stage1_wall_iou') for k in ks]):.3f} |")


L += ["", "## Cracked T1 and torsion, image against annotated walls, by stratum", "",
      "| Stratum | plans | median T1 img / gt | median / p90 of abs(T1 ratio − 1) | within ±10% / ±20% | "
      "abs Δ torsion ratio, median / p90 | median Stage-1 IoU |", "|---|---|---|---|---|---|---|"]
L.append(t1_block(both, "all"))
for c in ("high_quality_architectural", "high_quality", "colorful"):
    L.append(t1_block([k for k in both if R[k]["gt"]["category"] == c], c))
L.append(t1_block([k for k in both if R[k]["gt"].get("scale_confirmed")], "scale confirmed (1 px = 1 cm)"))
L.append(t1_block([k for k in both if not R[k]["gt"].get("scale_confirmed")], "scale not confirmed"))
iou = np.array([num(R[k]["img"], "stage1_wall_iou") for k in both])
if len(iou):
    q = np.percentile(iou, [25, 50, 75])
    for lo, hi, lab in [(0, q[0], "IoU lowest quarter"), (q[0], q[1], "IoU second quarter"),
                        (q[1], q[2], "IoU third quarter"), (q[2], 1.01, "IoU highest quarter")]:
        L.append(t1_block([k for k, v in zip(both, iou) if lo <= v < hi], f"{lab} ({lo:.2f}–{min(hi, 1):.2f})"))
L += ["", "Check outcomes, plans with each check failed (gt / img):", ""]
names = sorted({n for k in both for a in ("gt", "img") for n in (R[k][a].get("checks") or {})})
for n in names:
    L.append(f"- {n}: {sum((R[k]['gt'].get('checks') or {}).get(n) == 'fail' for k in both)} / "
             f"{sum((R[k]['img'].get('checks') or {}).get(n) == 'fail' for k in both)}")
open(os.path.join(HERE, "CC5K_FULL_RESULTS.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
