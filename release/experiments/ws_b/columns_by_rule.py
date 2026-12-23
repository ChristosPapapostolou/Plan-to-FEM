"""Column sizes and tributary areas by placement rule, from the final records.

Inputs (storey-1 columns, as computed by ws_b.model_metrics at run time):
  MSD revised   : msd_full_true_new_final/<id>.json        (true scale, 4 storeys, final re-run 2026-12-05)
  MSD published : msd_full_true_published_final/<id>.json
  P01-P10       : ../p01_p10/runs_scaled_gtmo/<code>_<arm>/record.json (scale supplied, 3 storeys; deployed Stage 1 mo_s0, annotated walls minus openings)
Fields used: cols_by_source, size_by_source, trib_median_by_source (per-plan median tributary area of the columns
of each source on storey 1; the records keep no per-column areas, so the table gives the distribution over plans of
the per-plan medians).

Output: COLUMNS_BY_RULE.md, columns_by_rule.json
"""
import glob, json, os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
SETS = {
    "MSD revised": sorted(glob.glob(os.path.join(HERE, "msd_full_true_new_final", "*.json"))),
    "MSD published": sorted(glob.glob(os.path.join(HERE, "msd_full_true_published_final", "*.json"))),
    "P01-P10, from the image": sorted(glob.glob(os.path.join(EXP, "p01_p10", "runs_scaled_gtmo", "*_image", "record.json"))),
    "P01-P10, annotated walls": sorted(glob.glob(os.path.join(EXP, "p01_p10", "runs_scaled_gtmo", "*_gt", "record.json"))),
}
LABEL = {
    "gnn": "network proposal on a grid candidate", "span": "span rule", "span_rule": "span rule",
    "cover": "slab coverage", "short_pier": "short pier (l <= 4t)",
    "post_corner": "post, unsupported beam corner", "post_span": "post, beam run > 6 m",
    "post_beam_end": "post, unsupported beam end", "post_floating": "post, floating sub-assembly",
    "grid_rule": "grid intersection", "pier_boundary": "pier end", "corner": "corner fallback",
}
BINS = (250, 300, 350, 400)


def summarise(files):
    n_plans = 0
    count = defaultdict(int); plans_with = defaultdict(int); sizes = defaultdict(lambda: defaultdict(int))
    trib = defaultdict(list); total = 0
    for f in files:
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        if not r.get("cols_by_source"):
            continue
        n_plans += 1
        for s, c in r["cols_by_source"].items():
            count[s] += c; plans_with[s] += 1; total += c
        for s, h in (r.get("size_by_source") or {}).items():
            for b, c in h.items():
                sizes[s][int(float(b))] += c
        for s, t in (r.get("trib_median_by_source") or {}).items():
            if t is not None and t >= 0:
                trib[s].append(t)
    rows = []
    for s in sorted(count, key=lambda k: -count[k]):
        h = sizes[s]; n = sum(h.values()) or 1
        share = {f"{b}": h.get(b, 0) / n for b in BINS}
        share[">=450"] = sum(c for b, c in h.items() if b >= 450) / n
        t = np.array(trib[s]) if trib[s] else None
        rows.append(dict(source=s, label=LABEL.get(s, s), columns=count[s], share=count[s] / max(total, 1),
                         plans=plans_with[s], size_share=share, largest_mm=max(h) if h else None,
                         trib_median=None if t is None else float(np.median(t)),
                         trib_p10=None if t is None else float(np.percentile(t, 10)),
                         trib_p90=None if t is None else float(np.percentile(t, 90))))
    return dict(n_plans=n_plans, n_columns=total, rows=rows)


def main():
    out = {k: summarise(v) for k, v in SETS.items()}
    json.dump(out, open(os.path.join(HERE, "columns_by_rule.json"), "w"), indent=1)
    L = ["# Column sizes and tributary areas by placement rule", "",
         "Storey-1 columns of the final runs (`columns_by_rule.py`). Size shares are over all columns of the rule. "
         "Tributary area: median (10–90%) over plans of the per-plan median tributary area of the rule's columns, "
         "storey 1 (the records keep no per-column areas). The published system was sized by its legacy rule; its "
         "tributary areas are not computed (–).", ""]
    for name, S in out.items():
        L += [f"## {name}: {S['n_plans']} plans, {S['n_columns']} storey-1 columns", "",
              "| Rule | Columns | Share | Plans | 250 | 300 | 350 | 400 | ≥ 450 mm | Largest (mm) | Tributary area (m²) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in S["rows"]:
            sh = r["size_share"]
            ta = "–" if r["trib_median"] is None else f"{r['trib_median']:.1f} ({r['trib_p10']:.1f}–{r['trib_p90']:.1f})"
            L.append(f"| {r['label']} | {r['columns']:,} | {100 * r['share']:.0f}% | {r['plans']:,} | "
                     + " | ".join(f"{100 * sh[k]:.0f}%" for k in ("250", "300", "350", "400", ">=450"))
                     + f" | {r['largest_mm']} | {ta} |")
        L.append("")
    open(os.path.join(HERE, "COLUMNS_BY_RULE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
