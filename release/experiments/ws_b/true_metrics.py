"""Extra MSD metrics per run directory (as in true_scale_metrics.txt).  python true_metrics.py <variant> [...]"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def stats(variant):
    d = os.path.join(HERE, f"msd_{variant}")
    R = [json.load(open(os.path.join(d, f))) for f in os.listdir(d) if f.endswith(".json")]
    R = [r for r in R if not r.get("error")]
    med = lambda k: np.median([r[k] for r in R if r.get(k) is not None])  # noqa: E731
    dr = np.array([1000 * max(r["cr_roof_drift_X"], r["cr_roof_drift_Y"]) for r in R])
    uz = np.array([r.get("max_uz_mm") or 0 for r in R])
    tor = lambda r, s: max(r[f"torsion_ratio_X{s}"], r[f"torsion_ratio_Y{s}"])  # noqa: E731
    hist = {}
    for r in R:
        for k, v in (r.get("size_hist") or {}).items():
            hist[int(k)] = hist.get(int(k), 0) + v
    big = [r for r in R if any(int(k) >= 450 and v for k, v in (r.get("size_hist") or {}).items())]
    L = [f"== {variant} (n={len(R)})",
         f" area m2 median {med('area_m2'):.0f}",
         f" score mean {np.mean([r['score'] for r in R]):.3f}; T1 gross median {med('T1'):.3f}; cracked {med('cr_T1'):.3f} "
         f"(p95 {np.percentile([r['cr_T1'] for r in R], 95):.3f})",
         f" cracked drift permille median/p95/max {np.median(dr):.2f}/{np.percentile(dr, 95):.2f}/{dr.max():.1f}",
         f" torsion>1.5 without/with acc: {sum(tor(r, '') > 1.5 for r in R)}/{sum(tor(r, '_acc') > 1.5 for r in R)}",
         f" wall shear share X median {med('wall_shear_share_X'):.3f}",
         f" max gravity defl {uz.max():.2f}, p95 {np.percentile(uz, 95):.2f}, plans >20mm {(uz > 20).sum()}; "
         f"mean hanging {np.mean([r.get('n_hanging_nodes') or 0 for r in R]):.3f}",
         f" columns total {sum(hist.values())}; at 250 {hist.get(250, 0)}; at 400 {hist.get(400, 0)}; "
         f">=450 {sum(v for k, v in hist.items() if k >= 450)} on {len(big)} plans; max size {max(hist)}",
         f" n_cols median {med('n_cols'):.0f}; per100 {med('cols_per_100m2'):.1f}; area/col {med('area_per_col'):.2f}; "
         f"nn {med('nn_spacing'):.2f}; conc {med('conc_m3_per_m2'):.3f}"]
    for c in ("lateral_lines", "eccentricity", "beam_support", "slab_span", "column_continuity"):
        L.append(f"   {c}: fail {sum(r['checks'][c] == 'fail' for r in R)} warn {sum(r['checks'][c] == 'warn' for r in R)}")
    return "\n".join(L)


if __name__ == "__main__":
    for v in sys.argv[1:]:
        print(stats(v))
