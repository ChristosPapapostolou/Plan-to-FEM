"""Summary of thickness_sens.py / scale_sens.py: change of the response against the unperturbed
pipeline run (delta / err = 0) per plan; medians and 10-90% over plans, per plan set and arm.

  python thickness_summary.py thick|scale
Writes <thick|scale>_summary.md.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIND = sys.argv[1] if len(sys.argv) > 1 else "thick"
KEY = "delta" if KIND == "thick" else "err"


def drift(r):
    a, b = r.get("cr_roof_drift_X"), r.get("cr_roof_drift_Y")
    return max(a, b) if a is not None and b is not None else None


def tors(r):
    a, b = r.get("torsion_ratio_X_acc"), r.get("torsion_ratio_Y_acc")
    return max(a, b) if a is not None and b is not None else None


def swr(r):
    a, b = r.get("sw_ratio_X"), r.get("sw_ratio_Y")
    return 100 * (a + b) / 2 if a is not None and b is not None else None


def q(v, fmt="{:+.1f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return "–"
    return (fmt + " (" + fmt + " to " + fmt + ")").format(np.median(v), np.percentile(v, 10), np.percentile(v, 90))


def main():
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, KIND, "*.json"))]
    unit = "mm" if KIND == "thick" else "%"
    L = [f"# {'Wall-thickness' if KIND == 'thick' else 'Scale-error'} sensitivity\n",
         f"{len(recs)} plans. Change against the unperturbed pipeline run of the same plan: median (10–90%) over plans. "
         "Torsion: max over X/Y of the ratio with accidental eccentricity. Drift: cracked roof drift, max X/Y. "
         "Eccentricity verdict: share of plans whose sanity `eccentricity` status differs from the base. "
         "Shear-wall ratio: mean of X and Y, storey 1.\n"]
    n_err = sum(1 for r in recs for x in r["runs"] if x.get("error"))
    L.append(f"Runs with errors: {n_err}.\n")
    for sset in ("P", "MSD"):
        R = [r for r in recs if r["set"] == sset]
        if not R:
            continue
        L.append(f"## {'P01–P10 (CubiCasa5K, image arm, 3 storeys)' if sset == 'P' else 'MSD at the true scale (4 storeys)'} — {len(R)} plans\n")
        hdr = "| arm | " + KEY + f" ({unit}) | T1 cracked (%) | cracked drift (%) | torsion ratio (abs.) | ecc. verdict changed | " \
              "shear-wall ratio (pp) | storey-1 columns (abs.) | score (abs.)"
        if KIND == "scale":
            hdr += " | shear-wall layout F1 vs base | calibration would trigger"
        L.append(hdr + " |"); L.append("|" + "---|" * (hdr.count("|") - 0))
        steps = sorted({x[KEY] for r in R for x in r["runs"] if x[KEY] != 0})
        for arm in ("pipeline", "model"):
            for d in steps:
                cT, cD, cTo, cE, cS, cC, cSc, F1, trig = [], [], [], [], [], [], [], [], []
                for r in R:
                    b = next((x for x in r["runs"] if x["arm"] == "pipeline" and x[KEY] == 0 and not x.get("error")), None)
                    x = next((x for x in r["runs"] if x["arm"] == arm and x[KEY] == d and not x.get("error")), None)
                    if not b or not x:
                        continue
                    cT.append(100 * (x["cr_T1"] / b["cr_T1"] - 1) if x.get("cr_T1") and b.get("cr_T1") else None)
                    cD.append(100 * (drift(x) / drift(b) - 1) if drift(x) and drift(b) else None)
                    cTo.append(tors(x) - tors(b) if tors(x) is not None and tors(b) is not None else None)
                    cE.append(float(x["checks"].get("eccentricity") != b["checks"].get("eccentricity")))
                    cS.append(swr(x) - swr(b) if swr(x) is not None and swr(b) is not None else None)
                    cC.append(x["n_cols"] - b["n_cols"]); cSc.append(x["score"] - b["score"])
                    F1.append(x.get("sw_f1_vs_base")); trig.append(x.get("calib_would_trigger"))
                lab = f"{d * 1000:+.0f}" if KIND == "thick" else f"{d * 100:+.0f}"
                row = (f"| {arm} | {lab} | {q(cT)} | {q(cD)} | {q(cTo, '{:+.2f}')} | {np.mean(cE):.0%} | {q(cS, '{:+.2f}')} | "
                       f"{q(cC, '{:+.0f}')} | {q(cSc, '{:+.3f}')}")
                if KIND == "scale":
                    row += (f" | {q(F1, '{:.2f}') if arm == 'pipeline' else '1 (fixed)'} | "
                            f"{(np.mean([t for t in trig if t is not None]) if arm == 'pipeline' else float('nan')):.0%}")
                L.append(row + " |")
        L.append("")
    open(os.path.join(HERE, f"{KIND}_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
