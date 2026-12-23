"""MSD at the true scale: rescale the stored Stage-2 layouts to the scale of the MSD coordinate channels.

The reported MSD runs vectorized each struct_in raster with the thickness-based scale calibration (target 0.20 m),
which builds MSD plans at about half their true size (MSD walls are drawn about 0.39 m thick; see msd_scale.py).
Here the vectorization is kept exactly (same walls, junctions and topology as the reported runs) and only the
metric scale is corrected: the Stage-4 input stripped from msd_full/enriched_v5 is scaled by
f = true m/px / estimated m/px (points, rect lengths and thicknesses, scale_m_per_px). Stage 4 and the exporter
then run at the true scale (reselect.py -> enriched_true_pub / enriched_true_new; ws_b_msd.py).

Thickness cap: rescaled thicknesses are capped at MAX_T = 0.50 m, Stage 2's own maximum wall thickness. MSD walls are
drawn about 0.35-0.40 m thick at the true scale, but on the coarsest rasters (>= ~0.07 m/px) the walls are only about
4 px wide and quantization inflates them; above 0.60 m Stage 3 rejects them as non-walls, which emptied 81 plans and
removed > 10% of the wall length on 936 plans in the first attempt (2026-12-03). The cap keeps every wall.

  python msd_rescale.py         -> msd_full/stage4in_true/<id>.json, ws_e/msd_rescale.csv
"""
import csv, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "ws_b"))
from reselect import strip  # noqa: E402

SI = os.path.join(os.environ.get("MSD_DIR", os.path.join("modified-swiss-dwellings-v2", "train")), "struct_in")
SRC = os.path.join(EXP, "msd_full", "enriched_v5")
DST = os.path.join(EXP, "msd_full", "stage4in_true")
MAX_T = 0.50


def main():
    os.makedirs(DST, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        i = os.path.basename(f)[:-5]
        a = np.load(os.path.join(SI, f"{i}.npy")).astype(np.float32)
        true = float(np.median(np.diff(a[..., 1], axis=1)))
        E = strip(json.load(open(f)))
        est = float(E["scale_m_per_px"]); k = true / est
        L = Lc = 0.0
        for w in E["walls"]:
            for p in w.get("points", []):
                p["x"] = round(p["x"] * k, 4); p["y"] = round(p["y"] * k, 4)
            for r in w.get("rects", []):
                t = r["thickness_m"] * k
                r["length_m"] = round(r["length_m"] * k, 4); r["thickness_m"] = round(min(t, MAX_T), 4)
                if not w.get("rejected"):
                    L += r["length_m"]; Lc += r["length_m"] * (t > MAX_T)
        off = E.get("offset") or {}
        E["offset"] = {kk: round(float(v) * k, 4) for kk, v in off.items()}
        E["scale_m_per_px"] = true
        E["scale_true_rescale"] = dict(true_m_per_px=true, est_m_per_px=est, factor=round(k, 5),
                                       source="MSD struct_in coordinate channels", thickness_cap_m=MAX_T,
                                       capped_length_share=round(Lc / L, 4) if L else 0.0)
        json.dump(E, open(os.path.join(DST, f"{i}.json"), "w"))
        rows.append(dict(id=i, true_m_per_px=true, est_m_per_px=est, factor=k, capped_share=Lc / L if L else 0.0))
    with open(os.path.join(HERE, "msd_rescale.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    k = np.array([r["factor"] for r in rows])
    c = np.array([r["capped_share"] for r in rows])
    print(len(rows), "plans; factor p5/p50/p95", np.percentile(k, [5, 50, 95]).round(3),
          f"; wall length capped at {MAX_T} m: median {np.median(c):.3f}, p90 {np.percentile(c, 90):.3f}, plans > 10%: {(c > 0.1).sum()}")


if __name__ == "__main__":
    main()
