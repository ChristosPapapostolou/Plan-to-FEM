"""Chance level for length precision in structgan_compare.py. Same mask rule for all: the share of a wall set's length that lies on the
engineer's shear-wall mask (3 x 3 px neighbourhood). 'all' = every vectorized wall (Stage-4 input, facades included),
i.e. the expected precision of a random selection of walls. Arms D, R, M, L: their selected shear walls (sw_extent
respected). Building-level paired differences arm - all, 2,000 bootstrap resamples."""
import json, glob, os, numpy as np, sys, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import structgan_compare as S
B = {x["uid"]: x["building"] for f in json.load(open(os.path.join("..", "ws_d", "folds.json")))["folds"].values() for x in f}
def prec(E, sw, only_sw):
    scale = float(E.get("scale_m_per_px") or 0.01); ep = E.get("edge_predictions", {}); tot = hit = 0.0
    for w in E["walls"]:
        if w.get("rejected"): continue
        P = {p["id"]: p for p in w["points"]}
        for r in w.get("rects", []):
            if only_sw and not (r.get("is_shear_wall") or (ep.get(r["id"], {}) or {}).get("is_shear_wall")): continue
            a, b = np.array((P[r["p1_id"]]["x"], P[r["p1_id"]]["y"])), np.array((P[r["p2_id"]]["x"], P[r["p2_id"]]["y"]))
            if only_sw and r.get("sw_extent"):
                f0, f1 = r["sw_extent"]; a, b = a + f0 * (b - a), a + f1 * (b - a)
            ts, h, L = S._hits(sw, a, b, scale); tot += L; hit += L * h.mean()
    return hit / tot if tot else np.nan
res = {}
for d in sorted(glob.glob(os.path.join("sg_runs", "*", ""))):
    sw = cv2.imread(os.path.join(d, "sw_mask.png"), 0); uid = json.load(open(os.path.join(d, "record.json")))["uid"]
    row = {"all": prec(json.load(open(os.path.join(d, "D", "floor_enriched.json"))), sw, False)}
    for arm in ("D", "R", "M", "L"):
        row[arm] = prec(json.load(open(os.path.join(d, arm, "floor_enriched.json"))), sw, True)
    res[uid] = row
json.dump(res, open("chance_precision.json", "w"), indent=0)
rng = np.random.default_rng(2026); blds = sorted({B[u] for u in res})
bv = lambda b, k: np.nanmean([res[u][k] for u in res if B[u] == b])
for k in ("all", "D", "R", "M", "L"):
    v = np.array([bv(b, k) for b in blds]); line = f"{k:4s} median {np.nanmedian(v):.3f} IQR {np.nanpercentile(v, 25):.3f}-{np.nanpercentile(v, 75):.3f}"
    if k != "all":
        dd = v - np.array([bv(b, "all") for b in blds]); dd = dd[~np.isnan(dd)]
        bs = [np.median(dd[rng.integers(0, len(dd), len(dd))]) for _ in range(2000)]
        line += f"   minus chance {np.median(dd):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]  above chance in {(dd > 0).mean():.0%} of buildings"
    print(line)
