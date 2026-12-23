"""Stage-2 scale estimate vs the true scale of MSD plans, from the struct_in coordinate channels.

True m/px = pixel step of channel 1 (x ramp, metres). Estimated m/px = scale_m_per_px of the Stage-2/4 output
(msd_full/enriched_v8). Also: room area from graph_out polygons (metres) vs the model plan area,
and the implied true drawn wall thickness (Stage-2 median thickness in px x true m/px). Writes msd_scale.csv."""
import csv, glob, json, os, pickle
import numpy as np
MSD = os.environ.get("MSD_DIR", os.path.join("modified-swiss-dwellings-v2", "train"))
ENR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "msd_full", "enriched_v8")
HERE = os.path.dirname(os.path.abspath(__file__))
def parea(P):
    P = np.asarray(P); x, y = P[:, 0], P[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
rows = []
for f in sorted(glob.glob(os.path.join(ENR, "*.json"))):
    i = os.path.basename(f)[:-5]
    a = np.load(os.path.join(MSD, "struct_in", f"{i}.npy")).astype(np.float32)
    true = float(np.median(np.diff(a[..., 1], axis=1)))
    F = json.load(open(f))
    G = pickle.load(open(os.path.join(MSD, "graph_out", f"{i}.pickle"), "rb"))
    rooms = sum(parea(d["geometry"]) for _, d in G.nodes(data=True) if "geometry" in d)
    k = float(F.get("scale_autocalibrated_factor") or 1.0)
    # median wall thickness seen by Stage 2, in px: calibration sets it to 0.20 m, so t_px = 0.20 / est (if rescaled)
    t_px = 0.20 / F["scale_m_per_px"] if k != 1.0 else np.nan
    rows.append(dict(id=i, true_m_per_px=true, est_m_per_px=F["scale_m_per_px"], ratio=F["scale_m_per_px"] / true, k=k,
                     plan_area_m2=F["sw_selection"]["plan_area_m2"], room_area_m2=rooms,
                     plan_area_true_m2=F["sw_selection"]["plan_area_m2"] * (true / F["scale_m_per_px"]) ** 2,
                     wall_t_px=t_px, wall_t_true_m=t_px * true))
with open(os.path.join(HERE, "msd_scale.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
r = {k: np.array([x[k] for x in rows], float) for k in rows[0] if k != "id"}
p = lambda v: np.nanpercentile(v, [5, 25, 50, 75, 95]).round(4)  # noqa: E731
print(len(rows), "plans")
print("true m/px          ", p(r["true_m_per_px"]))
print("estimated m/px     ", p(r["est_m_per_px"]))
print("estimated / true   ", p(r["ratio"]), " within +-10%:", np.mean(np.abs(r["ratio"] - 1) <= 0.1).round(3), " within +-20%:", np.mean(np.abs(r["ratio"] - 1) <= 0.2).round(3))
print("calibration factor ", p(r["k"]), " not rescaled:", np.mean(r["k"] == 1.0).round(3))
print("model plan area m2 ", p(r["plan_area_m2"]))
print("room area m2 (true)", p(r["room_area_m2"]))
print("plan area at true scale", p(r["plan_area_true_m2"]))
print("drawn wall thickness px", p(r["wall_t_px"]), " true m", p(r["wall_t_true_m"]))
print("corr(log ratio, log true)", np.corrcoef(np.log(r["ratio"]), np.log(r["true_m_per_px"]))[0, 1].round(3))
