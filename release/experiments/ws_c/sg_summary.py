"""Summary of structgan_compare.py: building-level medians per arm and paired differences against the engineer.

Drawings of one building (groups of ws_d/groups.json) are averaged first, so near-copies count once. CIs: 2,000 bootstrap
resamples over buildings. Writes sg_summary.md and sg_records.csv.
"""
import csv, json, os, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ARMS = ("E", "E2", "D", "R", "M", "L")
NAMES = {"E": "Engineer, same exporter rules", "E2": "Engineer, drawn walls kept (reference)",
         "D": "Plan-to-FEM deployed", "R": "Rules only (no network)", "M": "Deployed, engineer's wall quantity",
         "L": "Submitted selector (legacy)"}
RNG = np.random.default_rng(2026)


def building_of():
    F = json.load(open(os.path.join(EXP, "ws_d", "folds.json")))
    return {x["uid"]: x["building"] for fold in F["folds"].values() for x in fold}


def flat(rec):
    out = []
    for arm, r in (rec.get("arms") or {}).items():
        if r.get("error") or not r.get("ok"):
            continue
        dX = r.get("cr_roof_drift_X"); dY = r.get("cr_roof_drift_Y")
        row = dict(uid=rec["uid"], arm=arm, score=r.get("score"), T1=r.get("T1"), cr_T1=r.get("cr_T1"),
                   T_X=r.get("T_X"), T_Y=r.get("T_Y"),
                   cr_drift=max(dX, dY) * 1e3 if dX is not None and dY is not None else None,
                   torsion_acc=max(r.get("torsion_ratio_X_acc") or 0, r.get("torsion_ratio_Y_acc") or 0) or None,
                   wall_shear=min(r.get("wall_shear_share_X") or 0, r.get("wall_shear_share_Y") or 0) or None,
                   sw_X=100 * (r.get("sw_ratio_X") or 0), sw_Y=100 * (r.get("sw_ratio_Y") or 0),
                   n_cols=r.get("n_cols"), conc=r.get("conc_m3_per_m2"), area=r.get("area_m2"),
                   sw_prec=r.get("sw_prec"), sw_rec=r.get("sw_rec"), sw_f1=r.get("sw_f1"),
                   line_rec=np.nanmean([np.nan if r.get(k) is None else r[k] for k in ("line_rec_X", "line_rec_Y")])
                   if any(r.get(k) is not None for k in ("line_rec_X", "line_rec_Y")) else None,
                   shear_emd=np.nanmean([np.nan if r.get(k) is None else r[k] for k in ("shear_emd_X", "shear_emd_Y")])
                   if any(r.get(k) is not None for k in ("shear_emd_X", "shear_emd_Y")) else None,
                   shear_on_eng=np.nanmean([np.nan if r.get(k) is None else r[k]
                                            for k in ("shear_on_eng_lines_X", "shear_on_eng_lines_Y")])
                   if any(r.get(k) is not None for k in ("shear_on_eng_lines_X", "shear_on_eng_lines_Y")) else None,
                   n_float=r.get("n_float_members"), split=rec["uid"].split("/")[1], scale_factor=rec.get("scale_factor"))
        out.append(row)
    return out


def main():
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "sg_runs", "*", "record.json"))]
    B = building_of()
    rows = [r for rec in recs for r in flat(rec)]
    for r in rows:
        r["building"] = B.get(r["uid"])
    keys = [k for k in rows[0] if k not in ("uid", "arm", "split", "building")]
    with open(os.path.join(HERE, "sg_records.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "building", "split", "arm"] + keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in w.fieldnames})
    n_err = sum(1 for rec in recs if rec.get("error"))
    arm_err = {a: sum(1 for rec in recs if (rec.get("arms") or {}).get(a, {}).get("error") or
                      not (rec.get("arms") or {}).get(a, {}).get("ok")) for a in ARMS}

    # building-level means per arm, only drawings where all arms solved (paired)
    ok_uids = {u for u in {r["uid"] for r in rows} if all(any(x["uid"] == u and x["arm"] == a for x in rows) for a in ARMS)}
    bl = {}
    for r in rows:
        if r["uid"] in ok_uids:
            bl.setdefault((r["building"], r["arm"]), []).append(r)
    blds = sorted({b for b, _ in bl})

    def bval(b, a, k):
        v = [x[k] for x in bl.get((b, a), []) if x.get(k) is not None and not (isinstance(x[k], float) and np.isnan(x[k]))]
        return float(np.mean(v)) if v else np.nan

    def med(a, k):
        v = np.array([bval(b, a, k) for b in blds]); v = v[~np.isnan(v)]
        return (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) if len(v) else (np.nan,) * 3

    def paired(a, ref, k, rel=False):
        x = np.array([bval(b, a, k) for b in blds]); y = np.array([bval(b, ref, k) for b in blds])
        m = ~(np.isnan(x) | np.isnan(y)) & ((y > 0) if rel else True)
        x, y = x[m], y[m]
        d = (x / y - 1) * 100 if rel else x - y
        bs = [np.median(d[RNG.integers(0, len(d), len(d))]) for _ in range(2000)]
        return np.median(d), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d)

    L = []
    L.append("# StructGAN engineer layouts vs Plan-to-FEM \n")
    L.append(f"{len(recs)} drawings run, {n_err} failed in Stages 2-4; per-arm export/solve failures: {arm_err}. "
             f"Paired set (all arms solved): {len(ok_uids)} drawings in {len(blds)} buildings. "
             f"{STOREYS_NOTE}\n")
    L.append("Values: median (IQR) over buildings (drawings of one building averaged first).\n")
    fmt = lambda t, n=3: "–" if np.isnan(t[0]) else f"{t[0]:.{n}f} ({t[1]:.{n}f}–{t[2]:.{n}f})"  # noqa: E731
    L.append("## Layout\n")
    L.append("| Arm | shear-wall ratio X (%) | Y (%) | length precision | length recall | F1 | line recall |")
    L.append("|---|---|---|---|---|---|---|")
    for a in ARMS:
        L.append(f"| {a}: {NAMES[a]} | {fmt(med(a, 'sw_X'), 2)} | {fmt(med(a, 'sw_Y'), 2)} | {fmt(med(a, 'sw_prec'), 2)} | "
                 f"{fmt(med(a, 'sw_rec'), 2)} | {fmt(med(a, 'sw_f1'), 2)} | {fmt(med(a, 'line_rec'), 2)} |")
    L.append("\n## Response (4 storeys x 3.0 m, revision check)\n")
    L.append("| Arm | T1 (s) | T1 cracked (s) | cracked roof drift (‰) | torsion ratio (acc. ecc.) | wall shear share | "
             "storey-1 columns | concrete (m³/m²) | coherence |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        L.append(f"| {a} | {fmt(med(a, 'T1'))} | {fmt(med(a, 'cr_T1'))} | {fmt(med(a, 'cr_drift'), 3)} | "
                 f"{fmt(med(a, 'torsion_acc'), 2)} | {fmt(med(a, 'wall_shear'), 3)} | {fmt(med(a, 'n_cols'), 0)} | "
                 f"{fmt(med(a, 'conc'), 3)} | {fmt(med(a, 'score'), 3)} |")
    L.append("\n## Base-shear distribution over wall lines (against E2)\n")
    L.append("| Arm | distance between shear distributions (/ plan size) | share of base shear on engineer lines |")
    L.append("|---|---|---|")
    for a in ARMS:
        if a == "E2":
            continue
        L.append(f"| {a} | {fmt(med(a, 'shear_emd'), 3)} | {fmt(med(a, 'shear_on_eng'), 2)} |")
    L.append("\n## Paired differences against the engineer (median over buildings, 95% bootstrap CI)\n")
    L.append("| Arm | ref | T1 (%) | T1 cracked (%) | cracked drift (%) | torsion ratio (abs.) | shear-wall X (pp) | Y (pp) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ref in ("E2", "E"):
        for a in ("D", "R", "M", "L") + (("E",) if ref == "E2" else ()):
            c = lambda k, rel: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*paired(a, ref, k, rel)[:3])  # noqa: E731
            c2 = lambda k: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*paired(a, ref, k, False)[:3])  # noqa: E731
            L.append(f"| {a} | {ref} | {c('T1', True)} | {c('cr_T1', True)} | {c('cr_drift', True)} | "
                     f"{c2('torsion_acc')} | {c2('sw_X')} | {c2('sw_Y')} |")
    L.append("\n## Placement at matched quantity and the network (paired, median over buildings, 95% CI)\n")
    L.append("| Comparison | length F1 | line recall | shear distance |")
    L.append("|---|---|---|---|")
    for a, ref in (("M", "D"), ("D", "R"), ("M", "L")):
        c = lambda k: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(a, ref, k, False)[:3])  # noqa: E731
        L.append(f"| {a} − {ref} | {c('sw_f1')} | {c('line_rec')} | {c('shear_emd')} |")
    # leakage check: the GNN was trained on the StructGAN train split
    L.append("\n## Network leakage check (D − R, length F1, by original split)\n")
    for sp in ("train", "test"):
        d = [x["sw_f1"] - y["sw_f1"] for x in rows for y in rows if x["uid"] == y["uid"] and x["arm"] == "D"
             and y["arm"] == "R" and x["split"] == sp and x["sw_f1"] is not None and y["sw_f1"] is not None]
        if d:
            L.append(f"- {sp}: {len(d)} drawings, mean {np.mean(d):+.3f}, median {np.median(d):+.3f}")
    sf = [rec.get("scale_factor") for rec in recs if rec.get("scale_factor")]
    L.append(f"\nStage-2 scale calibration factor: median {np.median(sf):.2f} (range {min(sf):.2f}–{max(sf):.2f}).")
    open(os.path.join(HERE, "sg_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


STOREYS_NOTE = "Models: 4 storeys x 3.0 m, revision export defaults, EC2 C30/37."
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
