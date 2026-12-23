"""Structural measures, eccentricity check and eccentricity before/after selection, from m4_corpus.py (MSD), m4_p10.py (P01-P10), the final MSD runs
(ws_b/msd_full_true_*_final) and the final torsional classification (ws_e/torsion/corpus_torsion_final.csv).

  python m4_summary.py  -> m4_summary.md, m4_corpus.csv
"""
import csv, glob, json, os
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
FINAL = {"new": os.path.join(EXP, "ws_b", "msd_full_true_new_final"),
         "pub": os.path.join(EXP, "ws_b", "msd_full_true_published_final")}
NAME = {"pub": "published", "new": "new"}
SC = {"pass": 1.0, "warn": 0.5, "fail": 0.0}
rng = np.random.default_rng(0)


def auc(score, label):
    s = np.asarray(score, float); y = np.asarray(label, bool)
    if y.all() or not y.any():
        return float("nan")
    r = s.argsort().argsort() + 1.0
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)       # mid-ranks for ties
    csum = np.cumsum(cnt); r = (csum - (cnt - 1) / 2.0)[inv]
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def q(x, f="{:.3f}"):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return "–"
    return f"{f.format(np.median(x))} ({f.format(np.percentile(x, 25))}–{f.format(np.percentile(x, 75))})"


def pct(n, d):
    return f"{n} ({100 * n / d:.0f}%)" if d else "–"


def main():
    R = {"new": {}, "pub": {}}
    for f in glob.glob(os.path.join(HERE, "corpus", "*.json")):
        r = json.load(open(f)); R[r["arm"]][r["id"]] = r
    F = {a: {} for a in R}
    for a in R:
        for i in R[a]:
            p = os.path.join(FINAL[a], f"{i}.json")
            if os.path.exists(p):
                F[a][i] = json.load(open(p))
    T = {"new": {}, "pub": {}}
    for row in csv.DictReader(open(os.path.join(EXP, "ws_e", "torsion", "corpus_torsion_final.csv"))):
        T[row["arm"]][int(row["id"])] = row
    P = json.load(open(os.path.join(HERE, "p10_gtmo.json")))

    L = ["# Structural measures, the shear-flexible eccentricity check, eccentricity before "
         "and after selection", "",
         "`m4_corpus.py` (MSD, both systems, true scale, 4 storeys; stored final layouts, no solve), `m4_p10.py` "
         "(P01–P10 final runs, 3 storeys), `m4_summary.py`. Median (IQR) unless noted.", ""]

    # ---------------------------------------------------------------- validation
    L += ["## Validation", ""]
    for a in ("pub", "new"):
        rs = list(R[a].values())
        err = sum(1 for r in rs if r.get("sel_error") or r.get("chk_error"))
        m = sum(1 for r in rs if r.get("match")); rep = sum(1 for r in rs if r.get("chk_flexural") == r.get("final_ecc_status"))
        L.append(f"- {NAME[a]}: {len(rs)} plans; errors {err}; selector re-run reproduces the stored selection on {m}; "
                 f"flexural check reproduces the final verdict on {rep}.")
    L.append(f"- P01–P10: {len(P)} runs; selection reproduced on {sum(r['match'] for r in P)}; final verdict reproduced on "
             f"{sum(r['chk_flexural'] == r['final_ecc_status'] for r in P)}.")

    # ---------------------------------------------------------------- M4 (3)
    L += ["", "## Eccentricity check with shear-flexible pier stiffness", "",
          "Same 10% / 20% triage bands, same reference (slab bounding-box centre); only the pier stiffness changes: "
          "flexural t L³ (final runs) → cantilever over the building height with shear deformation, "
          "k = [H³/3EI + κH/GA]⁻¹ (G = 0.4E, κ = 1.2).", "",
          "| | published, t L³ | published, shear-flexible | new, t L³ | new, shear-flexible |", "|---|---|---|---|---|"]
    stat = {}
    for a in ("pub", "new"):
        rs = [r for r in R[a].values() if r.get("chk_flexural") and r.get("chk_shear")]
        stat[a] = rs
    rows = [("pass / warn / fail", lambda rs, k: " / ".join(str(sum(r[k] == s for r in rs)) for s in ("pass", "warn", "fail")))]
    for lab, fn in rows:
        L.append(f"| {lab} | " + " | ".join(fn(stat[a], k) for a in ("pub", "new") for k in ("chk_flexural", "chk_shear")) + " |")
    worst = lambda v: max(v.values()) if v else None  # noqa: E731
    L.append("| worst-direction eccentricity, median (IQR) | " + " | ".join(
        q([worst(r[f"{k}_value"] or {}) for r in stat[a]]) for a in ("pub", "new") for k in ("chk_flexural", "chk_shear")) + " |")
    for a in ("pub", "new"):
        rs = stat[a]
        ch = Counter((r["chk_flexural"], r["chk_shear"]) for r in rs if r["chk_flexural"] != r["chk_shear"])
        n_ch = sum(ch.values())
        sc_f = np.array([r["final_score"] for r in rs if r.get("final_score") is not None])
        sc_s = np.array([r["final_score"] + (SC[r["chk_shear"]] - SC[r["chk_flexural"]]) / 6 for r in rs
                         if r.get("final_score") is not None])
        L.append("")
        L.append(f"- **{NAME[a]}**: verdict changes on {pct(n_ch, len(rs))}: " +
                 ", ".join(f"{x}→{y} {n}" for (x, y), n in ch.most_common()) +
                 f". Mean coherence score {sc_f.mean():.3f} → {sc_s.mean():.3f}.")
        stat[a + "_score"] = {r["id"]: r["final_score"] + (SC[r["chk_shear"]] - SC[r["chk_flexural"]]) / 6 for r in rs
                              if r.get("final_score") is not None}
        stat[a + "_score_f"] = {r["id"]: r["final_score"] for r in rs if r.get("final_score") is not None}
    common = sorted(set(stat["new_score"]) & set(stat["pub_score"]))
    for lab, key in (("t L³ (final runs)", "_score_f"), ("shear-flexible", "_score")):
        d = np.array([stat["new" + key][i] - stat["pub" + key][i] for i in common])
        L.append(f"- New vs published, {lab}: mean score {np.mean([stat['new' + key][i] for i in common]):.3f} vs "
                 f"{np.mean([stat['pub' + key][i] for i in common]):.3f}; new higher on {(d > 1e-9).sum()}, lower on "
                 f"{(d < -1e-9).sum()} of {len(common)}.")
    L += ["", "Does the check point at torsionally sensitive layouts? Solved torsion ratio with accidental "
          "eccentricity (final runs) > 1.5 as the label:", "",
          "| | published, t L³ | published, shear-flexible | new, t L³ | new, shear-flexible |", "|---|---|---|---|---|"]
    line_auc, line_flag, line_rate = [], [], []
    for a in ("pub", "new"):
        rs = [r for r in stat[a] if r.get("torsion_acc")]
        y = np.array([r["torsion_acc"] > 1.5 for r in rs])
        for k in ("chk_flexural", "chk_shear"):
            v = np.array([worst(r[f"{k}_value"] or {}) or 0.0 for r in rs])
            flag = np.array([r[k] != "pass" for r in rs])
            line_auc.append(f"{auc(v, y):.3f}")
            line_flag.append(f"{flag[y].mean() * 100:.0f}% / {flag[~y].mean() * 100:.0f}%")
            line_rate.append(f"{y[flag].mean() * 100:.0f}% / {y[~flag].mean() * 100:.0f}%")
    L.append("| AUC of the eccentricity value | " + " | ".join(line_auc) + " |")
    L.append("| warn or fail: share of plans > 1.5 / ≤ 1.5 | " + " | ".join(line_flag) + " |")
    L.append("| plans > 1.5 among warned or failed / among passed | " + " | ".join(line_rate) + " |")
    L.append(f"| (r / l_s classification, for reference: AUC) | {auc([-float(T['pub'][r['id']]['r_over_ls'] or 9) for r in stat['pub'] if r.get('torsion_acc') and r['id'] in T['pub']], [r['torsion_acc'] > 1.5 for r in stat['pub'] if r.get('torsion_acc') and r['id'] in T['pub']]):.3f} | | "
             f"{auc([-float(T['new'][r['id']]['r_over_ls'] or 9) for r in stat['new'] if r.get('torsion_acc') and r['id'] in T['new']], [r['torsion_acc'] > 1.5 for r in stat['new'] if r.get('torsion_acc') and r['id'] in T['new']]):.3f} | |")
    pv = Counter((r["chk_flexural"], r["chk_shear"]) for r in P)
    L += ["", f"- P01–P10 (20 runs): verdict changes on {sum(n for (x, y), n in pv.items() if x != y)}: " +
          (", ".join(f"{r['code']} {r['arm']} {r['chk_flexural']}→{r['chk_shear']}" for r in P
                     if r["chk_flexural"] != r["chk_shear"]) or "none") + "."]

    # ---------------------------------------------------------------- eccentricity before and after selection
    L += ["", "## Eccentricity before and after selection", "",
          "Stiffness eccentricity of the selector (worst direction, fraction of the plan dimension, about the wall "
          "bounding-box centre), at three points: **all candidates** (every non-partition pier that is a wall, "
          "l > 4 b_w), **after the budget** (selection before balancing) and **after balancing** (final). "
          "Structural thickness as exported.", ""]
    for kind, lab in (("flex", "flexural t L³ (what the selector balances)"), ("shear", "shear-flexible (the revision check)")):
        L += [f"**{lab}**", "", "| | all candidates | after the budget | after balancing |", "|---|---|---|---|"]
        for a, rs in (("published (MSD)", list(R["pub"].values())), ("new (MSD)", list(R["new"].values())),
                      ("P01–P10, annotated walls", [r for r in P if r["arm"] == "gt"]),
                      ("P01–P10, from the image", [r for r in P if r["arm"] == "image"])):
            cells = []
            for st in ("cand", "pre", "post"):
                v = [r.get(f"ecc_{st}_{kind}") for r in rs if r.get(f"ecc_{st}_{kind}") is not None]
                v = np.array(v)
                cells.append(f"{q(v)}; > 10%: {(v > 0.10).mean() * 100:.0f}%, > 20%: {(v > 0.20).mean() * 100:.0f}%"
                             if len(v) else "–")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")
    for a in ("pub", "new"):
        rs = [r for r in R[a].values() if r.get("n_pre") is not None]
        nb = np.array([r["n_post"] - r["n_pre"] for r in rs])
        L.append(f"- {NAME[a]}: balancing adds piers on {pct(int((nb > 0).sum()), len(rs))} plans "
                 f"(median {np.median(nb[nb > 0]) if (nb > 0).any() else 0:.0f} when it does); "
                 f"candidates per plan {q([r['n_cand'] for r in rs], '{:.0f}')}, selected {q([r['n_post'] for r in rs], '{:.0f}')}.")

    # ---------------------------------------------------------------- M4 (2)
    L += ["", "## Structural evaluation", "",
          "MSD: full corpus, true scale, 4 storeys × 3.0 m, final runs. P01–P10: final runs, 3 storeys × 3.0 m. "
          "Shear-wall area ratio = Σ t L of the storey-1 shear-wall panels per direction over the actual slab area. "
          "Gravity share = share of the base vertical reaction carried by walls (the rest by columns). Drift under "
          "the ELF load case of the check, cracked 0.5.", "",
          "| Median (IQR) | MSD published | MSD new | P01–P10 annotated walls | P01–P10 from the image |",
          "|---|---|---|---|---|"]

    def colvals(fn):
        out = []
        for a in ("pub", "new"):
            out.append([fn(F[a].get(i), R[a][i], T[a].get(i)) for i in R[a]])
        for arm in ("gt", "image"):
            out.append([fn(r, r, r.get("torsion_class")) for r in P if r["arm"] == arm])
        return out

    def g(d, k):
        return None if d is None else d.get(k)

    def tor(f, _r, _t):
        if f is None or f.get("torsion_ratio_X_acc") is None:
            return None
        return max(f["torsion_ratio_X_acc"], f["torsion_ratio_Y_acc"])

    def rls(_f, _r, t):
        if not t:
            return None
        v = t.get("r_over_ls")
        return None if v in (None, "") else float(v)

    metrics = [
        ("Storey-1 columns per 100 m²", lambda f, r, t: None if f is None or not f.get("area_m2") else
         100 * f["n_cols"] / f["area_m2"], "{:.1f}"),
        ("Nearest-neighbour column spacing (m)", lambda f, r, t: g(f, "nn_spacing"), "{:.2f}"),
        ("Floor area per column (m²)", lambda f, r, t: g(f, "area_per_col"), "{:.1f}"),
        ("Gravity share, walls (solver)", lambda f, r, t: g(f, "wall_share_gravity"), "{:.2f}"),
        ("Gravity share, columns (solver)", lambda f, r, t: None if g(f, "wall_share_gravity") is None else
         1 - f["wall_share_gravity"], "{:.2f}"),
        ("Shear-wall area ratio X (%)", lambda f, r, t: None if r.get("sw_ratio_x") is None else 100 * r["sw_ratio_x"], "{:.2f}"),
        ("Shear-wall area ratio Y (%)", lambda f, r, t: None if r.get("sw_ratio_y") is None else 100 * r["sw_ratio_y"], "{:.2f}"),
        ("Concrete (m³/m²)", lambda f, r, t: g(f, "conc_m3_per_m2"), "{:.3f}"),
        ("T1 gross (s)", lambda f, r, t: g(f, "T1"), "{:.3f}"),
        ("T1 cracked 0.5 (s)", lambda f, r, t: g(f, "cr_T1"), "{:.3f}"),
        ("EC8 Ct estimate (s)", lambda f, r, t: g(f, "EC8_T1_walls"), "{:.3f}"),
        ("Cracked roof drift, max X/Y (‰)", lambda f, r, t: None if g(f, "cr_roof_drift_X") is None else
         1000 * max(f["cr_roof_drift_X"], f["cr_roof_drift_Y"]), "{:.2f}"),
        ("Torsion ratio, ±0.05 L (max X/Y)", tor, "{:.2f}"),
        ("Torsional radius / radius of gyration, r / l_s", rls, "{:.2f}"),
    ]
    for lab, fn, fmt in metrics:
        L.append(f"| {lab} | " + " | ".join(q(v, fmt) for v in colvals(fn)) + " |")
    # shares
    cv = colvals(tor)
    L.append("| Plans with torsion ratio > 1.5 | " + " | ".join(
        pct(sum(1 for x in v if x is not None and x > 1.5), sum(1 for x in v if x is not None)) for v in cv) + " |")
    cv = colvals(rls)
    L.append("| Torsionally flexible, r < l_s | " + " | ".join(
        pct(sum(1 for x in v if x is not None and x < 1.0), sum(1 for x in v if x is not None)) for v in cv) + " |")
    cv = colvals(lambda f, r, t: None if g(f, "cr_T1") is None or not g(f, "EC8_T1_walls") else f["cr_T1"] > f["EC8_T1_walls"])
    L.append("| Cracked T1 above the EC8 Ct estimate | " + " | ".join(
        pct(sum(1 for x in v if x), sum(1 for x in v if x is not None)) for v in cv) + " |")

    open(os.path.join(HERE, "m4_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    keys = ["arm", "id", "match", "chk_flexural", "chk_shear", "final_ecc_status", "final_score", "torsion_acc",
            "ecc_cand_flex", "ecc_pre_flex", "ecc_post_flex", "ecc_cand_shear", "ecc_pre_shear", "ecc_post_shear",
            "n_cand", "n_pre", "n_post", "slab_area_m2", "sw_ratio_x", "sw_ratio_y", "sel_error", "chk_error"]
    with open(os.path.join(HERE, "m4_corpus.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for a in ("pub", "new"):
            w.writerows(R[a][i] for i in sorted(R[a]))
    print("\n".join(L))


if __name__ == "__main__":
    main()
