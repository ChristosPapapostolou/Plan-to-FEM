"""FINAL RUNS (2026-12-05): joined with msd_full_true_{new,published}_final. Summary of tors_corpus.py joined with the solved true-scale MSD runs (torsion ratio with accidental eccentricity).
  python tors_corpus_summary.py   ->  torsion/TORSION_CLASSIFICATION.md (tables) and corpus_torsion.csv
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
RUNS = {"new": os.path.join(EXP, "ws_b", "msd_full_true_new_final"), "pub": os.path.join(EXP, "ws_b", "msd_full_true_published_final")}
NAME = {"new": "new system", "pub": "published system"}
BINS = [(0, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 99)]


def auc(score, pos):
    """P(score of a plan with torsion > 1.5 < score of a plan without); ties count half."""
    score = np.asarray(score, float); pos = np.asarray(pos, bool); n = np.sort(score[~pos])
    if not pos.any() or not len(n):
        return float("nan")
    return float(np.mean([(len(n) - np.searchsorted(n, x, "right") + 0.5 * (np.searchsorted(n, x, "right")
                                                                          - np.searchsorted(n, x, "left"))) / len(n)
                          for x in score[pos]]))


def load(arm):
    out = {}
    for f in os.listdir(os.path.join(HERE, "corpus")):
        if not f.startswith(arm + "_"):
            continue
        c = json.load(open(os.path.join(HERE, "corpus", f)))
        rp = os.path.join(RUNS[arm], f"{c['id']}.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp))
        if c.get("error") or c.get("r_over_ls") is None or r.get("error") or r.get("torsion_ratio_X_acc") is None:
            continue
        c["tor_acc"] = max(r["torsion_ratio_X_acc"], r["torsion_ratio_Y_acc"])
        c["tor"] = max(r["torsion_ratio_X"], r["torsion_ratio_Y"])
        c["ecc_check"] = r.get("checks", {}).get("eccentricity")
        out[c["id"]] = c
    return out


def main():
    L = ["# Torsional classification, MSD true scale (EN 1998-1 4.2.3.2(6), 5.2.2.1(6))", "",
         "r = min(r_x, r_y), torsional radius of the storey-1 shear walls at pier level about the stiffness "
         "centre, pier stiffness shear-flexible over the building height (cantilever, G = 0.4E, kappa = 1.2); l_s = polar radius of gyration of the slab (uniform mass). Flexible: r < l_s. Torsionally regular: "
         "r >= l_s and e_0 <= 0.30 r in both directions. Torsion ratio: max/mean storey-1 edge displacement, "
         "revision check with accidental eccentricity ±0.05 L (`etabs/sanity.torsion_classification`, "
         "`ws_e/torsion/tors_corpus.py`).", ""]
    D = {a: load(a) for a in RUNS}
    rows = []
    L += ["| system | plans | r / l_s median (10–90%) | torsionally flexible | torsionally regular | "
          "torsion > 1.5 (acc. ecc.) |", "|---|---|---|---|---|---|"]
    for a, d in D.items():
        v = np.array([c["r_over_ls"] for c in d.values()]); fl = np.array([c["flexible"] for c in d.values()])
        rg = np.array([c["regular"] for c in d.values()]); t = np.array([c["tor_acc"] for c in d.values()])
        L.append(f"| {NAME[a]} | {len(d)} | {np.median(v):.2f} ({np.percentile(v, 10):.2f}–{np.percentile(v, 90):.2f}) | "
                 f"{fl.sum()} ({fl.mean():.0%}) | {rg.sum()} ({rg.mean():.0%}) | {(t > 1.5).sum()} ({(t > 1.5).mean():.0%}) |")
        rows += [dict(arm=a, **{k: c.get(k) for k in ("id", "r_over_ls", "r_over_ls_flex", "r_x_m", "r_y_m", "l_s_m", "e0x_m", "e0y_m",
                                                     "flexible", "regular", "tor", "tor_acc", "ecc_check")},
                      footprint_ok=(c.get("footprint") or {}).get("ok")) for c in d.values()]
    for a, d in D.items():
        v = np.array([c["r_over_ls"] for c in d.values()]); t = np.array([c["tor_acc"] for c in d.values()])
        L += ["", f"**{NAME[a]}: torsion ratio by r / l_s**", "",
              "| r / l_s | plans | torsion > 1.5 (acc. ecc.) | median torsion ratio |", "|---|---|---|---|"]
        for lo, hi in BINS:
            m = (v >= lo) & (v < hi)
            lab = f"< {hi}" if lo == 0 else f"≥ {lo}" if hi > 10 else f"{lo}–{hi}"
            if m.any():
                L.append(f"| {lab} | {m.sum()} | {(t[m] > 1.5).mean():.0%} | {np.median(t[m]):.2f} |")
        fl = v < 1
        tp = int(((t > 1.5) & fl).sum()); P = int((t > 1.5).sum())
        vf = np.array([c.get("r_over_ls_flex", np.nan) for c in d.values()], float)
        L += ["", f"- AUC of r / l_s for torsion > 1.5: {auc(v, t > 1.5):.3f} (flexural t L^3 stiffness: "
                  f"{auc(vf, t > 1.5):.3f}; flexible by it {np.mean(vf < 1):.0%}, "
                  f"of plans at or below 1.5 {np.mean(vf[t <= 1.5] < 1):.0%})."]
        L += ["", f"- Of the {P} plans with torsion > 1.5, {tp} ({tp / max(P, 1):.0%}) are flagged flexible; "
                  f"{int(((t <= 1.5) & fl).sum())} of {int((t <= 1.5).sum())} plans at or below 1.5 are flagged "
                  f"({((t <= 1.5) & fl).sum() / max((t <= 1.5).sum(), 1):.0%})."]
        rg = np.array([c["regular"] for c in d.values()]); ef = np.array([c["ecc_check"] != "pass" for c in d.values()])
        L += [f"- Torsionally regular plans with torsion > 1.5: {int((rg & (t > 1.5)).sum())} of {int(rg.sum())} "
              f"({(t[rg] > 1.5).mean():.0%}).",
              f"- For comparison, the heuristic eccentricity check (warn or fail) catches {ef[t > 1.5].mean():.0%} of the plans "
              f"with torsion > 1.5 and flags {ef[t <= 1.5].mean():.0%} of those at or below 1.5."]
        ep = [c for c in d.values() if c["ecc_check"] == "pass" and c["tor_acc"] > 1.5]
        if ep:
            L.append(f"- Plans that pass the eccentricity check but exceed 1.5: {len(ep)}; flagged flexible: "
                     f"{sum(c['flexible'] for c in ep)} ({np.mean([c['flexible'] for c in ep]):.0%}).")
        if a == "new":
            for ok, lab in ((True, "footprint slab"), (False, "hull fallback")):
                s = [c for c in d.values() if bool((c.get("footprint") or {}).get("ok")) == ok]
                if s:
                    L.append(f"- {lab}: {len(s)} plans, flexible {np.mean([c['flexible'] for c in s]):.0%}, "
                             f"torsion > 1.5 {np.mean([c['tor_acc'] > 1.5 for c in s]):.0%}.")
    both = sorted(set(D["new"]) & set(D["pub"]))
    if both:
        fn = np.array([D["new"][i]["flexible"] for i in both]); fp = np.array([D["pub"][i]["flexible"] for i in both])
        L += ["", f"Paired ({len(both)} plans): flexible in both {int((fn & fp).sum())}, new only {int((fn & ~fp).sum())}, "
                  f"published only {int((~fn & fp).sum())}, neither {int((~fn & ~fp).sum())}."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(HERE, "TORSION_CLASSIFICATION_final.md"), "w", encoding="utf-8").write(txt)
    with open(os.path.join(HERE, "corpus_torsion_final.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
