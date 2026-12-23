"""Stabilisation study on the masks of the deployed Stage-1 checkpoint.

  python stab_mo_analysis.py  ->  STABILISATION_MO.md

Sets: deployed selector = ../runs_mo (the deployed degradation sweep); variants A, B = ../runs_stab_mo_<v>
(stab_chain.py with STAB_SRC=runs_mo, STAB_OUT=runs_stab_mo_). 30 plans x 8 mild conditions, each paired with the
clean drawing of the same plan and the same selector.

1. End-to-end spread: median |change of cracked T1| [95% bootstrap CI over pairs], p90, share within +-10%.
2. B against deployed, paired per (plan, condition): improved / worse, Wilcoxon signed-rank on the absolute changes,
   median difference with a plan-cluster bootstrap 95% CI.
3. Where the spread comes from: candidate piers (Stage-4 pier grouping of the rects at least 0.125 m thick, length
   >= 1.5 m) of the clean and the degraded drawing are matched (same orientation, axis offset <= 0.30 m, overlapping
   extents, greedy by overlap). A pier is changed when it has no match or its length differs by more than 0.30 m.
   Cracked-T1 change by number of changed piers (0, 1, >= 2), for the deployed selector and for B.
"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); DEG = os.path.dirname(HERE)
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))
sys.path.insert(0, os.path.join(REPO, "stages", "stage_4")); sys.path.insert(0, REPO)
import logging; logging.disable(logging.CRITICAL)  # noqa: E702
import stage_4 as s4  # noqa: E402

MILD = ["noise15", "noise35", "blur1", "blur2", "jpeg30", "jpeg10", "half", "scan_mild"]
SETS = json.loads(os.environ.get("STAB_SETS", '{"deployed": "runs_mo", "A": "runs_stab_mo_A", "B": "runs_stab_mo_B"}'))
OUT = os.environ.get("STAB_REPORT", "STABILISATION_MO.md")
rng = np.random.default_rng(0)


def load(d):
    R = {}
    for p in sorted(os.listdir(os.path.join(DEG, d))):
        for c in ["clean"] + MILD:
            f = os.path.join(DEG, d, p, c, "record.json")
            if os.path.exists(f):
                r = json.load(open(f))
                if not r.get("error") and r.get("cr_T1"):
                    R[(p, c)] = r
    return R


def dT(R):
    return {(p, c): abs(R[(p, c)]["cr_T1"] / R[(p, "clean")]["cr_T1"] - 1) * 100
            for (p, c) in R if c != "clean" and (p, "clean") in R}


def boot_med(x):
    x = np.asarray(x, float); b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


SEL = s4.ShearWallSelector(min_len_m=1.5, gnn_prior=0.5, target_sw_ratio=0.01, selection="budget",
                           partition_max_t=0.125, cap_anchors=True)


def piers(run_dir):
    E = json.load(open(os.path.join(run_dir, "floor_enriched.json")))
    rects_all = SEL._collect(E); SEL._mark_exterior(rects_all)
    rects = [r for r in rects_all if r["t"] >= SEL.partition_max_t]
    out = []
    for g in SEL._group_runs(rects):
        if g["len"] < 1.5:
            continue
        ax = 0 if g["orient"] == "H" else 1
        lo = min(min(m["p1"][ax], m["p2"][ax]) for m in g["members"])
        hi = max(max(m["p1"][ax], m["p2"][ax]) for m in g["members"])
        out.append(dict(o=g["orient"], perp=float(g["c"][1 - ax]), lo=float(lo), hi=float(hi), L=float(g["len"])))
    return out


def n_changed(a, b, tol=0.30):
    cand = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x["o"] != y["o"] or abs(x["perp"] - y["perp"]) > tol:
                continue
            ov = min(x["hi"], y["hi"]) - max(x["lo"], y["lo"])
            if ov > 0:
                cand.append((ov, i, j))
    ua, ub, ch = set(), set(), 0
    for ov, i, j in sorted(cand, reverse=True):
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j)
        if abs(a[i]["L"] - b[j]["L"]) > tol:
            ch += 1
    return ch + (len(a) - len(ua)) + (len(b) - len(ub))


def main():
    S = {k: load(v) for k, v in SETS.items()}
    D = {k: dT(v) for k, v in S.items()}
    L = ["# Selector stabilisation on the deployed Stage-1 masks (2026-12-07)", "",
         "Masks of the deployed checkpoint (`../runs_mo`). Variants: A = no GNN in shear-wall eligibility + length-weighted run thickness + grouping gap "
         "0.30 m / align 0.20 m; B = A + selection by consensus over 32 jittered copies. `stab_mo_analysis.py`.", "",
         "## End-to-end spread (30 plans × 8 mild conditions, paired with the clean drawing)", "",
         "| Selector | pairs | median abs. change of cracked T1 [95% CI] | p90 | pairs within ±10% |", "|---|---|---|---|---|"]
    for k, d in D.items():
        v = np.array(list(d.values())); m, lo, hi = boot_med(v)
        L.append(f"| {k} | {len(v)} | {m:.1f}% [{lo:.1f}, {hi:.1f}] | {np.percentile(v, 90):.1f}% | {np.mean(v <= 10):.0%} |")
    plans = sorted({p for p, _ in D["deployed"]})
    for VAR in [k for k in D if k != "deployed"]:
        keys = sorted(set(D["deployed"]) & set(D[VAR]))
        a = np.array([D["deployed"][k] for k in keys]); b = np.array([D[VAR][k] for k in keys]); diff = b - a
        idx = {p: [i for i, k in enumerate(keys) if k[0] == p] for p in plans}
        bs, bm = [], []
        for _ in range(2000):
            pick = rng.choice(plans, len(plans)); ii = np.concatenate([idx[p] for p in pick])
            bs.append(np.median(diff[ii])); bm.append(np.median(b[ii]) - np.median(a[ii]))
        w = wilcoxon(b, a)
        L += ["", f"## {VAR} against the deployed selector, paired", "",
              f"- Pairs: {len(keys)}; {VAR} better on {int(np.sum(diff < 0))}, worse on {int(np.sum(diff > 0))}, equal on "
              f"{int(np.sum(diff == 0))}.",
              f"- Wilcoxon signed-rank p = {w.pvalue:.3f}.",
              f"- Difference of the medians ({VAR} − deployed) {np.median(b) - np.median(a):+.1f} pp, plan-cluster bootstrap 95% CI "
              f"[{np.percentile(bm, 2.5):+.1f}, {np.percentile(bm, 97.5):+.1f}].",
              f"- Median of the paired differences {np.median(diff):+.1f} pp, plan-cluster bootstrap 95% CI "
              f"[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]."]
    keys = sorted(set(D["deployed"]) & set(D["B"]))
    L += ["", "## Clean drawings: variants against the deployed selector", ""]
    # clean drawings: variants against deployed
    for k in ("A", "B"):
        rel = [S[k][(p, "clean")]["cr_T1"] / S["deployed"][(p, "clean")]["cr_T1"] * 100 - 100 for p in plans
               if (p, "clean") in S[k] and (p, "clean") in S["deployed"]]
        L.append(f"- Clean drawings, {k} against deployed, cracked T1 per plan: median {np.median(rel):+.1f}% "
                 f"(IQR {np.percentile(rel, 25):+.1f} to {np.percentile(rel, 75):+.1f}).")
    # pier changes
    P = {}
    for p in plans:
        base = piers(os.path.join(DEG, SETS["deployed"], p, "clean"))
        for c in MILD:
            rd = os.path.join(DEG, SETS["deployed"], p, c)
            if os.path.exists(os.path.join(rd, "floor_enriched.json")):
                P[(p, c)] = n_changed(base, piers(rd))
    nc = np.array([P[k] for k in keys if k in P])
    L += ["", "## Where the spread comes from", "",
          f"Changed candidate piers per pair (≥ 1.5 m, not partitions; appear, vanish or change length by > 0.30 m): "
          f"median {np.median(nc):.0f} (IQR {np.percentile(nc, 25):.0f}–{np.percentile(nc, 75):.0f}); "
          f"{int(np.sum(nc == 0))} of {len(nc)} pairs have none.", "",
          "| Changed piers | pairs | deployed: median abs. change of cracked T1 | B: median abs. change |", "|---|---|---|---|"]
    for lab, f in (("0", lambda n: n == 0), ("1", lambda n: n == 1), ("≥ 2", lambda n: n >= 2)):
        ks = [k for k in keys if k in P and f(P[k])]
        if ks:
            L.append(f"| {lab} | {len(ks)} | {np.median([D['deployed'][k] for k in ks]):.1f}% | "
                     f"{np.median([D['B'][k] for k in ks]):.1f}% |")
    open(os.path.join(HERE, OUT), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
