"""
Report: metrics from the grouped cross-validation runs of `wsd_cv.py`
=========================================================================
For every arm and seed the out-of-fold predictions of the five folds are pooled (each drawing is scored
by the one model that never saw its building), then:

  edge task   AUC, AP (with the prevalence it must beat), IoU / F1 / precision / recall at the threshold
              chosen on each fold's inner validation set, ECE before and after temperature scaling
  column task node AP (with prevalence) and layout precision / recall / F1 (NMS 0.6 m, match 0.5 m) against
              the coarse-grid rule columns; on the synthetic test set against the designed columns

Learned arms: mean +- sd over seeds. Paired differences against gnn_multi: bootstrap over building groups
(2,000 resamples, the same resample for every seed, differences averaged over seeds), 95% percentile CI.

Usage:
  python train/wsd_report.py --data <out>/wsd_data.pkl --out <out>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from models.gnn_ep import match_points  # noqa: E402

MATCH_M = 0.50
N_BOOT = 2000


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def _ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def _bin(y, b):
    tp = float((b & (y == 1)).sum())
    fp = float((b & (y == 0)).sum())
    fn = float((~b & (y == 1)).sum())
    return dict(iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1), p=tp / max(tp + fp, 1),
                r=tp / max(tp + fn, 1))


def _layout(samples, cols):
    tp = fp = fn = 0
    for s in samples:
        a, b, c = match_points(cols[s["uid"]], s["col_label_xy"], tol=MATCH_M)
        tp, fp, fn = tp + a, fp + b, fn + c
    return dict(p=tp / max(tp + fp, 1), r=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                n_pred=tp + fp, n_label=tp + fn)


def edge_y(s):
    return (s["sw_labels"][s["psw_mask"]].sum(1) > 0).astype(int)


# =============================================================================
# Loading
# =============================================================================

def load_runs(out):
    runs = {}
    for p in glob.glob(os.path.join(out, "runs", "*", "f*_s*.pkl")):
        with open(p, "rb") as f:
            r = pickle.load(f)
        runs.setdefault(r["arm"], {}).setdefault(r["seed"], {})[r["fold"]] = r
    rules = None
    rp = os.path.join(out, "runs", "rules", "all.pkl")
    if os.path.exists(rp):
        with open(rp, "rb") as f:
            rules = pickle.load(f)["pred"]
    return runs, rules


def oof(arm_runs, sgan, key):
    """Out-of-fold dict uid -> value (StructGAN) for one seed; None if any fold is missing."""
    d = {}
    for r in arm_runs.values():
        for s in sgan:
            if s["uid"] in r["pred"] and key in r["pred"][s["uid"]]:
                d[s["uid"]] = r["pred"][s["uid"]][key]
    return d if len(d) == len(sgan) else None


def edge_binary_oof(arm_runs, sgan, key="edge"):
    """0/1 decisions using each fold's own validation threshold."""
    d = {}
    for r in arm_runs.values():
        t = r.get("edge_thr", 0.5)
        for s in sgan:
            if s["uid"] in r["pred"] and key in r["pred"][s["uid"]]:
                d[s["uid"]] = r["pred"][s["uid"]][key] >= t
    return d if len(d) == len(sgan) else None


def temp_scaled_oof(arm_runs, sgan, key="edge_logit", tkey="edge_T"):
    d = {}
    for r in arm_runs.values():
        T = r.get(tkey, 1.0)
        for s in sgan:
            if s["uid"] in r["pred"] and key in r["pred"][s["uid"]]:
                d[s["uid"]] = 1 / (1 + np.exp(-r["pred"][s["uid"]][key] / T))
    return d if len(d) == len(sgan) else None


# =============================================================================
# Per-seed metrics
# =============================================================================

def seed_metrics(arm, seed_runs, sgan, syn_test):
    m = {}
    e = oof(seed_runs, sgan, "edge")
    if e is not None:
        y = np.concatenate([edge_y(s) for s in sgan])
        p = np.concatenate([e[s["uid"]] for s in sgan])
        b = np.concatenate([edge_binary_oof(seed_runs, sgan)[s["uid"]] for s in sgan])
        m.update(edge_auc=_auc(y, p), edge_ap=_ap(y, p), edge_prev=float(y.mean()), edge_ece=_ece(y, p),
                 **{f"edge_{k}": v for k, v in _bin(y, b).items()})
        ts = temp_scaled_oof(seed_runs, sgan)
        if ts is not None:
            m["edge_ece_T"] = _ece(y, np.concatenate([ts[s["uid"]] for s in sgan]))
    n = oof(seed_runs, sgan, "node")
    if n is not None:
        y = np.concatenate([s["col_labels"] for s in sgan]).astype(int)
        p = np.concatenate([n[s["uid"]] for s in sgan])
        m.update(node_ap=_ap(y, p), node_prev=float(y.mean()), node_ece=_ece(y, p))
        ts = temp_scaled_oof(seed_runs, sgan, "node_logit", "node_T")
        if ts is not None:
            m["node_ece_T"] = _ece(y, np.concatenate([ts[s["uid"]] for s in sgan]))
    c = oof(seed_runs, sgan, "cols")
    if c is not None:
        m.update({f"layout_{k}": v for k, v in _layout(sgan, c).items()})
    if arm == "gnn_multi":
        sel = oof(seed_runs, sgan, "sel_gnn")
        if sel is not None:
            y = np.concatenate([edge_y(s) for s in sgan])
            b = np.concatenate([sel[s["uid"]] for s in sgan]).astype(bool)
            m.update({f"selgnn_{k}": v for k, v in _bin(y, b).items()})
        h = oof(seed_runs, sgan, "hybrid_cols")
        if h is not None:
            m.update({f"hybrid_{k}": v for k, v in _layout(sgan, h).items()})
    # synthetic test: every fold model scores it; average the per-model metrics
    syn = {}
    for r in seed_runs.values():
        if not all(s["uid"] in r["pred"] for s in syn_test):
            continue
        q = {}
        y = np.concatenate([edge_y(s) for s in syn_test])
        p = np.concatenate([r["pred"][s["uid"]]["edge"] for s in syn_test])
        q.update(syn_edge_ap=_ap(y, p), syn_edge_auc=_auc(y, p))
        if "node" in r["pred"][syn_test[0]["uid"]]:
            yn = np.concatenate([s["col_labels"] for s in syn_test]).astype(int)
            q["syn_node_ap"] = _ap(yn, np.concatenate([r["pred"][s["uid"]]["node"] for s in syn_test]))
            q.update({f"syn_layout_{k}": v for k, v in
                      _layout(syn_test, {s["uid"]: r["pred"][s["uid"]]["cols"] for s in syn_test}).items()})
        for k, v in q.items():
            syn.setdefault(k, []).append(v)
    m.update({k: float(np.nanmean(v)) for k, v in syn.items()})
    return m


def rules_metrics(rules, sgan, syn_test):
    y = np.concatenate([edge_y(s) for s in sgan])
    m = {"all_pos": dict(edge_auc=0.5, edge_ap=float(y.mean()), edge_prev=float(y.mean()),
                         **{f"edge_{k}": v for k, v in _bin(y, np.ones_like(y, bool)).items()})}
    yn = np.concatenate([s["col_labels"] for s in sgan]).astype(int)
    m["all_pos"].update(node_ap=float(yn.mean()), node_prev=float(yn.mean()))
    b = np.concatenate([rules[s["uid"]]["rules_sel"] for s in sgan]).astype(bool)
    m["rules_sel"] = dict(edge_ap=_ap(y, b.astype(float)), edge_auc=_auc(y, b.astype(float)),
                          **{f"edge_{k}": v for k, v in _bin(y, b).items()})
    m["rules_pred"] = {f"layout_{k}": v for k, v in
                       _layout(sgan, {s["uid"]: rules[s["uid"]]["rules_pred_cols"] for s in sgan}).items()}
    ys = np.concatenate([edge_y(s) for s in syn_test])
    bs = np.concatenate([rules[s["uid"]]["rules_sel"] for s in syn_test]).astype(bool)
    m["rules_sel"].update(syn_edge_ap=_ap(ys, bs.astype(float)))
    m["rules_pred"].update({f"syn_layout_{k}": v for k, v in
                            _layout(syn_test, {s["uid"]: rules[s["uid"]]["rules_pred_cols"] for s in syn_test}).items()})
    m["rules_gt"] = {f"syn_layout_{k}": v for k, v in
                     _layout(syn_test, {s["uid"]: rules[s["uid"]]["rules_gt_cols"] for s in syn_test}).items()}
    return m


# =============================================================================
# Paired bootstrap over buildings
# =============================================================================

def paired_bootstrap(runs, rules, sgan, ref="gnn_multi", seed=0):
    rng = np.random.default_rng(seed)
    blds = sorted({s["building"] for s in sgan})
    by_b = {b: [s for s in sgan if s["building"] == b] for b in blds}
    draws = [rng.choice(len(blds), len(blds), replace=True) for _ in range(N_BOOT)]

    def per_sample(arm, sd_runs, kind):
        """uid -> (y, score) arrays for the edge task, or uid -> cols for the layout task."""
        if arm == "rules_sel":
            return {s["uid"]: rules[s["uid"]]["rules_sel"].astype(float) for s in sgan}
        if arm == "all_pos":
            return {s["uid"]: np.ones(int(s["psw_mask"].sum())) for s in sgan}
        if arm == "rules_pred":
            return {s["uid"]: rules[s["uid"]]["rules_pred_cols"] for s in sgan}
        if kind == "edge_bin":
            return edge_binary_oof(sd_runs, sgan)
        return oof(sd_runs, sgan, {"edge": "edge", "layout": "cols", "hybrid": "hybrid_cols"}[kind])

    def stat(kind, vals, idx):
        ss = [s for i in idx for s in by_b[blds[i]]]
        if kind in ("edge", "edge_bin"):
            y = np.concatenate([edge_y(s) for s in ss])
            p = np.concatenate([np.asarray(vals[s["uid"]], float) for s in ss])
            return _ap(y, p) if kind == "edge" else _bin(y, p > 0.5)["iou"]
        tp = fp = fn = 0
        for s in ss:
            a, b, c = match_points(vals[s["uid"]], s["col_label_xy"], tol=MATCH_M)
            tp, fp, fn = tp + a, fp + b, fn + c
        return 2 * tp / max(2 * tp + fp + fn, 1)

    comps = [("edge", "edge AP", ["all_pos", "rules_sel", "lr", "gbm", "gnn_ep", "gnn_edge", "gnn_metric"]),
             ("edge_bin", "edge IoU", ["all_pos", "rules_sel", "lr", "gbm", "gnn_ep", "gnn_edge", "gnn_metric"]),
             ("layout", "layout F1", ["rules_pred", "lr", "gbm", "gnn_metric"])]
    seeds = sorted(runs.get(ref, {}))
    out = []
    for kind, label, others in comps:
        ref_vals = [per_sample(ref, runs[ref][s], kind) for s in seeds]
        if any(v is None for v in ref_vals):
            continue
        for o in others:
            if o not in ("all_pos", "rules_sel", "rules_pred") and o not in runs:
                continue
            o_seeds = seeds if o not in ("all_pos", "rules_sel", "rules_pred") else [None]
            o_vals = [per_sample(o, runs[o].get(s) if s is not None else None, kind) for s in o_seeds]
            if any(v is None for v in o_vals):
                continue
            if kind == "edge_bin" and o == "rules_sel":
                o_vals = [{u: v for u, v in o_vals[0].items()}]
            full = np.mean([stat(kind, rv, range(len(blds))) for rv in ref_vals]) - \
                np.mean([stat(kind, ov, range(len(blds))) for ov in o_vals])
            diffs = []
            for idx in draws:
                diffs.append(np.mean([stat(kind, rv, idx) for rv in ref_vals]) -
                             np.mean([stat(kind, ov, idx) for ov in o_vals]))
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
            out.append(dict(metric=label, ref=ref, other=o, diff=float(full), ci_lo=float(lo), ci_hi=float(hi)))
    # shipped vs rules-only pipeline, layout F1 (hybrid vs rules_pred)
    hv = [per_sample(ref, runs[ref][s], "hybrid") for s in seeds]
    if seeds and all(v is not None for v in hv):
        rv = per_sample("rules_pred", None, "layout")
        full = np.mean([stat("layout", h, range(len(blds))) for h in hv]) - stat("layout", rv, range(len(blds)))
        diffs = [np.mean([stat("layout", h, idx) for h in hv]) - stat("layout", rv, idx) for idx in draws]
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        out.append(dict(metric="layout F1", ref="hybrid", other="rules_pred", diff=float(full), ci_lo=float(lo),
                        ci_hi=float(hi)))
    return out


# =============================================================================
# Main
# =============================================================================

COLS = [("edge_prev", "SW prev."), ("edge_auc", "edge AUC"), ("edge_ap", "edge AP"), ("edge_iou", "edge IoU"),
        ("edge_f1", "edge F1"), ("edge_ece", "ECE"), ("edge_ece_T", "ECE (T)"), ("node_prev", "col prev."),
        ("node_ap", "col AP"), ("layout_p", "layout P"), ("layout_r", "layout R"), ("layout_f1", "layout F1"),
        ("syn_edge_ap", "syn edge AP"), ("syn_node_ap", "syn col AP"), ("syn_layout_f1", "syn layout F1")]
ROWS = ["all_pos", "rules_sel", "rules_pred", "rules_gt", "lr", "gbm", "gnn_ep", "gnn_edge", "gnn_multi",
        "gnn_metric", "sel_gnn", "hybrid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    import wsd_data as wd
    blob = wd.load(args.data)
    sgan, syn_test = blob["structgan"], blob["synthetic"]["test"]
    runs, rules = load_runs(args.out)

    table = {}
    if rules is not None:
        table.update({k: dict(mean=v, sd={}, n_seeds=0) for k, v in rules_metrics(rules, sgan, syn_test).items()})
    for arm, by_seed in runs.items():
        per = [seed_metrics(arm, r, sgan, syn_test) for _, r in sorted(by_seed.items())
               if len(r) == 5]
        if not per:
            continue
        keys = sorted({k for p in per for k in p})
        agg = {k: [p[k] for p in per if k in p] for k in keys}
        table[arm] = dict(mean={k: float(np.nanmean(v)) for k, v in agg.items()},
                          sd={k: float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in agg.items()},
                          n_seeds=len(per))
        if arm == "gnn_multi":
            sel = {k[7:]: v for k, v in table[arm]["mean"].items() if k.startswith("selgnn_")}
            hyb = {k[7:]: v for k, v in table[arm]["mean"].items() if k.startswith("hybrid_")}
            table["sel_gnn"] = dict(mean={f"edge_{k}": v for k, v in sel.items()}, sd={}, n_seeds=len(per))
            table["hybrid"] = dict(mean={f"layout_{k}": v for k, v in hyb.items()}, sd={}, n_seeds=len(per))
    boot = [] if args.no_bootstrap or "gnn_multi" not in runs else paired_bootstrap(runs, rules, sgan)

    res = dict(table=table, paired=boot, n_structgan=len(sgan), n_buildings=len({s["building"] for s in sgan}),
               n_synthetic_test=len(syn_test))
    with open(os.path.join(args.out, "wsd_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    def fmt(arm, k):
        t = table.get(arm)
        if not t or k not in t["mean"] or t["mean"][k] != t["mean"][k]:
            return ""
        v, sd = t["mean"][k], t["sd"].get(k)
        return f"{v:.3f} ± {sd:.3f}" if sd else f"{v:.3f}"

    lines = [f"Grouped cross-validation: {len(sgan)} StructGAN drawings, {res['n_buildings']} building groups, 5 folds; "
             f"synthetic test {len(syn_test)}", "",
             "| Arm | seeds | " + " | ".join(c[1] for c in COLS) + " |",
             "|---|---|" + "---|" * len(COLS)]
    for arm in ROWS:
        if arm in table:
            lines.append(f"| {arm} | {table[arm]['n_seeds']} | " + " | ".join(fmt(arm, k) for k, _ in COLS) + " |")
    if boot:
        lines += ["", "Paired differences (bootstrap over buildings, 95% CI):", "",
                  "| Metric | A | B | A − B | 95% CI |", "|---|---|---|---|---|"]
        for b in boot:
            lines.append(f"| {b['metric']} | {b['ref']} | {b['other']} | {b['diff']:+.3f} | "
                         f"[{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}] |")
    txt = "\n".join(lines)
    with open(os.path.join(args.out, "wsd_results.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
