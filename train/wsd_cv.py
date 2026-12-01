"""
WS-D: grouped cross-validation of the multi-task GNN against baselines (R1 M5, M6, m6; R2 #2)
=============================================================================================
Protocol
  * StructGAN drawings are split into 5 outer folds by building group (`wsd_data.assign_groups`).
    For outer fold k, fold (k+1) mod 5 is the inner validation fold (checkpoint, threshold and temperature
    selection) and the other three folds are training data. The test fold is never used for selection.
  * The synthetic train set is added to every training set, the synthetic val set to every validation
    set; the synthetic test set is scored by every fold model and reported separately.
  * Seeds 0-4 for every learned arm (weight init, shuffling, augmentation, GBM subsampling).
  * All learned arms see the same samples and the same training budget.

Arms
  Edge task (shear wall on potential-shear-wall edges; labels from the engineer layouts):
    all_pos     every PSW edge is a shear wall (prevalence baseline)
    rules_sel   deployed ShearWallSelector without network prior
    lr, gbm     logistic regression / gradient boosting on hand-made edge features
    gnn_ep      GNN-EP-4 architecture (Zhao et al. 2023; coordinates-only nodes), retrained here
    gnn_edge    the deployed architecture trained on the edge task only (node loss weight 0)
    gnn_multi   the deployed multi-task model
    gnn_metric  gnn_multi with metric features added (R1 M6 ablation)
    sel_gnn     deployed ShearWallSelector with the gnn_multi prior (the shipped configuration)
  Column task (coarse-grid rule columns on the engineer layout; synthetic: designed columns):
    all_pos, lr, gbm, gnn_multi, gnn_metric      node scores
    rules_pred  coarse-grid rules on the rules_sel walls (the rules-only pipeline)
    hybrid      rules on the sel_gnn walls, gnn_multi choosing the grid columns (the shipped pipeline)
    rules_gt    coarse-grid rules on the engineer walls (= the labels on StructGAN; informative on synthetic)

Outputs (one pickle per arm, fold and seed) go to <out>/runs/<arm>/f<k>_s<seed>.pkl; `wsd_report.py`
computes the metrics.

Usage:
  python train/wsd_cv.py --data <out>/wsd_data.pkl --out <out> --jobs 14
  python train/wsd_cv.py ... --arms gnn_multi --folds 0 --seeds 0 --epochs 3   # smoke test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE, os.path.join(_ROOT, "stages", "stage_2"), os.path.join(_ROOT, "stages", "stage_3"),
           os.path.join(_ROOT, "stages", "stage_4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.gnn_ep import (ET_PSW, ET_VIRTUAL, N_EDGE_CLASSES, D_NODE, D_EDGE, build_node_features,  # noqa: E402
                           normalize_graph, nms_points, match_points)

logger = logging.getLogger("wsd")

N_FOLDS = 5
FOLD_SEED = 2026
LEARNED = ("lr", "gbm", "gnn_ep", "gnn_edge", "gnn_multi", "gnn_metric")
ALL_ARMS = ("rules",) + LEARNED          # "rules" computes all_pos, rules_sel, rules_pred, rules_gt
EDGE_THR = np.round(np.arange(0.05, 0.96, 0.05), 2)
NODE_THR = np.round(np.arange(0.10, 0.96, 0.05), 2)
NMS_M, MATCH_M, SNAP_M = 0.60, 0.50, 1.0


# =============================================================================
# 1. Folds
# =============================================================================

def make_folds(samples, n_folds=N_FOLDS, seed=FOLD_SEED):
    """Greedy balanced assignment of building groups to folds (largest group first)."""
    groups = {}
    for s in samples:
        groups.setdefault(s["building"], []).append(s["uid"])
    rng = np.random.default_rng(seed)
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda g: -len(groups[g]))
    load = [0] * n_folds
    fold_of = {}
    for g in names:
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += len(groups[g])
    return {s["uid"]: fold_of[s["building"]] for s in samples}


def split(samples, fold_of, k):
    v = (k + 1) % N_FOLDS
    te = [s for s in samples if fold_of[s["uid"]] == k]
    va = [s for s in samples if fold_of[s["uid"]] == v]
    tr = [s for s in samples if fold_of[s["uid"]] not in (k, v)]
    return tr, va, te


# =============================================================================
# 2. Features
# =============================================================================

def _hull_dist(xy, real):
    """Distance (m) of every node to the convex hull boundary of the real nodes."""
    from scipy.spatial import ConvexHull
    pts = xy[real]
    if len(pts) < 3:
        return np.zeros(len(xy))
    try:
        hp = pts[ConvexHull(pts).vertices]
    except Exception:  # noqa: BLE001
        return np.zeros(len(xy))
    a, b = hp, np.roll(hp, -1, axis=0)
    ab = b - a
    d = np.full(len(xy), np.inf)
    for i in range(len(hp)):
        t = np.clip(((xy - a[i]) @ ab[i]) / max(ab[i] @ ab[i], 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(xy - (a[i] + t[:, None] * ab[i]), axis=1))
    return d


def prepare(s):
    """Rotation-invariant per-sample quantities, computed once."""
    if "_inv" in s:
        return s
    nf, _, _ = build_node_features(s["xy_m"], s["edge_index"], s["edge_thk"], s["edge_class"], s["virtual_mask"])
    s["_inv"] = nf[:, 2:].copy()                                  # degree ... is_ext (9 cols)
    s["_hull_d"] = _hull_dist(s["xy_m"], ~s["virtual_mask"])
    ei = s["edge_index"]
    s["_len_m"] = np.linalg.norm(s["xy_m"][ei[1]] - s["xy_m"][ei[0]], axis=1)
    return s


def featurize(s, *, flip=False, rot=0, jitter=0.0, rng=None, metric=False):
    """Node and edge features as in models/gnn_ep.py. Flip, rotation and jitter act on the coordinates
    (in metres, before the per-graph normalization); the rotation-invariant columns are computed once from
    the unjittered geometry."""
    xy = s["xy_m"].copy()
    if flip:
        xy[:, 1] *= -1
    if rot:
        th = np.radians(rot)
        xy = xy @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
    if jitter > 0 and rng is not None:
        xy += rng.normal(0, jitter, xy.shape)
    xn, center, scale = normalize_graph(xy)
    nf = np.concatenate([xn, s["_inv"]], axis=1).astype(np.float32)
    ei, ecl = s["edge_index"], s["edge_class"]
    ef = np.zeros((ei.shape[1], D_EDGE), np.float32)
    ef[np.arange(ei.shape[1]), np.minimum(ecl, N_EDGE_CLASSES - 1)] = 1.0
    ef[:, N_EDGE_CLASSES:N_EDGE_CLASSES + 2] = xn[ei[0]]
    ef[:, N_EDGE_CLASSES + 2:N_EDGE_CLASSES + 4] = xn[ei[1]]
    ef[:, N_EDGE_CLASSES + 4] = np.linalg.norm(xy[ei[1]] - xy[ei[0]], axis=1) / scale
    if metric:   # R1 M6: absolute metric quantities next to the normalized ones
        nf = np.concatenate([nf, np.minimum(s["_hull_d"], 20.0)[:, None] / 10.0], axis=1).astype(np.float32)
        ef = np.concatenate([ef, (s["_len_m"] / 10.0)[:, None], s["edge_thk"][:, None]], axis=1).astype(np.float32)
    return nf, ef


def featurize_ep(s, *, flip=False, rot=0, jitter=0.0, rng=None):
    """GNN-EP-4 inputs: real nodes and edges only, node = normalized xy, edge = one-hot(3) + coords + length."""
    real = ~s["virtual_mask"]
    E = s["n_real_edges"]
    xy = s["xy_m"][real].copy()
    if flip:
        xy[:, 1] *= -1
    if rot:
        th = np.radians(rot)
        xy = xy @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
    if jitter > 0 and rng is not None:
        xy += rng.normal(0, jitter, xy.shape)
    xn, _, scale = normalize_graph(xy)
    ei = s["edge_index"][:, :E]           # real nodes come first, so indices are unchanged
    ef = np.zeros((E, 8), np.float32)
    ef[np.arange(E), np.minimum(s["edge_class"][:E], 2)] = 1.0
    ef[:, 3:5], ef[:, 5:7] = xn[ei[0]], xn[ei[1]]
    ef[:, 7] = np.linalg.norm(xy[ei[1]] - xy[ei[0]], axis=1) / scale
    return xn.astype(np.float32), ei, ef


def edge_table(s):
    """Hand-made features of the PSW edges for the classical classifiers."""
    psw = np.where(s["psw_mask"])[0]
    ei, xy = s["edge_index"], s["xy_m"]
    inv, hd = s["_inv"], s["_hull_d"]
    u, v = ei[0, psw], ei[1, psw]
    lo, hi = xy.min(0), xy.max(0)
    c, half = (lo + hi) / 2, max(np.linalg.norm(hi - lo) / 2, 1.0)
    mid = (xy[u] + xy[v]) / 2
    d = np.abs(xy[v] - xy[u])
    X = np.column_stack([
        s["_len_m"][psw], s["_len_m"][psw] / half, s["edge_thk"][psw], (d[:, 0] >= d[:, 1]).astype(float),
        np.linalg.norm(mid - c, axis=1) / half, np.minimum(hd[u], hd[v]), np.maximum(hd[u], hd[v]),
        inv[u] + inv[v], np.abs(inv[u] - inv[v]),
    ])
    y = (s["sw_labels"][psw].sum(1) > 0).astype(int)
    return X, y


def node_table(s):
    xy = s["xy_m"]
    lo, hi = xy.min(0), xy.max(0)
    c, half = (lo + hi) / 2, max(np.linalg.norm(hi - lo) / 2, 1.0)
    X = np.column_stack([s["_inv"], s["virtual_mask"].astype(float), np.linalg.norm(xy - c, axis=1) / half,
                         np.minimum(s["_hull_d"], 20.0)])
    return X, s["col_labels"].astype(int)


# =============================================================================
# 3. Rule baselines
# =============================================================================

def run_selector(s, scores=None, prior=None):
    """Deployed ShearWallSelector on the sample's floor; returns a 0/1 decision per PSW edge."""
    import stage_4 as s4
    lg = logging.getLogger("stage_4")
    lg.setLevel(logging.WARNING)
    psw = np.where(s["psw_mask"])[0]
    ep = {}
    for j, k in enumerate(psw):
        ep[s["edge_ids"][k]] = dict(gnn_score=float(scores[j]) if scores is not None else 0.0)
    sel = s4.ShearWallSelector(gnn_prior=prior if prior is not None else 2.0).select(s["floor"], ep)
    ids = sel["sw_rect_ids"]
    return np.array([1 if s["edge_ids"][k] in ids else 0 for k in psw], dtype=np.int8)


def rule_columns(s, is_sw_psw):
    """Coarse-grid rule layout for a given 0/1 shear-wall decision on the PSW edges."""
    import wsd_data as wd
    is_sw = np.zeros(s["n_real_edges"], bool)
    is_sw[np.where(s["psw_mask"])[0]] = is_sw_psw.astype(bool)
    segs = wd._segments(s["xy_m"], s["edge_index"][:, :s["n_real_edges"]], s["edge_class"][:s["n_real_edges"]],
                        s["edge_thk"][:s["n_real_edges"]], is_sw)
    try:
        res = wd.coarse_rules(segs)
    except Exception:  # noqa: BLE001
        return None, segs
    return res, segs


def hybrid_columns(s, res, segs, proposals):
    import structural_grid as sg
    import wsd_data as wd
    if res is None:
        return np.zeros((0, 2))
    cols = sg.select_columns(res, segs, proposals, snap=SNAP_M, min_col_spacing=wd.PRESET["min_col_spacing"])
    return np.array([c.xy() for c in cols]).reshape(-1, 2)


def rules_job(samples):
    out = {}
    for s in samples:
        sel = run_selector(s)
        res_p, _ = rule_columns(s, sel)
        res_g, _ = rule_columns(s, (s["sw_labels"][s["psw_mask"]].sum(1) > 0).astype(np.int8))
        out[s["uid"]] = dict(
            rules_sel=sel,
            rules_pred_cols=np.array([c.xy() for c in res_p.columns]).reshape(-1, 2) if res_p else np.zeros((0, 2)),
            rules_gt_cols=np.array([c.xy() for c in res_g.columns]).reshape(-1, 2) if res_g else np.zeros((0, 2)))
    return out


# =============================================================================
# 4. Metrics used for selection
# =============================================================================

def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def edge_select(y, p):
    """Threshold maximizing F1 (equivalently IoU) on validation edges."""
    best = (-1.0, 0.5)
    for t in EDGE_THR:
        pr = p >= t
        tp = float((pr & (y == 1)).sum())
        f1 = 2 * tp / max(pr.sum() + y.sum(), 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def layout_counts(xy, prob, label_xy, thr):
    sel = np.where(prob >= thr)[0]
    pred = xy[sel][nms_points(xy[sel], prob[sel], min_dist=NMS_M)] if sel.size else np.zeros((0, 2))
    return match_points(pred, label_xy, tol=MATCH_M), pred


def node_select(samples, probs):
    best = (-1.0, 0.5)
    for t in NODE_THR:
        tp = fp = fn = 0
        for s, p in zip(samples, probs):
            (a, b, c), _ = layout_counts(s["xy_m"], p, s["col_label_xy"], t)
            tp, fp, fn = tp + a, fp + b, fn + c
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def fit_temperature(logits, y):
    """Temperature scaling on validation logits (Guo et al. 2017), 1-D search on log T."""
    if len(y) == 0:
        return 1.0
    z, y = np.asarray(logits, float), np.asarray(y, float)
    best = (np.inf, 1.0)
    for lt in np.linspace(np.log(0.05), np.log(20.0), 241):
        q = 1 / (1 + np.exp(-z / np.exp(lt)))
        nll = -np.mean(y * np.log(q + 1e-9) + (1 - y) * np.log(1 - q + 1e-9))
        if nll < best[0]:
            best = (nll, float(np.exp(lt)))
    return best[1]


# =============================================================================
# 5. GNN training
# =============================================================================

ROTS = (0, 90, 180, 270)


def _predict_multi(model, s, metric):
    import torch
    nf, ef = featurize(s, metric=metric)
    with torch.no_grad():
        e_out, n_logit = model(torch.tensor(nf), torch.tensor(s["edge_index"]), torch.tensor(ef))
    psw = s["psw_mask"]
    return e_out[:, 2].numpy()[psw].astype(np.float64), n_logit.squeeze(-1).numpy().astype(np.float64)


def _predict_ep(model, s):
    import torch
    x, ei, ef = featurize_ep(s)
    with torch.no_grad():
        out = model(torch.tensor(x), torch.tensor(ei), torch.tensor(ef)).numpy()
    psw = s["psw_mask"][:s["n_real_edges"]]
    return out[psw].mean(1).astype(np.float64)


def train_gnn(arm, tr, va, seed, *, epochs, augment, lr=1e-3, wd=1e-4, pos_weight_cap=8.0, eval_every=5):
    import torch
    import torch.nn.functional as F
    from models.gnn_ep import GNNEPMulti
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    metric = arm == "gnn_metric"
    node_w = 0.0 if arm == "gnn_edge" else 1.0
    if arm == "gnn_ep":
        from train_gnn import GNNEP4
        model = GNNEP4()
    else:
        model = GNNEPMulti(d_in=D_NODE + (1 if metric else 0), d_e=D_EDGE + (2 if metric else 0))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_pos = sum(float(s["col_labels"].sum()) for s in tr)
    n_all = sum(s["col_labels"].size for s in tr)
    pos_w = torch.tensor([min((n_all - n_pos) / max(n_pos, 1.0), pos_weight_cap)])
    va_sg = [s for s in va if s["group"] != "synthetic"]
    yv_e = np.concatenate([(s["sw_labels"][s["psw_mask"]].sum(1) > 0).astype(int) for s in va_sg])
    yv_n = np.concatenate([s["col_labels"] for s in va]).astype(int)

    best = dict(score=-np.inf, state=None, epoch=0)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for si in rng.permutation(len(tr)):
            s = tr[si]
            for _ in range(augment):
                kw = dict(flip=bool(rng.integers(2)), rot=int(rng.choice(ROTS)), jitter=0.02, rng=rng)
                psw = torch.tensor(s["psw_mask"])
                if arm == "gnn_ep":
                    x, ei, ef = featurize_ep(s, **kw)
                    pred = model(torch.tensor(x), torch.tensor(ei), torch.tensor(ef))
                    m = psw[:s["n_real_edges"]]
                    if not m.any():
                        continue
                    p, t = pred[m], torch.tensor(s["sw_labels"][:s["n_real_edges"]])[m]
                    is_sw = (t.sum(-1) > 0).float()
                    w = (1.0 + 4.0 * is_sw).unsqueeze(1)
                    loss = (w * (p - t).abs()).mean() + F.binary_cross_entropy(
                        ((p[:, 0] + p[:, 1]) / 2).clamp(1e-7, 1 - 1e-7), is_sw)
                else:
                    nf, ef = featurize(s, metric=metric, **kw)
                    e_out, n_logit = model(torch.tensor(nf), torch.tensor(s["edge_index"]), torch.tensor(ef))
                    loss = torch.zeros(())
                    if psw.any():
                        p, t = e_out[psw], torch.tensor(s["sw_labels"])[psw]
                        loss = loss + (p[:, :2] - t).abs().mean() + F.binary_cross_entropy_with_logits(
                            p[:, 2], (t.sum(-1) > 0).float())
                    if node_w:
                        loss = loss + node_w * F.binary_cross_entropy_with_logits(
                            n_logit.squeeze(-1), torch.tensor(s["col_labels"]), pos_weight=pos_w)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.item())
                n += 1
        sched.step()
        if ep % eval_every and ep != epochs:
            continue
        model.eval()
        if arm == "gnn_ep":
            pe = np.concatenate([_predict_ep(model, s) for s in va_sg])
            score, ap_n = _ap(yv_e, pe), float("nan")
        else:
            outs = [_predict_multi(model, s, metric) for s in va]
            pe = np.concatenate([o[0] for o, s in zip(outs, va) if s["group"] != "synthetic"])
            ap_e = _ap(yv_e, pe)
            ap_n = _ap(yv_n, np.concatenate([o[1] for o in outs]))
            score = ap_e + (ap_n if node_w else 0.0)
            score = ap_e if np.isnan(score) else score
        hist.append(dict(epoch=ep, loss=tot / max(n, 1), val_score=score, val_node_ap=ap_n))
        if score > best["score"]:
            best = dict(score=score, epoch=ep, state={k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best["state"])
    model.eval()
    return model, dict(best_epoch=best["epoch"], best_val_score=best["score"], history=hist)


# =============================================================================
# 6. One job = one learned arm, one fold, one seed
# =============================================================================

def _quiet():
    for name in ("stage_2", "stage_3", "stage_4", "structural_grid"):
        logging.getLogger(name).setLevel(logging.WARNING)


def learned_job(arm, k, seed, data_path, out_dir, epochs, augment):
    import torch
    torch.set_num_threads(1)
    _quiet()
    import wsd_data as wd
    t0 = time.time()
    blob = wd.load(data_path)
    sgan = [prepare(s) for s in blob["structgan"]]
    syn = {p: [prepare(s) for s in v] for p, v in blob["synthetic"].items()}
    fold_of = make_folds(sgan)
    tr, va, te = split(sgan, fold_of, k)
    tr = tr + syn["train"]
    va = va + syn["val"]
    tests = te + syn["test"]
    rec = dict(arm=arm, fold=k, seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te))
    pred = {}

    if arm in ("lr", "gbm"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        def mk():
            if arm == "lr":
                return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                          random_state=seed))
            return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=False,
                                                  random_state=seed, class_weight="balanced")
        Xe = np.vstack([edge_table(s)[0] for s in tr])
        ye = np.concatenate([edge_table(s)[1] for s in tr])
        Xn = np.vstack([node_table(s)[0] for s in tr])
        yn = np.concatenate([node_table(s)[1] for s in tr])
        me, mn = mk().fit(Xe, ye), mk().fit(Xn, yn)
        pe = lambda s: me.predict_proba(edge_table(s)[0])[:, 1]  # noqa: E731
        pn = lambda s: mn.predict_proba(node_table(s)[0])[:, 1]  # noqa: E731
        va_sg = [s for s in va if s["group"] != "synthetic"]
        thr_e = edge_select(np.concatenate([edge_table(s)[1] for s in va_sg]), np.concatenate([pe(s) for s in va_sg]))
        thr_n = node_select(va, [pn(s) for s in va])
        rec.update(edge_thr=thr_e, node_thr=thr_n)
        for s in tests:
            p_n = pn(s)
            pred[s["uid"]] = dict(edge=pe(s), node=p_n, cols=layout_counts(s["xy_m"], p_n, s["col_label_xy"], thr_n)[1])
    else:
        model, info = train_gnn(arm, tr, va, seed, epochs=epochs, augment=augment)
        rec.update(info)
        va_sg = [s for s in va if s["group"] != "synthetic"]
        yv = np.concatenate([(s["sw_labels"][s["psw_mask"]].sum(1) > 0).astype(int) for s in va_sg])
        if arm == "gnn_ep":
            pv = np.concatenate([_predict_ep(model, s) for s in va_sg])
            rec.update(edge_thr=edge_select(yv, pv))
            for s in tests:
                pred[s["uid"]] = dict(edge=_predict_ep(model, s))
        else:
            metric = arm == "gnn_metric"
            ov = [_predict_multi(model, s, metric) for s in va]
            zv = np.concatenate([o[0] for o, s in zip(ov, va) if s["group"] != "synthetic"])
            T = fit_temperature(zv, yv)
            rec.update(edge_thr=edge_select(yv, 1 / (1 + np.exp(-zv))), edge_T=T)
            if arm != "gnn_edge":
                pnv = [1 / (1 + np.exp(-o[1])) for o in ov]
                rec.update(node_thr=node_select(va, pnv),
                           node_T=fit_temperature(np.concatenate([o[1] for o in ov]),
                                                  np.concatenate([s["col_labels"] for s in va])))
            for s in tests:
                ze, zn = _predict_multi(model, s, metric)
                pe = 1 / (1 + np.exp(-ze))
                d = dict(edge=pe, edge_logit=ze)
                if arm != "gnn_edge":
                    pn = 1 / (1 + np.exp(-zn))
                    _, cols = layout_counts(s["xy_m"], pn, s["col_label_xy"], rec["node_thr"])
                    d.update(node=pn, node_logit=zn, cols=cols)
                    if arm == "gnn_multi":
                        # shipped pipeline: selector with the network prior, then the network chooses grid columns
                        sel = run_selector(s, scores=pe, prior=0.50)
                        res, segs = rule_columns(s, sel)
                        d.update(sel_gnn=sel, hybrid_cols=hybrid_columns(s, res, segs, cols))
                pred[s["uid"]] = d
    rec["seconds"] = time.time() - t0
    rec["pred"] = pred
    os.makedirs(os.path.join(out_dir, "runs", arm), exist_ok=True)
    path = os.path.join(out_dir, "runs", arm, f"f{k}_s{seed}.pkl")
    with open(path, "wb") as f:
        pickle.dump(rec, f)
    return path, rec["seconds"]


def rules_all(data_path, out_dir):
    _quiet()
    import wsd_data as wd
    blob = wd.load(data_path)
    samples = [prepare(s) for s in blob["structgan"]] + [prepare(s) for s in blob["synthetic"]["test"]]
    out = rules_job(samples)
    os.makedirs(os.path.join(out_dir, "runs", "rules"), exist_ok=True)
    path = os.path.join(out_dir, "runs", "rules", "all.pkl")
    with open(path, "wb") as f:
        pickle.dump(dict(arm="rules", pred=out), f)
    return path, 0.0


def main():
    ap = argparse.ArgumentParser(description="WS-D grouped cross-validation")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--augment", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s")
    import wsd_data as wd

    blob = wd.load(args.data)
    fold_of = make_folds(blob["structgan"])
    os.makedirs(args.out, exist_ok=True)
    folds = {}
    for s in blob["structgan"]:
        folds.setdefault(fold_of[s["uid"]], []).append(dict(uid=s["uid"], building=s["building"]))
    with open(os.path.join(args.out, "folds.json"), "w", encoding="utf-8") as f:
        json.dump(dict(seed=FOLD_SEED, n_folds=N_FOLDS, inner_val="(k+1) mod 5",
                       sizes={k: len(v) for k, v in sorted(folds.items())},
                       buildings={k: len({x["building"] for x in v}) for k, v in sorted(folds.items())},
                       folds={k: v for k, v in sorted(folds.items())}), f, indent=1)
    cfg = dict(vars(args), fold_seed=FOLD_SEED, edge_thr=list(map(float, EDGE_THR)),
               node_thr=list(map(float, NODE_THR)), nms_m=NMS_M, match_m=MATCH_M, snap_m=SNAP_M)
    try:
        import subprocess
        cfg["git"] = subprocess.run(["git", "-C", _ROOT, "rev-parse", "HEAD"], capture_output=True,
                                    text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)

    arms = args.arms.split(",")
    folds_l = [int(x) for x in args.folds.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = []
    if "rules" in arms:
        jobs.append(("rules", None, None))
    for arm in arms:
        if arm == "rules":
            continue
        for k in folds_l:
            for sd_ in seeds:
                p = os.path.join(args.out, "runs", arm, f"f{k}_s{sd_}.pkl")
                if args.skip_done and os.path.exists(p):
                    continue
                jobs.append((arm, k, sd_))
    # longest jobs first
    order = {"gnn_multi": 0, "gnn_metric": 0, "gnn_edge": 1, "gnn_ep": 2, "gbm": 3, "lr": 4, "rules": 5}
    jobs.sort(key=lambda j: order.get(j[0], 9))
    logger.info("%d jobs on %d workers", len(jobs), args.jobs)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {}
        for arm, k, sd_ in jobs:
            if arm == "rules":
                futs[ex.submit(rules_all, args.data, args.out)] = (arm, k, sd_)
            else:
                futs[ex.submit(learned_job, arm, k, sd_, args.data, args.out, args.epochs, args.augment)] = (arm, k, sd_)
        done = 0
        for fu in as_completed(futs):
            done += 1
            try:
                path, sec = fu.result()
                logger.info("[%d/%d] %s done in %.0f s (elapsed %.1f h)", done, len(jobs), futs[fu], sec,
                            (time.time() - t0) / 3600)
            except Exception as e:  # noqa: BLE001
                logger.exception("[%d/%d] %s FAILED: %s", done, len(jobs), futs[fu], e)


if __name__ == "__main__":
    main()
