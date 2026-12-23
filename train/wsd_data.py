"""
Cross-validation dataset: StructGAN pairs and synthetic plans on the coarse structural grid
==============================================================================
Same Stage 2 -> consolidate -> Stage 3 conversion as `unified_dataset.py`, with three changes for the
revision experiments:

* Column candidates and column pseudo-labels come from the coarse structural grid
  (`structural_grid.GRID_PRESETS["coarse"]`, no pier-end columns), i.e. the candidate set the exporter now
  uses. Labels are the rule columns ("grid" + "span") computed on the engineer's shear-wall layout.
* Each sample keeps what the baselines need: the consolidated Stage 2 floor, the rect id of every real
  edge (the deployed ShearWallSelector works on rects) and the coarse-grid candidates.
* Every drawing gets a building group. StructGAN drawings recur across the three design-condition folders
  (L1_7, L2_7, L1L2_8) and as near-copies under different names, so cross-validation must split by group.
  Groups are the connected components of two links: same project prefix in the file name, and wall-mask
  similarity (IoU of the cropped mask at 96 x 96 px) of at least GROUP_IOU.

Usage:
  python train/wsd_data.py --data-dir <StructGAN 0_datasets> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE, os.path.join(_ROOT, "stages", "stage_2"), os.path.join(_ROOT, "stages", "stage_3")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.gnn_ep import add_virtual_candidates, ET_PSW  # noqa: E402
import structural_grid as sg  # noqa: E402
import stage_3 as s3  # noqa: E402
from stage_2 import VectorizationPipeline  # noqa: E402
import unified_dataset as ud  # noqa: E402
import synthetic_dataset as sd  # noqa: E402

logger = logging.getLogger(__name__)

GROUPS = ("L1_7", "L2_7", "L1L2_8")
SCALE = 0.01                # StructGAN and synthetic renders: 10 mm per pixel
COL_SNAP_M = 0.50
GROUP_IOU = 0.50
CACHE_VERSION = "wsd-1"
PRESET = sg.GRID_PRESETS["coarse"]


# =============================================================================
# 1. Graph from a wall mask (shared by StructGAN and synthetic)
# =============================================================================

def _graph_arrays(mask):
    floor = ud._floor_to_dict(VectorizationPipeline(scale=SCALE).run(mask))
    G = s3.build_graph(floor, openings=None, variant=s3.GraphVariant.EDGE_PSW_DW, proximity_tol_m=0.10,
                       auto_detect_gaps=True, classify_mode="fixed", psw_min_thickness=0.06)
    if G.number_of_edges() < 4:
        return None
    node_ids = sorted(G.nodes())
    n2i = {n: i for i, n in enumerate(node_ids)}
    xy = np.array([[G.nodes[n].get("x_m", 0.0), G.nodes[n].get("y_m", 0.0)] for n in node_ids], float)
    edges = list(G.edges(data=True))
    E = len(edges)
    ei = np.zeros((2, E), dtype=np.int64)
    ecl = np.zeros(E, dtype=int)
    eth = np.zeros(E)
    eids = []
    for k, (u, v, d) in enumerate(edges):
        ei[0, k], ei[1, k] = n2i[u], n2i[v]
        ecl[k] = min(int(d.get("edge_type", 0)), 2)
        eth[k] = float(d.get("thickness_m", 0.0))
        eids.append(str(d.get("id", f"e_{u}_{v}")))
    return floor, xy, ei, ecl, eth, eids


def _segments(xy, ei, ecl, eth, is_sw):
    return [sg.Segment(xy[int(ei[0, k])].copy(), xy[int(ei[1, k])].copy(), float(eth[k]), bool(is_sw[k]), str(k))
            for k in range(ei.shape[1]) if ecl[k] == ET_PSW]


def coarse_rules(segs):
    """Coarse-grid rule layout: GridResult with columns of reason grid/span (no pier ends)."""
    return sg.place_columns(segs, pier_end_columns=False, **PRESET)


def _finish(floor, xy, ei, ecl, eth, eids, sw_labels, candidates, label_pts):
    E = ei.shape[1]
    psw = ecl == ET_PSW
    xy2, ei2, ecl2, eth2, vmask = add_virtual_candidates(xy, ei, ecl, eth, candidates)
    E2 = ei2.shape[1]
    sw2 = np.zeros((E2, 2), np.float32)
    sw2[:E] = sw_labels
    psw2 = np.zeros(E2, bool)
    psw2[:E] = psw
    col = np.zeros(xy2.shape[0], np.float32)
    lab = np.asarray(label_pts, float).reshape(-1, 2)
    for p in lab:
        d = np.linalg.norm(xy2 - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= COL_SNAP_M:
            col[j] = 1.0
    return dict(xy_m=xy2, edge_index=ei2, edge_class=ecl2, edge_thk=eth2, sw_labels=sw2, psw_mask=psw2,
                col_labels=col, virtual_mask=vmask, n_real_edges=E, edge_ids=eids, floor=floor,
                candidates=np.asarray(candidates, float).reshape(-1, 2), col_label_xy=lab)


# =============================================================================
# 2. StructGAN
# =============================================================================

def convert_structgan(pa, pb):
    import cv2
    img_a, img_b = cv2.imread(pa), cv2.imread(pb)
    if img_a is None or img_b is None:
        return None
    h, w = img_a.shape[:2]
    if w > 1.5 * h:
        img_a, img_b = img_a[:, : w // 2], img_b[:, : w // 2]
    mask = ud.wall_mask_from_semantic(img_a)
    if int((mask > 0).sum()) < 200:
        return None
    try:
        g = _graph_arrays(mask)
    except Exception as e:  # noqa: BLE001
        logger.warning("pipeline failed on %s: %s", os.path.basename(pa), e)
        return None
    if g is None:
        return None
    floor, xy, ei, ecl, eth, eids = g
    psw = ecl == ET_PSW
    if not psw.any():
        return None
    sw_mask = (ud._match(img_b, ud._COLOR_SW) * 255).astype(np.uint8)
    sw = np.zeros((ei.shape[1], 2), np.float32)
    for k in np.where(psw)[0]:
        sw[k] = ud._sw_ratios_for_edge(xy[int(ei[0, k])], xy[int(ei[1, k])], sw_mask)
    segs = _segments(xy, ei, ecl, eth, sw.sum(1) > 0)
    if not segs:
        return None
    try:
        res = coarse_rules(segs)
    except Exception:  # noqa: BLE001
        return None
    s = _finish(floor, xy, ei, ecl, eth, eids, sw, res.candidates, [c.xy() for c in res.columns])
    s["wall_mask_small"] = _small_mask(mask)
    return s


def _small_mask(mask):
    import cv2
    m = mask > 0
    ys, xs = np.where(m)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA) > 0


def _project(fname):
    """Project prefix of a named StructGAN drawing ('6-BJYyuan-17-...' -> '6-bjyuan'); None if anonymous."""
    stem = os.path.splitext(fname)[0]
    if re.match(r"^(test|oldtest|shorttrain|longtrain|case)", stem, re.I):
        return None
    parts = stem.split("-")
    if len(parts) < 2 or not parts[0].isdigit():
        return None
    return f"{parts[0]}-{parts[1].lower().replace('bjyyuan', 'bjyuan')}"


def assign_groups(samples, iou_thr=GROUP_IOU):
    n = len(samples)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    S = np.stack([s["wall_mask_small"].ravel() for s in samples]).astype(np.float32)
    inter = S @ S.T
    area = S.sum(1)
    iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1)
    for i in range(n):
        for j in range(i + 1, n):
            if iou[i, j] >= iou_thr:
                union(i, j)
    by_proj = {}
    for i, s in enumerate(samples):
        p = _project(s["name"])
        if p:
            if p in by_proj:
                union(i, by_proj[p])
            else:
                by_proj[p] = i
    roots = {}
    for i, s in enumerate(samples):
        r = find(i)
        roots.setdefault(r, len(roots))
        s["building"] = f"b{roots[r]:03d}"
    return iou


def build_structgan(data_dir):
    for name in ("stage_2", "stage_3", "structural_grid"):
        logging.getLogger(name).setLevel(logging.WARNING)
    samples, failed = [], []
    for grp in GROUPS:
        for split in ("train", "test"):
            da, db = os.path.join(data_dir, grp, f"{split}_A"), os.path.join(data_dir, grp, f"{split}_B")
            for f in sorted(x for x in os.listdir(da) if x.endswith(".png")):
                s = convert_structgan(os.path.join(da, f), os.path.join(db, f))
                if s is None:
                    failed.append(f"{grp}/{split}/{f}")
                    continue
                s.update(name=f, group=grp, orig_split=split, uid=f"{grp}/{split}/{f}")
                samples.append(s)
                logger.info("  %s: N=%d (virt %d) E=%d PSW=%d SW=%d cols=%d", s["uid"], len(s["xy_m"]),
                            int(s["virtual_mask"].sum()), s["edge_index"].shape[1], int(s["psw_mask"].sum()),
                            int((s["sw_labels"].sum(1) > 0).sum()), int(s["col_labels"].sum()))
    assign_groups(samples)
    return samples, failed


# =============================================================================
# 3. Synthetic plans on the coarse candidate set
# =============================================================================

def convert_synthetic(plan):
    mask, off = sd.render_mask(plan)
    try:
        g = _graph_arrays(mask)
    except Exception as e:  # noqa: BLE001
        logger.warning("synthetic pipeline failed: %s", e)
        return None
    if g is None:
        return None
    floor, xy, ei, ecl, eth, eids = g
    psw = ecl == ET_PSW
    if not psw.any():
        return None
    sw_segs = [(np.asarray(a) + off, np.asarray(b) + off) for a, b in plan["sw_segs"]]

    def hit(pt):
        return bool(sw_segs) and min(sd._pt_seg(pt, a, b) for a, b in sw_segs) < 0.25

    sw = np.zeros((ei.shape[1], 2), np.float32)
    for k in np.where(psw)[0]:
        u, v = int(ei[0, k]), int(ei[1, k])
        hits = [hit(xy[u] + t * (xy[v] - xy[u])) for t in np.linspace(0.0, 1.0, 25)]
        left = next((i for i, h in enumerate(hits) if not h), len(hits)) / len(hits)
        right = next((i for i, h in enumerate(reversed(hits)) if not h), len(hits)) / len(hits)
        if left + right > 1.0:
            left = right = 0.5
        if left + right == 0.0 and sum(hits) / len(hits) > 0.30:
            left = right = min(sum(hits) / len(hits) / 2, 0.5)
        sw[k] = (left, right)
    segs = _segments(xy, ei, ecl, eth, sw.sum(1) > 0)
    try:
        cands = list(coarse_rules(segs).candidates)
    except Exception:  # noqa: BLE001
        cands = []
    cands += [(x + off, y + off) for x in plan["grid_x"] for y in plan["grid_y"]]
    design = [(x + off, y + off) for x, y in plan["columns"]]
    s = _finish(floor, xy, ei, ecl, eth, eids, sw, cands, design)
    if s["col_labels"].sum() < max(2, len(design) // 3):
        return None
    return s


def build_synthetic(n, seed):
    for name in ("stage_2", "stage_3", "structural_grid"):
        logging.getLogger(name).setLevel(logging.WARNING)
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n and tries < 3 * n:
        tries += 1
        s = convert_synthetic(sd.gen_plan(rng))
        if s is None:
            continue
        k = len(out)
        s.update(name=f"synth_{seed}_{k:04d}", group="synthetic", building=f"syn{seed}_{k:04d}",
                 uid=f"synthetic/{seed}/{k:04d}")
        out.append(s)
    logger.info("synthetic seed %d: %d samples (%d attempts)", seed, len(out), tries)
    return out


# =============================================================================
# 4. Cache
# =============================================================================

def save(path, blob):
    with open(path, "wb") as f:
        pickle.dump(blob, f)


def load(path):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    if blob.get("version") != CACHE_VERSION:
        raise ValueError(f"{path}: cache version {blob.get('version')} != {CACHE_VERSION}")
    return blob


def main():
    ap = argparse.ArgumentParser(description="Build the cross-validation datasets (coarse-grid labels, building groups)")
    ap.add_argument("--data-dir", required=True, help="StructGAN 0_datasets folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", default="150:1,30:2,100:3", help="n:seed for train, val, test")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    os.makedirs(args.out, exist_ok=True)

    sgan, failed = build_structgan(args.data_dir)
    syn = {}
    for part, spec in zip(("train", "val", "test"), args.synthetic.split(",")):
        n, seed = (int(x) for x in spec.split(":"))
        syn[part] = build_synthetic(n, seed)
    blob = dict(version=CACHE_VERSION, structgan=sgan, synthetic=syn, failed=failed, preset=PRESET,
                group_iou=GROUP_IOU)
    path = os.path.join(args.out, "wsd_data.pkl")
    save(path, blob)

    # human-readable group table
    groups = {}
    for s in sgan:
        groups.setdefault(s["building"], []).append(s["uid"])
    with open(os.path.join(args.out, "groups.json"), "w", encoding="utf-8") as f:
        json.dump(dict(n_samples=len(sgan), n_groups=len(groups), failed=failed,
                       groups=dict(sorted(groups.items()))), f, indent=1)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"StructGAN {len(sgan)} samples in {len(groups)} building groups ({len(failed)} failed); "
          f"synthetic {', '.join(f'{k} {len(v)}' for k, v in syn.items())}\n{path}  sha256 {h[:16]}")


if __name__ == "__main__":
    main()
