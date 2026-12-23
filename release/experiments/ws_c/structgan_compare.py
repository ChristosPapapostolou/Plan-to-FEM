"""Plan-to-FEM layouts against the engineers' shear-wall layouts of StructGAN.

StructGAN pairs an architectural drawing (_A: walls and openings) with the shear-wall layout an engineer designed for
it (_B: shear walls in blue). For each of the 239 drawings of the cross-validation (99 buildings):

  1. wall mask from _A (as train/wsd_data.py) -> Stage 2 (10 mm/px) -> consolidate -> Stage 4 -> one Stage-4 layout per arm
  2. arms (same walls, same storeys, same exporter and solver; they differ only in which walls are shear walls):
       E  engineer: the shear walls drawn in _B, mapped onto the vectorized walls (rects split where the blue
          stretch ends), on the deployed Stage-4 output (its columns and edge predictions), same exporter rules
       E2 the same engineer layout with every drawn wall kept as a wall panel (reference for layout agreement)
       D  deployed Plan-to-FEM (budget selection with the anchor cap, GNN prior), as shipped
       R  rules only (no network: no GNN prior, rule columns); leakage-free, since the GNN was trained on StructGAN
       M  deployed, with the budget set to the engineer's wall quantity (placement at matched quantity)
       L  legacy: the submitted selector (--sw-selection legacy)
  3. export (revision defaults, STOREYS x 3.0 m) -> coherence checks -> OpenSees revision check (with per-line
     base shears) and a cracked solve
  4. layout agreement with E: shear-wall length precision / recall / F1 (a stretch matches when it lies within
     MATCH_TOL of an engineer shear wall of the same direction), recall of the engineer's wall lines.

  python structgan_compare.py <jobs> [uid ...]
Outputs: sg_runs/<key>/<arm>/..., sg_runs/<key>/record.json; summary by sg_summary.py.
"""
from __future__ import annotations
import contextlib, io, json, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
DATA = os.environ.get("STRUCTGAN_DIR", os.path.join("StructGAN_v1", "0_datasets"))
PY = sys.executable
OUT = os.path.join(HERE, "sg_runs")
STOREYS, STOREY_H = 4, 3.0
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True, line_shears=True)
MATCH_TOL = 0.30      # m, perpendicular distance for a shear-wall stretch to match the engineer's
LINE_TOL = 0.40       # m, wall lines (as the coherence check)
ARMS = ("E", "E2", "D", "R", "M", "L")
# E2: the engineer layout with every drawn wall kept as a wall panel (no pier -> column rule, no pier-end columns),
# i.e. the short L/T legs of the engineers' flanged walls stay walls. It is the reference for layout agreement and
# for the distribution of base shear over the wall lines; E is the engineer layout through the same exporter rules.
EXPORT_EXTRA = {"E2": ["--pier-columns", "legacy", "--col-max-len", "0.05", "--no-boundary-columns"]}


def sh(cmd, timeout=1800):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(os.path.basename(cmd[0]) + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


def key_of(uid):
    return re.sub(r"[^A-Za-z0-9]+", "_", uid.replace(".png", "")).strip("_")


def masks(uid):
    """Wall mask (_A) and engineer shear-wall mask (_B), cropped as in the cross-validation (wsd_data.convert_structgan)."""
    import cv2
    sys.path.insert(0, os.path.join(REPO, "train"))
    import unified_dataset as ud
    grp, split, name = uid.split("/")
    img_a = cv2.imread(os.path.join(DATA, grp, f"{split}_A", name))
    img_b = cv2.imread(os.path.join(DATA, grp, f"{split}_B", name))
    h, w = img_a.shape[:2]
    if w > 1.5 * h:
        img_a, img_b = img_a[:, : w // 2], img_b[:, : w // 2]
    wall = ud.wall_mask_from_semantic(img_a)
    sw = (ud._match(img_b, ud._COLOR_SW) * 255).astype(np.uint8)
    return wall, sw


# ----------------------------------------------------------------------------------------------------------------
# engineer layout on the vectorized walls
# ----------------------------------------------------------------------------------------------------------------

def _hits(mask, a, b, scale, step=0.02):
    """Samples along a -> b (metres) and whether each lies on the mask (3 x 3 px neighbourhood)."""
    L = float(np.hypot(*(np.asarray(b) - np.asarray(a))))
    n = max(2, int(np.ceil(L / step)) + 1)
    ts = np.linspace(0.0, 1.0, n)
    P = (np.asarray(a)[None] + ts[:, None] * (np.asarray(b) - np.asarray(a))[None]) / scale
    H, W = mask.shape
    hit = np.zeros(n, bool)
    for k, (x, y) in enumerate(P):
        ix, iy = int(round(x)), int(round(y))
        y0, y1, x0, x1 = max(iy - 1, 0), min(iy + 2, H), max(ix - 1, 0), min(ix + 2, W)
        hit[k] = y0 < y1 and x0 < x1 and bool((mask[y0:y1, x0:x1] > 127).any())
    return ts, hit, L


def _intervals(ts, hit, L, min_len=0.10, max_gap=0.10):
    """Runs of hits as [t0, t1] fractions; gaps up to max_gap closed, runs shorter than min_len dropped."""
    iv, k = [], 0
    while k < len(hit):
        if hit[k]:
            j = k
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            iv.append([ts[k], ts[j]])
            k = j + 1
        else:
            k += 1
    merged = []
    for a, b in iv:
        if merged and (a - merged[-1][1]) * L <= max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = [[a, b] for a, b in merged if (b - a) * L >= min_len]
    # snap to the rect ends when within 5 cm (the blue stretch stops at the wall-junction pixels)
    for iv_ in out:
        if iv_[0] * L < 0.05: iv_[0] = 0.0
        if (1 - iv_[1]) * L < 0.05: iv_[1] = 1.0
    return out


def engineer_layout(E, sw_mask, wall_mask):
    """Copy of the Stage-4 output E with the shear walls replaced by the engineer's (rects split at stretch ends)."""
    sys.path.insert(0, os.path.join(REPO, "stages", "stage_4"))
    import stage_4 as s4
    E = json.loads(json.dumps(E))
    scale = float(E.get("scale_m_per_px") or 0.01)
    on_wall, n_samp = 0, 0
    ep = E.get("edge_predictions", {})
    for v in ep.values():
        v["is_shear_wall"] = False
        v.pop("pier_id", None); v.pop("pier_len_m", None)
    pieces = []
    for w in E.get("walls", []):
        if w.get("rejected"):
            continue
        pts = {p["id"]: p for p in w["points"]}
        new_rects = []
        for r in w.get("rects", []):
            for k_ in ("pier_id", "pier_len_m", "sw_extent"):
                r.pop(k_, None)
            r["is_shear_wall"] = False
            p1, p2 = pts[r["p1_id"]], pts[r["p2_id"]]
            a, b = (p1["x"], p1["y"]), (p2["x"], p2["y"])
            ts, hit, L = _hits(sw_mask, a, b, scale)
            _, on, _ = _hits(wall_mask, a, b, scale)
            on_wall += int(on.sum()); n_samp += len(on)
            iv = _intervals(ts, hit, L)
            t = r.get("thickness_m", 0.2)
            if not iv:
                r["eng_thickness_m"] = round(s4.engineering_thickness(t, False), 4)
                new_rects.append(r)
                continue
            cuts = sorted({0.0, 1.0} | {x for iv_ in iv for x in iv_})
            for k, (f0, f1) in enumerate(zip(cuts[:-1], cuts[1:])):
                if (f1 - f0) * L < 0.01:
                    continue
                is_sw = any(i0 - 1e-9 <= f0 and f1 <= i1 + 1e-9 for i0, i1 in iv)
                q = dict(r, id=r["id"] if len(cuts) == 2 else f"{r['id']}~{k}", length_m=round((f1 - f0) * L, 4),
                         eng_length_m=round((f1 - f0) * L, 4), is_shear_wall=is_sw,
                         eng_thickness_m=round(s4.engineering_thickness(t, is_sw), 4))
                if len(cuts) > 2:
                    ids = []
                    for f in (f0, f1):
                        pid = f"{r['id']}@{f:.6f}"
                        if f in (0.0, 1.0):
                            pid = r["p1_id"] if f == 0.0 else r["p2_id"]
                        elif pid not in pts:
                            pts[pid] = dict(id=pid, x=a[0] + f * (b[0] - a[0]), y=a[1] + f * (b[1] - a[1]))
                        ids.append(pid)
                    q["p1_id"], q["p2_id"] = ids
                new_rects.append(q)
                if is_sw:
                    pa, pb = pts[q["p1_id"]], pts[q["p2_id"]]
                    pieces.append((q, np.array([pa["x"], pa["y"]]), np.array([pb["x"], pb["y"]])))
        w["rects"] = new_rects
        w["points"] = list(pts.values())
        # the exporter takes is_shear_wall from edge_predictions when the rect id has an entry (unsplit rects)
        for q in new_rects:
            if q["id"] in ep:
                ep[q["id"]]["is_shear_wall"] = bool(q["is_shear_wall"])
    # piers: collinear contiguous engineer stretches, grouped as Stage 4 groups runs
    sel = s4.ShearWallSelector()
    rr = []
    for q, a, b in pieces:
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        rr.append(dict(id=q["id"], p1=a, p2=b, c=(a + b) / 2, t=q.get("thickness_m", 0.2), len=q["length_m"],
                       orient="H" if dx >= dy else "V", ext=False, gnn=0.0, _q=q))
    for g in sel._group_runs(rr):
        for m in g["members"]:
            m["_q"]["pier_id"], m["_q"]["pier_len_m"] = int(g["run"]), round(float(g["len"]), 4)
    E["sw_selection"] = dict(mode="engineer", n_pieces=len(pieces))
    # engineer quantity in the selector's terms (sum t_struct L per direction / convex-hull area)
    from scipy.spatial import ConvexHull
    allp = np.array([[p["x"], p["y"]] for w in E["walls"] if not w.get("rejected") for p in w["points"]])
    hull = float(ConvexHull(allp).volume)
    q_dir = {"H": 0.0, "V": 0.0}
    for x in rr:
        q_dir[x["orient"]] += sel._t_struct(x["t"]) * x["len"]
    info = dict(hull_m2=round(hull, 2), ratio_x=round(q_dir["H"] / hull, 5), ratio_y=round(q_dir["V"] / hull, 5),
                n_sw_pieces=len(pieces), wall_hit=round(on_wall / max(n_samp, 1), 4))
    return E, info


# ----------------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------------

def sw_segments(model):
    M = json.load(open(model))
    N = {n["id"]: (n["x"], n["y"], n["z"]) for n in M["nodes"]}
    out = []
    for wp in M["wall_panels"]:
        if wp["story"] != 0 or not wp.get("is_shear_wall"):
            continue
        P = np.array([N[i] for i in wp["nodes"]])
        b = P[np.abs(P[:, 2] - P[:, 2].min()) < 1e-3][:, :2]
        a_, b_ = b[0], b[-1]
        d = b_ - a_
        out.append((a_, b_, "X" if abs(d[0]) >= abs(d[1]) else "Y", wp["thickness_m"]))
    return out


def _covered(segs, ref, tol):
    """Length of segs within tol of a ref segment of the same direction (sampled every 5 cm)."""
    tot, hit = 0.0, 0.0
    for a, b, o, _ in segs:
        L = float(np.hypot(*(b - a)))
        n = max(2, int(np.ceil(L / 0.05)) + 1)
        for t in np.linspace(0, 1, n):
            p = a + t * (b - a)
            ok = False
            for c, d, o2, _ in ref:
                if o2 != o:
                    continue
                cd = d - c; l2 = float(cd @ cd)
                u = 0.0 if l2 < 1e-12 else float(np.clip((p - c) @ cd / l2, 0, 1))
                if np.hypot(*(c + u * cd - p)) <= tol:
                    ok = True; break
            hit += ok * L / n; tot += L / n
    return tot, hit


def _lines(segs, o):
    cs = sorted(float((a[1] + b[1]) / 2 if o == "X" else (a[0] + b[0]) / 2) for a, b, oo, _ in segs if oo == o)
    out = []
    for c in cs:
        if out and c - out[-1][-1] <= LINE_TOL:
            out[-1].append(c)
        else:
            out.append([c])
    return [float(np.mean(x)) for x in out]


def layout_agreement(arm_segs, eng_segs):
    ta, ha = _covered(arm_segs, eng_segs, MATCH_TOL)
    te, he = _covered(eng_segs, arm_segs, MATCH_TOL)
    P = ha / ta if ta else None
    R = he / te if te else None
    F = 2 * P * R / (P + R) if P and R else 0.0
    lr = {}
    for o in ("X", "Y"):
        le, la = _lines(eng_segs, o), _lines(arm_segs, o)
        lr[o] = sum(any(abs(x - y) <= LINE_TOL for y in la) for x in le) / len(le) if le else None
    return dict(sw_len_m=round(ta, 2), sw_prec=P, sw_rec=R, sw_f1=F, line_rec_X=lr["X"], line_rec_Y=lr["Y"])


def shear_distribution_distance(arm, eng, size):
    """1-D Wasserstein distance between the base-shear distributions over wall lines, / plan size."""
    from scipy.stats import wasserstein_distance
    out = {}
    for d, s in (("X", size[1]), ("Y", size[0])):
        A, B = arm.get(f"line_shear_{d}") or [], eng.get(f"line_shear_{d}") or []
        A = [(c, v) for c, v in A if v > 0]; B = [(c, v) for c, v in B if v > 0]
        if A and B and s > 0:
            out[f"shear_emd_{d}"] = wasserstein_distance([c for c, _ in A], [c for c, _ in B],
                                                         [v for _, v in A], [v for _, v in B]) / s
            on = sum(v for c, v in A if any(abs(c - c2) <= LINE_TOL for c2, _ in B))
            out[f"shear_on_eng_lines_{d}"] = on / max(sum(v for _, v in A), 1e-12)
    return out


# ----------------------------------------------------------------------------------------------------------------
# one drawing
# ----------------------------------------------------------------------------------------------------------------

def run_one(uid):
    import cv2
    key = key_of(uid)
    root = os.path.join(OUT, key); os.makedirs(root, exist_ok=True)
    recp = os.path.join(root, "record.json")
    if os.path.exists(recp):
        return json.load(open(recp))
    w = lambda *f: os.path.join(root, *f)  # noqa: E731
    rec = dict(uid=uid, key=key)
    t0 = time.time()
    try:
        wall, swm = masks(uid)
        cv2.imwrite(w("wall_mask.png"), wall); cv2.imwrite(w("sw_mask.png"), swm)
        sh(["stages/stage_2/stage_2.py", "-i", w("wall_mask.png"), "-o", w("floor_output.json"), "-v", w("floor_vis.png"),
            "--scale", "0.01", "--calibrate"])   # StructGAN scale differs per drawing: calibrate (--scale is used as is otherwise)
        F = json.load(open(w("floor_output.json")))
        rec["scale_factor"] = F.get("scale_autocalibrated_factor", 1.0)
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        # visualisations go to the run folder (os.devnull would become "nul.png" in the repository)
        vis = lambda arm: ["-v", w(arm, "enrich_vis.png"), "--pred-vis", w(arm, "pred_vis.png"),  # noqa: E731
                           "--graph-vis", w(arm, "graph_vis.png"), "--sw-threshold", "0.10"]
        for arm, extra in (("D", []), ("R", ["--gnn-model", ""]), ("L", ["--sw-selection", "legacy"])):
            os.makedirs(w(arm), exist_ok=True)
            sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w(arm, "floor_enriched.json")]
               + vis(arm) + extra)
        ED = json.load(open(w("D", "floor_enriched.json")))
        EE, info = engineer_layout(ED, swm, wall)
        rec["engineer"] = info
        for arm in ("E", "E2"):
            os.makedirs(w(arm), exist_ok=True)
            json.dump(EE, open(w(arm, "floor_enriched.json"), "w"))
        target = max(0.002, (info["ratio_x"] + info["ratio_y"]) / 2)
        rec["matched_target"] = round(target, 5)
        os.makedirs(w("M"), exist_ok=True)
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("M", "floor_enriched.json"),
            "--sw-target-ratio", f"{target:.5f}"] + vis("M"))
        sys.path.insert(0, os.path.join(EXP, "ws_b")); sys.path.insert(0, os.path.join(REPO, "tools"))
        import ws_b, opensees_check as oc
        res = {}
        for arm in ARMS:
            m, s = w(arm, "model_fem.json"), w(arm, "sanity.json")
            r = dict()
            try:
                sh(["etabs/export.py", "-i", w(arm, "floor_enriched.json"), "-o", m, "--stories", str(STOREYS),
                    "--floor-height", str(STOREY_H)] + EXPORT_EXTRA.get(arm, []))
                sh(["etabs/sanity.py", "-i", m, "-o", s])
                S = json.load(open(s))
                r.update(score=S.get("score"), checks={c["name"]: c["status"] for c in S.get("checks", [])})
                r.update(ws_b.model_metrics(m, n_storeys=STOREYS))
                with contextlib.redirect_stdout(io.StringIO()):
                    so = oc.analyse(m, **CHECK)
                    sc = oc.analyse(m, **dict(CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False, line_shears=False))
                keep = ("ok", "n_float_members", "T1", "T_X", "T_Y", "mode_dir", "roof_drift_X", "roof_drift_Y",
                        "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc", "torsion_ratio_Y_acc",
                        "wall_shear_share_X", "wall_shear_share_Y", "line_shear_X", "line_shear_Y", "W_seismic_kN",
                        "max_beam_mid_mm", "n_hanging_nodes", "floor_area_m2")
                r.update({k: so.get(k) for k in keep})
                r.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y")})
                M_ = json.load(open(m))
                r["n_cols"] = sum(1 for f in M_["frame_members"] if f["type"] == "column" and f["story"] == 0)
                segs = sw_segments(m)
                A = (so.get("floor_area_m2") or 0) / STOREYS
                for o in ("X", "Y"):
                    r[f"sw_ratio_{o}"] = sum(float(np.hypot(*(b - a))) * t for a, b, oo, t in segs if oo == o) / A if A else None
                r["_segs"] = segs
            except Exception as e:  # noqa: BLE001
                r["error"] = repr(e)[-500:]
            res[arm] = r
        # plan size for the distribution distance
        allp = np.array([[p["x"], p["y"]] for wl in ED["walls"] if not wl.get("rejected") for p in wl["points"]])
        size = allp.max(0) - allp.min(0)
        eng = res["E2"]
        for arm in ARMS:
            r = res[arm]
            if arm != "E2" and "_segs" in r and "_segs" in eng:
                r.update(layout_agreement(r["_segs"], eng["_segs"]))
                r.update(shear_distribution_distance(r, eng, size))
        for r in res.values():
            r.pop("_segs", None)
        rec["arms"] = res
        rec["plan_size_m"] = [round(float(x), 2) for x in size]
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-800:]
    rec["seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, os.path.join(EXP, "ws_b"))
    import ws_b
    json.dump(ws_b._jsonable(rec), open(recp, "w"), indent=1, default=str)
    return rec


def all_uids():
    F = json.load(open(os.path.join(EXP, "ws_d", "folds.json")))
    return sorted(x["uid"] for fold in F["folds"].values() for x in fold)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        run_one(sys.argv[2])
        sys.exit(0)
    # each drawing in its own process: a native crash (OpenSees) or a memory error loses that drawing only
    from concurrent.futures import ThreadPoolExecutor
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    uids = sys.argv[2:] or all_uids()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); n = 0

    def launch(uid):
        recp = os.path.join(OUT, key_of(uid), "record.json")
        if os.path.exists(recp) and not json.load(open(recp)).get("error"):
            return json.load(open(recp))
        if os.path.exists(recp):
            os.remove(recp)
        p = subprocess.run([PY, os.path.abspath(__file__), "--one", uid], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if os.path.exists(recp):
            return json.load(open(recp))
        rec = dict(uid=uid, key=key_of(uid), error=f"worker exit {p.returncode}: " + (p.stderr or "")[-400:])
        os.makedirs(os.path.dirname(recp), exist_ok=True)
        json.dump(rec, open(recp, "w"), indent=1)
        return rec

    with ThreadPoolExecutor(jobs) as ex:
        for rec in ex.map(launch, uids):
            n += 1
            print(f"{n}/{len(uids)} {rec['uid']} {'ERROR ' + rec['error'][-200:] if rec.get('error') else ''}"
                  f" {time.time() - t0:.0f}s", flush=True)
