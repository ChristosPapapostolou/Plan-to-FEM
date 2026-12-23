"""Plan-to-FEM on the plans P01-P10 (CubiCasa5K test), two arms:

  image : the deployed chain from the drawing: Stage 1 (wall segmentation of F1_scaled.png) -> Stage 2 (default
          10 mm/px prior + automatic scale calibration) -> consolidate -> Stage 4 -> export -> sanity -> OpenSees
  gt    : the same chain from the annotated walls: wall mask rasterized from model.svg on the F1_scaled canvas
          (1 px = 1 cm) -> Stage 2 -> ...   (isolates the effect of Stage 1)

Export: revision defaults (coarse grid, footprint slab, facade infill, merged beams, EC2 C30/37), 3 storeys x 3.0 m.
OpenSees: revision check (conform, 4 elements per beam, accidental eccentricity 0.05, mesh
audit) and a second solve with cracked stiffness 0.5.

Outputs per plan and arm in runs/<code>_<arm>/; summary in pipeline_summary.csv / .json; layout plots in the
plan's metric frame (origin at the lower-left corner of the annotated walls) in runs/<code>_<arm>/layout.png.
"""
import csv, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
PY = sys.executable
WSB = os.path.join(os.path.dirname(HERE), "ws_b")
sys.path.insert(0, HERE)
STOREYS, STOREY_H = 3, 3.0
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True)
# P10_SCALE=1: pass the known drawing scale to Stage 2 (the scale is a user input), and write to
# runs_scaled/ and pipeline_summary_scaled.*; P10_MASKS=<dir>: reuse Stage-1 masks from <dir>/<code>_image/.
SCALED = os.environ.get("P10_SCALE") == "1"
RUNS = "runs_scaled" if SCALED else "runs"
SUFFIX = "_scaled" if SCALED else ""
# P10_GT_LABEL=wall_minus_openings: the gt arm (and the Stage-1 IoU) use the annotated walls with the door and window
# polygons removed, the label of the retrained Stage 1; outputs get the extra suffix _gtmo.
GT_LABEL = os.environ.get("P10_GT_LABEL", "wall")
if GT_LABEL == "wall_minus_openings":
    RUNS += "_gtmo"; SUFFIX += "_gtmo"


def sh(cmd, timeout=1800):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(" ".join(cmd[:1]) + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


def gt_mask(folder, path):
    """Filled wall polygons of the annotation on the F1_scaled canvas (the Stage-1 training labels)."""
    import cv2
    import build_package as bp
    d, items, _ = bp.parse(folder)
    img = cv2.imread(os.path.join(d, "F1_scaled.png"))
    m = np.zeros(img.shape[:2], np.uint8)
    for h, _, P in items:
        if h == "Wall":
            cv2.fillPoly(m, [np.round(P).astype(np.int32)], 255)
    if GT_LABEL == "wall_minus_openings":
        for h, _, P in items:
            if h in ("Door", "Window"):
                cv2.fillPoly(m, [np.round(P).astype(np.int32)], 0)
    cv2.imwrite(path, m)
    return m


def iou(a, b):
    a, b = a > 127, b > 127
    return float((a & b).sum() / max((a | b).sum(), 1))


def run_one(job):
    code, folder, arm, scale = job
    import cv2
    import build_package as bp
    out = os.path.join(HERE, RUNS, f"{code}_{arm}"); os.makedirs(out, exist_ok=True)
    w = lambda f: os.path.join(out, f)  # noqa: E731
    rec = dict(code=code, folder=folder, arm=arm)
    t0 = time.time()
    try:
        d = os.path.join(bp.ROOT, folder.strip("/").replace("/", os.sep))
        gt = gt_mask(folder, w("gt_mask.png"))
        if arm == "image":
            src = os.path.join(os.environ.get("P10_MASKS", ""), f"{code}_image", "output_mask.png")
            if not os.path.exists(w("output_mask.png")) and os.environ.get("P10_MASKS") and os.path.exists(src):
                import shutil; shutil.copy2(src, w("output_mask.png"))
            if not os.path.exists(w("output_mask.png")):
                sh(["stages/stage_1/stage_1.py", "-i", os.path.join(d, "F1_scaled.png"), "--out-dir", out])
            pm = cv2.imread(w("output_mask.png"), cv2.IMREAD_GRAYSCALE)
            if pm.shape != gt.shape:
                pm = cv2.resize(pm, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            rec["stage1_wall_iou"] = round(iou(pm, gt), 4)
            mask = w("output_mask.png")
        else:
            mask = w("gt_mask.png")
        sh(["stages/stage_2/stage_2.py", "-i", mask, "-o", w("floor_output.json"), "-v", w("floor_vis.png")]
           + (["--scale", str(scale)] if SCALED else []))
        F = json.load(open(w("floor_output.json")))
        rec["scale_m_per_px"] = F.get("scale_m_per_px"); rec["scale_factor"] = F.get("scale_autocalibrated_factor", 1.0)
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--pred-vis", w("floor_predictions_vis.png"),
            "--graph-vis", w("gnn_graph_vis.png"), "--sw-threshold", "0.10"])
        sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(STOREYS),
            "--floor-height", str(STOREY_H)])
        sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
        S = json.load(open(w("sanity_report.json")))
        rec.update(score=S.get("score"), checks={c["name"]: c["status"] for c in S.get("checks", [])})
        sys.path.insert(0, WSB); sys.path.insert(0, os.path.join(REPO, "tools"))
        import ws_b, opensees_check as oc
        rec.update(ws_b.model_metrics(w("model_fem.json")))
        so = oc.analyse(w("model_fem.json"), **CHECK)
        sc = oc.analyse(w("model_fem.json"), **dict(CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False))
        keep = ("ok", "n_float_members", "T1", "T_X", "T_Y", "max_beam_mid_mm", "max_beam_rel_mm", "min_span_over_defl",
                "roof_drift_X", "roof_drift_Y", "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc",
                "torsion_ratio_Y_acc", "wall_shear_share_X", "wall_shear_share_Y", "n_hanging_nodes", "W_seismic_kN",
                "max_cantilever_tip_mm", "n_degenerate_shells")
        rec.update({k: so.get(k) for k in keep})
        rec.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y")})
        json.dump(ws_b._jsonable(dict(gross=so, cracked=sc)), open(w("solve.json"), "w"), indent=1, default=str)
        layout_plot(code, folder, w("model_fem.json"), w("layout.png"), rec)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-600:]
    rec["seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, WSB)
    import ws_b
    rec = ws_b._jsonable(rec)
    json.dump(rec, open(w("record.json"), "w"), indent=1, default=str)
    return rec


def layout_plot(code, folder, model, path, rec):
    """Storey-1 structure over the plan sheet, in the plan's metric frame (origin = lower-left of annotated walls)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import build_package as bp
    d, items, _ = bp.parse(folder)
    sel = {r["code"]: r for r in csv.DictReader(open(os.path.join(HERE, "selection.csv"), encoding="utf-8"))}
    scale = float(sel[code]["scale_m_per_px"])
    W = np.vstack([P for h, _, P in items if h == "Wall"]) * scale
    x0, y1 = W[:, 0].min(), W[:, 1].max()
    k = float(rec.get("scale_factor") or 1.0)
    # exporter frame: image px * 0.01 * k, y down  ->  the plan's metric frame
    to = lambda x, y: ((np.asarray(x) / k) * (scale / 0.01) - x0, y1 - (np.asarray(y) / k) * (scale / 0.01))  # noqa: E731
    M = json.load(open(model))
    nd = {n["id"]: (n["x"], n["y"], n["z"]) for n in M["nodes"]}
    img = np.asarray(Image.open(os.path.join(d, "F1_scaled.png")).convert("L"))
    H, Wd = img.shape
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(img, cmap="gray", alpha=0.45, extent=[-x0, Wd * scale - x0, y1 - H * scale, y1])
    z1 = min(s["z_top"] for s in M["stories"])
    for wp in M.get("wall_panels", []):
        P = np.array([nd[n] for n in wp["nodes"]])
        if abs(P[:, 2].min()) > 1e-3:
            continue
        b = P[np.isclose(P[:, 2], P[:, 2].min())]
        X, Y = to(b[:, 0], b[:, 1])
        ax.plot(X, Y, color="#c0392b" if wp.get("is_shear_wall", True) else "#999", lw=3.5, solid_capstyle="butt")
    for f in M["frame_members"]:
        a, b = nd[f["start_node"]], nd[f["end_node"]]
        if f["type"] == "beam" and abs(a[2] - z1) < 1e-3:
            X, Y = to([a[0], b[0]], [a[1], b[1]])
            ax.plot(X, Y, color="#1d5aa6", lw=0.8, alpha=0.8)
        if f["type"] == "column" and f.get("story") == 0:
            X, Y = to([a[0]], [a[1]])
            ax.plot(X, Y, "s", color="#111", ms=6)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.2)
    ax.set_xlim(-1, np.ptp(W[:, 0]) + 1); ax.set_ylim(-1, np.ptp(W[:, 1]) + 1)
    ax.set_title(f"{code} {rec['arm']}: walls (red), columns (black), storey-1 beams (blue) · "
                 f"score {rec.get('score')} · T1 {rec.get('T1') or float('nan'):.3f} s", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    sel = list(csv.DictReader(open(os.path.join(HERE, "selection.csv"), encoding="utf-8")))
    jobs = [(r["code"], r["folder"], arm, float(r["scale_m_per_px"])) for r in sel for arm in ("image", "gt")]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with ProcessPoolExecutor(n) as ex:
        recs = list(ex.map(run_one, jobs))
    keys = sorted({k for r in recs for k in r if not isinstance(r[k], dict)}, key=lambda k: (k not in ("code", "arm"), k))
    with open(os.path.join(HERE, f"pipeline_summary{SUFFIX}.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(recs)
    json.dump(recs, open(os.path.join(HERE, f"pipeline_summary{SUFFIX}.json"), "w"), indent=1, default=str)
    for r in recs:
        print(r["code"], r["arm"], r.get("error", "")[:200] or
              f"IoU {r.get('stage1_wall_iou', '-')} k {r.get('scale_factor')} score {r.get('score')} cols {r.get('n_cols')} "
              f"T1 {r.get('T1')} crT1 {r.get('cr_T1')} float {r.get('n_float_members')} {r['seconds']}s")


if __name__ == "__main__":
    main()
