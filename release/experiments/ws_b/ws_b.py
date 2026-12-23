# -*- coding: utf-8 -*-
"""Column-system experiment driver: export variants on the ten evaluation plans (and MSD samples).

  python ws_b.py cache                         # Stages 1-4 once per plan -> _cache/<plan>/
  python ws_b.py run <variant> [export args]   # Stage 5 + coherence + OpenSees + metrics -> <variant>/
  python ws_b.py compare <variant> ...         # side-by-side summary table

Stages 1-4 are deterministic and identical across variants, so they run once; only the exporter
changes between variants.  Metrics are computed from the exported model_fem.json alone.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
import numpy as np

REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(REPO, "images")
CACHE = os.environ.get("WSB_CACHE", os.path.join(HERE, "_cache"))
PY = sys.executable
STOREYS, STOREY_H = 3, 3.0


def sh(cmd, timeout=900):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(" ".join(cmd[:1]) + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


def plans():
    if os.path.isdir(IMAGES):
        return sorted(os.path.splitext(f)[0] for f in os.listdir(IMAGES) if f.endswith(".png"))
    return sorted(d for d in os.listdir(CACHE) if os.path.isdir(os.path.join(CACHE, d)))


# ----------------------------------------------------------------------------- Stages 1-4
def build_cache(only=None):
    for stem in plans():
        if only and only not in stem:
            continue
        d = os.path.join(CACHE, stem); os.makedirs(d, exist_ok=True)
        w = lambda f: os.path.join(d, f)  # noqa: E731
        if os.path.exists(w("floor_enriched.json")):
            print(f"  {stem}: cached"); continue
        t0 = time.time()
        sh(["stages/stage_1/stage_1.py", "-i", os.path.join(IMAGES, stem + ".png"), "--out-dir", d])
        sh(["stages/stage_2/stage_2.py", "-i", w("output_mask.png"), "-o", w("floor_output.json"),
            "-v", w("floor_vis.png")])
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--pred-vis", w("floor_predictions_vis.png"),
            "--graph-vis", w("gnn_graph_vis.png"), "--sw-threshold", "0.10"])
        print(f"  {stem}: stages 1-4 in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- metrics
def poly_area(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def model_metrics(path, n_storeys=STOREYS, storey_h=STOREY_H):
    M = json.load(open(path))
    nid = {n["id"]: np.array([n["x"], n["y"], n["z"]], float) for n in M["nodes"]}
    colsec = {s["name"]: s for s in M.get("column_sections", [])}
    beamsec = {s["name"]: s for s in M.get("beam_sections", [])}
    slabs0 = [s for s in M.get("slabs", []) if s.get("story") == 0]
    area = sum(poly_area([nid[i][:2] for i in s["nodes"]]) for s in slabs0) if slabs0 else float("nan")

    cols0 = [f for f in M["frame_members"] if f["type"] == "column" and f.get("story") == 0]
    xy = np.array([nid[f["start_node"]][:2] for f in cols0]) if cols0 else np.zeros((0, 2))
    if len(xy) > 1:
        D = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(D, np.inf)
        nn = float(np.median(D.min(axis=1)))
    else:
        nn = float("nan")
    by_src, size_by_src, trib_by_src = {}, {}, {}
    for f in cols0:
        s = f.get("source", "?")
        by_src[s] = by_src.get(s, 0) + 1
        b = float(colsec.get(f["section"], {}).get("width_m", 0.4))
        size_by_src.setdefault(s, []).append(round(b * 1000))
        if "trib_area_m2" in f:
            trib_by_src.setdefault(s, []).append(f["trib_area_m2"])
    sizes = [round(float(colsec.get(f["section"], {}).get("width_m", 0.4)) * 1000) for f in cols0]

    v_col = v_beam = v_wall = v_slab = 0.0
    for f in M["frame_members"]:
        a, b = nid.get(f["start_node"]), nid.get(f["end_node"])
        if a is None or b is None:
            continue
        L = float(np.linalg.norm(b - a))
        if f["type"] == "column":
            s = colsec.get(f["section"], {}); v_col += float(s.get("width_m", .4)) * float(s.get("depth_m", .4)) * L
        else:
            s = beamsec.get(f["section"], {}); v_beam += float(s.get("width_m", .3)) * float(s.get("depth_m", .5)) * L
    wl0 = gl0 = v_mas = 0.0
    masonry_secs = {w["name"] for w in M.get("wall_sections", []) if w.get("material") == "MASONRY"}
    for wp in M.get("wall_panels", []):
        ns = [nid[i] for i in wp["nodes"]]
        P2 = [n[:2] for n in ns]
        L = max(float(np.linalg.norm(P2[a] - P2[b])) for a in range(len(P2)) for b in range(a + 1, len(P2)))
        h = abs(float(ns[2][2] - ns[0][2])) or storey_h
        if wp.get("section") in masonry_secs:   # masonry facade infill: not RC concrete
            v_mas += float(wp.get("thickness_m", 0.15)) * L * h
        else:
            v_wall += float(wp.get("thickness_m", 0.15)) * L * h
        if wp.get("story") == 0:
            if wp.get("role") == "gravity":
                gl0 += L
            else:
                wl0 += L
    for s in M.get("slabs", []):
        v_slab += float(s.get("thickness_m", 0.15)) * poly_area([nid[i][:2] for i in s["nodes"]])
    tot_area = area * n_storeys
    v = v_col + v_beam + v_wall + v_slab
    return dict(
        area_m2=round(area, 1), n_cols=len(cols0),
        cols_per_100m2=round(100 * len(cols0) / area, 1) if area else None,
        area_per_col=round(area / max(len(cols0), 1), 2), nn_spacing=round(nn, 2),
        cols_by_source=by_src,
        size_by_source={k: dict(zip(*np.unique(v_, return_counts=True))) for k, v_ in size_by_src.items()},
        n_400=sum(1 for s in sizes if s == 400), n_250=sum(1 for s in sizes if s == 250),
        size_hist={int(k): int(c) for k, c in zip(*np.unique(sizes, return_counts=True))} if sizes else {},
        trib_median_by_source={k: round(float(np.median(t)), 2) for k, t in trib_by_src.items()},
        conc_m3_per_m2=round(v / tot_area, 3), col_m3_per_m2=round(v_col / tot_area, 3),
        masonry_m3_per_m2=round(v_mas / tot_area, 3),
        vertical_m3_per_m2=round((v_col + v_wall) / tot_area, 3),
        share=dict(col=round(v_col / v, 3), beam=round(v_beam / v, 3), wall=round(v_wall / v, 3), slab=round(v_slab / v, 3)),
        wall_len_per_m2=round(wl0 / area, 3) if area else None,
        n_beams0=sum(1 for f in M["frame_members"] if f["type"] == "beam" and f.get("story") == 0),
        n_sw_panels=sum(1 for w in M.get("wall_panels", []) if w.get("story") == 0 and w.get("role") != "gravity"),
        gravity_wall_len_m=round(gl0, 2),
        n_gw_panels=sum(1 for w in M.get("wall_panels", []) if w.get("story") == 0 and w.get("role") == "gravity"),
    )


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


# ----------------------------------------------------------------------------- one variant
def run_variant(name, export_args, only=None, solve=True):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import opensees_check  # noqa: E402
    out_root = os.path.join(HERE, name); os.makedirs(out_root, exist_ok=True)
    rows = []
    for stem in plans():
        if only and only not in stem:
            continue
        d = os.path.join(out_root, stem); os.makedirs(d, exist_ok=True)
        enriched = os.path.join(CACHE, stem, "floor_enriched.json")
        model = os.path.join(d, "model_fem.json")
        t0 = time.time()
        sh(["etabs/export.py", "-i", enriched, "-o", model, "--stories", str(STOREYS),
            "--floor-height", str(STOREY_H)] + list(export_args))
        t_exp = time.time() - t0
        sh(["etabs/sanity.py", "-i", model, "-o", os.path.join(d, "sanity_report.json")])
        rep = json.load(open(os.path.join(d, "sanity_report.json")))
        row = dict(plan=stem, score=rep.get("score"), n_warn=rep.get("n_warn"), n_fail=rep.get("n_fail"),
                   checks={c["name"]: c["status"] for c in rep.get("checks", [])}, t_export_s=round(t_exp, 2))
        row.update(model_metrics(model))
        if solve:
            r = opensees_check.analyse(model)
            row.update({k: r.get(k) for k in ("ok", "n_float_members", "max_uz_mm", "max_beam_mid_mm", "T1",
                                              "T_X", "T_Y", "EC8_T1_walls", "wall_share_gravity",
                                              "gwall_share_gravity", "wall_shear_share_X", "wall_shear_share_Y",
                                              "gwall_shear_share_X", "gwall_shear_share_Y",
                                              "equilibrium_err")})
            json.dump(_jsonable(r), open(os.path.join(d, "solve.json"), "w"), indent=1, default=str)
        rows.append(_jsonable(row))
        print(f"  {stem:13s} score {row['score']:.3f} | cols {row['n_cols']:4d} "
              f"({row['cols_per_100m2']:5.1f}/100m2, {row['area_per_col']:5.1f} m2/col, nn {row['nn_spacing']:.2f} m) "
              f"| 400mm {row['n_400']:3d} | conc {row['conc_m3_per_m2']:.3f} | T1 {row.get('T1') or float('nan'):.3f}",
              flush=True)
    json.dump(rows, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    return rows


def compare(names):
    keys = [("score", "mean"), ("n_cols", "sum"), ("cols_per_100m2", "median"), ("area_per_col", "median"),
            ("nn_spacing", "median"), ("n_400", "sum"), ("conc_m3_per_m2", "median"), ("col_m3_per_m2", "median"),
            ("T1", "median"), ("max_uz_mm", "max"), ("n_float_members", "sum"), ("n_fail", "sum")]
    data = {n: json.load(open(os.path.join(HERE, n, "summary.json"))) for n in names}
    print(f"{'metric':22s}" + "".join(f"{n:>22s}" for n in names))
    for k, agg in keys:
        line = f"{k + ' (' + agg + ')':22s}"
        for n in names:
            v = [r.get(k) for r in data[n] if r.get(k) is not None]
            f = dict(mean=np.mean, sum=np.sum, median=np.median, max=np.max)[agg]
            line += f"{f(v):>22.3f}" if v else f"{'-':>22s}"
        print(line)
    for n in names:
        src = {}
        for r in data[n]:
            for s, c in r["cols_by_source"].items():
                src[s] = src.get(s, 0) + c
        print(f"  {n}: columns by source (storey 1, ten plans) {dict(sorted(src.items()))}")
        sz = {}
        for r in data[n]:
            for s, h in r["size_by_source"].items():
                for b, c in h.items():
                    sz.setdefault(s, {}); sz[s][b] = sz[s].get(b, 0) + c
        print(f"  {n}: sizes by source {json.dumps(sz, sort_keys=True)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cache":
        build_cache(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == "run":
        only = os.environ.get("WSB_ONLY")
        run_variant(sys.argv[2], sys.argv[3:], only=only, solve=os.environ.get("WSB_NOSOLVE") != "1")
    elif cmd == "compare":
        compare(sys.argv[2:])
