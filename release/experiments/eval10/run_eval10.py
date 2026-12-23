"""Stages 2-5 on the ten real-project plans (eval10/images), live repository with the revision defaults.

Stage 1 is taken from eval10/stage1/<plan>/output_mask.png (raw mask, as the pipeline uses).
Two scale arms:
  estimated : Stage 2 as published (assumed 10 mm/px, then the wall-thickness auto-calibration)
  true      : the known scale supplied, --scale 0.020 (used as is)
Per plan: Stage 2 -> consolidate -> Stage 4 (--sw-threshold 0.10) -> export (revision defaults) -> sanity checks
(incl. the EN 1998-1 torsional classification) -> metrics -> OpenSees revision check (conform, 4 elements per
beam, accidental eccentricity 0.05 L, mesh audit) and a cracked solve (0.5).
Storeys: the real number of storeys above ground (basements not modelled), 3.0 m each.

  python run_eval10.py [jobs]        -> eval10/runs/<arm>/<plan>/, eval10/runs/summary.csv, RESULTS.md
"""
import contextlib, csv, io, json, os, subprocess, sys, time  # noqa: E401
from multiprocessing import Pool

REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
PY = sys.executable
TRUE_SCALE = 0.020
STOREYS = {"houseA": 2, "houseB": 2, "apartment": 3, "villa": 1}
ARMS = {"estimated": [], "true": ["--scale", str(TRUE_SCALE)]}
CHECK = dict(conform=True, beam_sub=4, acc_ecc=0.05, audit_mesh=True)


def sh(cmd, timeout=1800):
    p = subprocess.run([PY] + cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError(cmd[0] + " failed:\n" + (p.stderr or p.stdout)[-1500:])
    return p.stdout


def one(job):
    arm, plan = job
    d = os.path.join(HERE, "runs", arm, plan); os.makedirs(d, exist_ok=True)
    w = lambda f: os.path.join(d, f)  # noqa: E731
    if os.path.exists(w("record.json")):
        return None
    n_st = STOREYS[plan.split("_")[2]]
    rec = dict(plan=plan, arm=arm, storeys=n_st); t0 = time.time()
    try:
        sh(["stages/stage_2/stage_2.py", "-i", os.path.join(HERE, "stage1", plan, "output_mask.png"),
            "-o", w("floor_output.json"), "-v", w("floor_vis.png")] + ARMS[arm])
        f2 = json.load(open(w("floor_output.json")))
        rec.update(scale_m_per_px=f2.get("scale_m_per_px"), scale_factor=f2.get("scale_autocalibrated_factor", 1.0),
                   n_walls_stage2=len([x for x in f2.get("walls", []) if not x.get("rejected")]))
        sh(["stages/stage_2/consolidate.py", "-i", w("floor_output.json"), "-o", w("floor_consolidated.json")])
        sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
            "-v", w("enrich_vis.png"), "--pred-vis", w("floor_predictions_vis.png"),
            "--graph-vis", w("gnn_graph_vis.png"), "--sw-threshold", "0.10"])
        rec["sw_selection"] = json.load(open(w("floor_enriched.json"))).get("sw_selection")
        sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(n_st),
            "--floor-height", "3.0"])
        sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
        S = json.load(open(w("sanity_report.json")))
        rec.update(score=S["score"], checks={c["name"]: c["status"] for c in S["checks"]},
                   torsion={k: v for k, v in (S.get("torsion") or {}).items() if k != "detail"})
        sys.path[:0] = [os.path.join(REPO, "tools"), os.path.join(EXP, "ws_b")]
        import ws_b, opensees_check  # noqa: E401,F401
        rec.update(ws_b.model_metrics(w("model_fem.json"), n_storeys=n_st, storey_h=3.0))
        rec["footprint"] = json.load(open(w("model_fem.json"))).get("metadata", {}).get("footprint")
        with contextlib.redirect_stdout(io.StringIO()):
            so = opensees_check.analyse(w("model_fem.json"), **CHECK)
            sc = opensees_check.analyse(w("model_fem.json"), **dict(CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False))
        keep = ("ok", "n_float_members", "max_uz_mm", "max_beam_mid_mm", "T1", "T_X", "T_Y", "EC8_T1_walls",
                "wall_share_gravity", "wall_shear_share_X", "wall_shear_share_Y", "roof_drift_X", "roof_drift_Y",
                "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "W_seismic_kN",
                "equilibrium_err", "n_hanging_nodes")
        rec.update({k: so.get(k) for k in keep})
        rec.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y")})
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-800:]
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(ws_b._jsonable(rec) if "ws_b" in sys.modules else rec, open(w("record.json"), "w"), indent=1, default=str)
    return arm, plan, rec.get("error", "ok")[:80], rec["seconds"]


def summary():
    rows = []
    for arm in ARMS:
        for plan in sorted(os.listdir(os.path.join(HERE, "runs", arm))):
            rp = os.path.join(HERE, "runs", arm, plan, "record.json")
            if os.path.exists(rp):
                rows.append(json.load(open(rp)))
    cols = ["arm", "plan", "storeys", "error", "scale_m_per_px", "scale_factor", "area_m2", "score", "n_cols",
            "cols_per_100m2", "area_per_col", "nn_spacing", "conc_m3_per_m2", "T1", "cr_T1", "EC8_T1_walls",
            "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "n_float_members", "max_uz_mm"]
    with open(os.path.join(HERE, "runs", "summary.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(cols + ["r_over_ls", "flexible", "sw_ratio", "checks"])
        for r in rows:
            sel = r.get("sw_selection") or {}
            wr.writerow([r.get(c) for c in cols] + [(r.get("torsion") or {}).get("r_over_ls"),
                                                    (r.get("torsion") or {}).get("flexible"),
                                                    sel.get("ratio_used") or sel.get("ratio"), json.dumps(r.get("checks"))])
    return rows


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    plans = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, "images")) if f.endswith(".png"))
    todo = [(a, p) for a in ARMS for p in plans]
    with Pool(jobs) as pool:
        for res in pool.imap_unordered(one, todo):
            if res:
                print(*res, flush=True)
    summary()
    print("DONE", flush=True)
