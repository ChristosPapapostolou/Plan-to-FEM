"""Stages 4-5 again on the stored Stage-2 outputs of the degradation sweep, with shear-wall selector variants.
  python stab_chain.py <variant> [workers]   ->  ../runs_stab_<variant>/<plan>/<cond>/record.json
Variants (extra Stage-4 arguments):"""
import json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); DEG = os.path.dirname(HERE)
sys.path.insert(0, DEG)
os.environ.setdefault("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))
import degrade_sweep as ds  # noqa: E402
# STAB_SRC: degradation runs whose Stage-2 outputs are reused (default "runs", the published-checkpoint masks;
# "runs_mo" for the deployed checkpoint). STAB_OUT: output prefix (default "runs_stab_").
SRC = os.environ.get("STAB_SRC", "runs"); OUTP = os.environ.get("STAB_OUT", "runs_stab_")
A = ["--sw-gnn-prior", "9", "--sw-run-gap", "0.30", "--sw-run-align", "0.20", "--sw-run-thickness", "wmean"]
VARIANTS = {"base": [], "A": A, "B": A + ["--sw-consensus", "32"], "C": A + ["--sw-consensus", "32", "--gnn-model", ""]}
CONDS = ["clean", "noise15", "noise35", "blur1", "blur2", "jpeg30", "jpeg10", "half", "scan_mild"]
__doc__ += "".join(f"\n  {k}: {' '.join(v) or '(defaults)'}" for k, v in VARIANTS.items())


def run_one(job):
    var, code, cond = job
    src = os.path.join(DEG, SRC, code, cond); out = os.path.join(DEG, f"{OUTP}{var}", code, cond)
    os.makedirs(out, exist_ok=True); w = lambda f: os.path.join(out, f)  # noqa: E731
    rec = {k: v for k, v in json.load(open(os.path.join(src, "record.json"))).items()
           if k in ("code", "folder", "cond", "scale_m_per_px", "stage1_wall_iou", "cl_precision", "cl_recall", "cl_f1",
                    "wall_len_m", "gt_wall_len_m", "principal_rot_deg")}
    rec["variant"] = var; t0 = time.time()
    try:
        shutil.copy(os.path.join(src, "floor_consolidated.json"), w("floor_consolidated.json"))
        ds.sh(["stages/stage_4/stage_4.py", "-i", w("floor_consolidated.json"), "-o", w("floor_enriched.json"),
               "-v", w("enrich_vis.png"), "--sw-threshold", "0.10"] + VARIANTS[var])
        ds.sh(["etabs/export.py", "-i", w("floor_enriched.json"), "-o", w("model_fem.json"), "--stories", str(ds.STOREYS),
               "--floor-height", str(ds.STOREY_H)])
        ds.sh(["etabs/sanity.py", "-i", w("model_fem.json"), "-o", w("sanity_report.json")])
        S = json.load(open(w("sanity_report.json")))
        rec.update(score=S.get("score"), checks={c["name"]: c["status"] for c in S.get("checks", [])})
        sys.path.insert(0, ds.WSB); sys.path.insert(0, os.path.join(ds.REPO, "tools"))
        import ws_b, opensees_check as oc
        rec.update(ws_b.model_metrics(w("model_fem.json")))
        if rec.get("area_m2"):
            rec["sw_ratio_X"], rec["sw_ratio_Y"] = (round(v, 3) for v in ds.sw_ratio(w("model_fem.json"), rec["area_m2"]))
        so = oc.analyse(w("model_fem.json"), **ds.CHECK)
        sc = oc.analyse(w("model_fem.json"), **dict(ds.CHECK, crack=0.5, acc_ecc=0.0, audit_mesh=False))
        for k in ("ok", "n_float_members", "T1", "T_X", "T_Y", "torsion_ratio_X_acc", "torsion_ratio_Y_acc",
                  "n_hanging_nodes", "W_seismic_kN"):
            rec[k] = so.get(k)
        for k in ("ok", "T1", "T_X", "T_Y", "roof_drift_X", "roof_drift_Y"):
            rec["cr_" + k] = sc.get(k)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-600:]
    rec["seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, ds.WSB)
    import ws_b
    json.dump(ws_b._jsonable(rec), open(w("record.json"), "w"), indent=1, default=str)
    return rec


def main():
    var = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    plans = sorted(os.listdir(os.path.join(DEG, SRC)))
    jobs = [(var, p, c) for p in plans for c in CONDS
            if not os.path.exists(os.path.join(DEG, f"{OUTP}{var}", p, c, "record.json"))]
    print(f"{var}: {len(jobs)} runs", flush=True); t0 = time.time(); k = 0
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(run_one, jobs):
            k += 1
            print(f"{k}/{len(jobs)} {r['code']} {r['cond']} " + (("ERROR " + r["error"][:150]) if r.get("error") else
                  f"cols {r.get('n_cols')} sw {r.get('sw_ratio_X')}/{r.get('sw_ratio_Y')} crT1 {r.get('cr_T1')}")
                  + f" [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
