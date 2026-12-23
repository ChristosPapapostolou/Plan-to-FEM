# -*- coding: utf-8 -*-
"""MSD corpus runs: export the stored Stage-4 outputs (PLAN2FEM_ENR, 4 storeys) with a column-system variant,
then coherence check, OpenSees solve and column metrics.  Stages 2-4 are not rerun.

  python ws_b_msd.py <variant> <ids.txt|all> <jobs> [export args]
Output: ws_b/msd_<variant>/<id>.json (one record per plan) and msd_<variant>.csv
"""
from __future__ import annotations
import contextlib, csv, importlib.util, io, json, logging, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
ENR = os.environ.get("PLAN2FEM_ENR", os.path.join(os.path.dirname(HERE), "msd_full", "enriched_true_new"))
STOREYS = 4
_M = {}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def _init():
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, os.path.join(REPO, "etabs")); sys.path.insert(0, os.path.join(REPO, "tools")); sys.path.insert(0, HERE)
    _M["X"] = _load("export", os.path.join(REPO, "etabs", "export.py"))
    _M["SN"] = _load("sanity", os.path.join(REPO, "etabs", "sanity.py"))
    # PLAN2FEM_CHECKER: solve with another opensees_check.py than the repository's (exporter unchanged)
    _M["O"] = _load("opensees_check", os.environ.get("PLAN2FEM_CHECKER", os.path.join(REPO, "tools", "opensees_check.py")))
    _M["W"] = _load("ws_b", os.path.join(HERE, "ws_b.py"))


def _main(mod, argv):
    old = sys.argv; sys.argv = ["x"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return mod.main()
    finally:
        sys.argv = old


def one(job):
    i, out_dir, extra = job
    rp = os.path.join(out_dir, f"{i}.json")
    if os.path.exists(rp):
        return
    w = os.path.join(out_dir, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    open(os.path.join(out_dir, "_w", f"{i}.started"), "w").close()
    m, s = os.path.join(w, "m.json"), os.path.join(w, "s.json")
    r = dict(id=i); t0 = time.time()
    try:
        _main(_M["X"], ["-i", os.path.join(ENR, f"{i}.json"), "-o", m, "--stories", str(STOREYS),
                        "--floor-height", "3.0"] + list(extra))
        _main(_M["SN"], ["-i", m, "-o", s])
        S = json.load(open(s))
        r.update(score=S["score"], n_fail=S["n_fail"], n_warn=S["n_warn"],
                 checks={c["name"]: c["status"] for c in S["checks"]})
        if S.get("torsion"):                      # EN 1998-1 torsional classification (reported, not scored)
            r["torsion_class"] = {k: v for k, v in S["torsion"].items() if k != "detail"}
        r.update(_M["W"].model_metrics(m, n_storeys=STOREYS))
        r["footprint"] = json.load(open(m)).get("metadata", {}).get("footprint")
        # PLAN2FEM_CHECK_KW: JSON dict of analyse() options (revision check, e.g. {"conform": true, "beam_sub": 4});
        # PLAN2FEM_CRACK_ALSO=1: a second solve with crack=0.5, its results under cr_*
        kw = json.loads(os.environ.get("PLAN2FEM_CHECK_KW", "{}") or "{}")
        with contextlib.redirect_stdout(io.StringIO()):
            so = _M["O"].analyse(m, **kw)
        r.update({k: so.get(k) for k in ("ok", "n_float_members", "max_uz_mm", "max_beam_mid_mm", "T1",
                                          "EC8_T1_walls", "wall_share_gravity", "equilibrium_err",
                                          "gwall_share_gravity", "gwall_shear_share_X", "gwall_shear_share_Y",
                                          "T_X", "T_Y", "max_beam_rel_mm", "min_span_over_defl", "roof_drift_X",
                                          "roof_drift_Y", "torsion_ratio_X", "torsion_ratio_Y", "torsion_ratio_X_acc",
                                          "torsion_ratio_Y_acc", "wall_shear_share_X", "wall_shear_share_Y",
                                          "n_hanging_nodes", "n_frame_splits", "W_seismic_kN", "n_cantilever_tips",
                                          "max_cantilever_tip_mm", "max_cantilever_len_m", "n_conform_tee_lines",
                                          "n_conform_wall_nodes") if k in so})
        if kw:
            r["check_kw"] = kw
        if os.environ.get("PLAN2FEM_CRACK_ALSO") == "1":
            with contextlib.redirect_stdout(io.StringIO()):
                sc = _M["O"].analyse(m, **dict(kw, crack=0.5, acc_ecc=0.0, audit_mesh=False))
            r.update({"cr_" + k: sc.get(k) for k in ("ok", "T1", "T_X", "T_Y", "max_uz_mm", "max_beam_mid_mm",
                                                      "max_beam_rel_mm", "roof_drift_X", "roof_drift_Y")})
        r["facade_walls"] = json.load(open(m)).get("metadata", {}).get("facade_walls")
    except Exception as e:  # noqa: BLE001
        r["error"] = repr(e)[-400:]
    r["seconds"] = round(time.time() - t0, 1)
    json.dump(_M["W"]._jsonable(r), open(rp + ".tmp", "w")); os.replace(rp + ".tmp", rp)


def collect(out_dir, csv_path):
    rows = [json.load(open(os.path.join(out_dir, f))) for f in os.listdir(out_dir) if f.endswith(".json")]
    flat = ["id", "score", "n_fail", "n_warn", "area_m2", "n_cols", "cols_per_100m2", "area_per_col", "nn_spacing",
            "n_400", "conc_m3_per_m2", "col_m3_per_m2", "ok", "n_float_members", "max_uz_mm", "max_beam_mid_mm",
            "T1", "EC8_T1_walls", "wall_share_gravity", "error", "T_X", "T_Y", "max_beam_rel_mm",
            "min_span_over_defl", "roof_drift_X", "roof_drift_Y", "torsion_ratio_X", "torsion_ratio_Y",
            "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "wall_shear_share_X", "wall_shear_share_Y",
            "n_hanging_nodes", "cr_ok", "cr_T1", "cr_T_X", "cr_T_Y", "cr_max_beam_mid_mm", "cr_roof_drift_X",
            "cr_roof_drift_Y"]
    checks = ["lateral_lines", "eccentricity", "beam_support", "slab_span", "column_continuity", "orphan_nodes"]
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(flat + checks + ["cols_by_source", "size_hist"])
        for r in sorted(rows, key=lambda r: r["id"]):
            wr.writerow([r.get(k) for k in flat] + [r.get("checks", {}).get(c) for c in checks]
                        + [json.dumps(r.get("cols_by_source", {})), json.dumps(r.get("size_hist", {}))])
    return rows


if __name__ == "__main__":
    variant, ids_arg, jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    extra = sys.argv[4:]
    ids = sorted(int(f[:-5]) for f in os.listdir(ENR) if f.endswith(".json")) if ids_arg == "all" \
        else [int(x) for x in open(ids_arg).read().split()]
    out_dir = os.path.join(HERE, f"msd_{variant}"); os.makedirs(os.path.join(out_dir, "_w"), exist_ok=True)
    t0 = time.time(); n = 0
    done = lambda i: os.path.exists(os.path.join(out_dir, f"{i}.json"))  # noqa: E731
    started = lambda i: os.path.exists(os.path.join(out_dir, "_w", f"{i}.started"))  # noqa: E731

    def run_pool(todo, workers):
        """Returns False if a worker died (a native crash, e.g. in OpenSees).  multiprocessing.Pool waits
        forever for the tasks of a dead worker; ProcessPoolExecutor raises BrokenProcessPool instead."""
        global n
        try:
            with ProcessPoolExecutor(workers, initializer=_init) as ex:
                for f in as_completed([ex.submit(one, (i, out_dir, extra)) for i in todo]):
                    f.result(); n += 1
                    if n % 100 == 0:
                        print(f"{n}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
            return True
        except BrokenProcessPool:
            return False

    todo = [i for i in ids if not done(i)]
    while todo:
        if run_pool(todo, jobs):
            break
        # plans in flight when the pool broke: rerun one at a time so the crashing plan is identified
        for i in [i for i in ids if started(i) and not done(i)]:
            if not run_pool([i], 1) and not done(i):
                print(f"plan {i}: worker crashed", flush=True)
                json.dump(dict(id=i, error="worker crashed (native)"), open(os.path.join(out_dir, f"{i}.json"), "w"))
        todo = [i for i in ids if not done(i)]
    rows = collect(out_dir, os.path.join(HERE, f"msd_{variant}.csv"))
    print(f"done {len(rows)} plans in {time.time() - t0:.0f}s; errors: {sum(1 for r in rows if r.get('error'))}")
