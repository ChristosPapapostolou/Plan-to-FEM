"""Eccentricity check and shear-wall selection over the true-scale MSD corpus, both systems, no solve.

Per plan and system (new = msd_full/enriched_true_new, budget selector; pub = enriched_true_pub, legacy selector):

  selection  Re-run the shear-wall selector on the stored Stage-4 input (stripped enriched layout, principal frame, stored
       GNN scores) with two capture points patched into a copy of the selector source (the repository is not
       changed): before eccentricity balancing and after it. The re-run must reproduce the stored selection
       (`match`). Stiffness eccentricity, worst direction, fraction of the plan dimension, about the wall bounding-box
       centre (the selector's reference), for
         cand  all potential shear-wall piers (every non-partition pier; budget: longer than 4 b_w),
         pre   the selection before balancing (after the budget fill),
         post  the final selection,
       with flexural k ~ t L^3 and shear-flexible cantilever k (H = 4 x 3.0 m), t = the exported structural thickness.
  check Re-export the model (exporter of PLAN2FEM_SNAP, the code of the corpus runs; slab cover on: it adds
       columns, but
       it can split wall panels, so it stays on as in the corpus runs) and run etabs/sanity.check_eccentricity of the live repository with stiffness="flexural" (the check
       of the corpus runs; must reproduce the stored verdict) and "shear" (the revision check).

  PLAN2FEM_REPO=<live repo> python m4_corpus.py <jobs> [n]     -> m4/corpus/<arm>_<id>.json
"""
import contextlib, importlib.util, io, json, logging, os, sys, types
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
SNAP = os.environ.get("PLAN2FEM_SNAP", REPO)   # exporter of the corpus runs (see README, code versions)
OUT = os.path.join(HERE, os.environ.get("M4_OUT", "corpus"))
H_BUILDING = 12.0
PUB = ["--published-columns", "--slab-outline", "hull", "--facade-walls", "drop", "--keep-overlapping-beams",
       "--keep-overlapping-walls", "--concrete", "aci", "--sw-max-thickness", "0"]
ARMS = {"new": dict(src=os.path.join(EXP, "msd_full", "enriched_true_new"), extra=[],
                    final=os.path.join(EXP, "ws_b", "msd_full_true_new_final"), sel=dict(selection="budget",
                    target_sw_ratio=0.01)),
        "pub": dict(src=os.path.join(EXP, "msd_full", "enriched_true_pub"), extra=PUB,
                    final=os.path.join(EXP, "ws_b", "msd_full_true_published_final"), sel=dict(selection="legacy",
                    target_sw_ratio=0.02))}
CAPTURE = [  # (anchor line, line inserted before it)
    ("        # -- eccentricity balancing (ACT on it, not just report it) ---------\n",
     "        self._m19 = dict(runs=list(runs), pre=list(selected_runs.values()))\n"),
    ("        selected: dict[str, dict] = {}\n",
     "        self._m19.update(post=list(selected_runs.values()), mid=plan_mid, size=plan_size)\n"),
    ("        # eccentricity balancing as in the legacy selector, within max_overshoot x budget per direction\n",
     "        self._m19 = dict(runs=list(runs), pre=list(selected_runs.values()))\n"),
    ("        # torsional radius vs radius of gyration (EN 1998-1 4.2.3.2(6)), k ~ t_struct L^3 per pier\n",
     "        self._m19.update(post=list(selected_runs.values()), mid=plan_mid, size=plan_size)\n"),
]
_M = {}


def _load(name, path, patch=None):
    if patch is None:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
    src = open(path, encoding="utf-8").read()            # universal newlines
    for anchor, line in patch:
        assert src.count(anchor) == 1, anchor
        src = src.replace(anchor, line + anchor)
    m = types.ModuleType(name); m.__file__ = path; sys.modules[name] = m
    exec(compile(src, path, "exec"), m.__dict__)
    return m


def _init():
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, os.path.join(SNAP, "etabs")); sys.path.insert(0, os.path.join(SNAP, "tools"))
    sys.path.insert(0, os.path.join(SNAP, "stages", "stage_4"))
    _M["S4"] = _load("stage_4_m19", os.path.join(SNAP, "stages", "stage_4", "stage_4.py"), CAPTURE)
    _M["X"] = _load("export", os.path.join(SNAP, "etabs", "export.py"))
    _M["SN"] = _load("sanity_live", os.path.join(REPO, "etabs", "sanity.py"))
    sys.path.insert(0, os.path.join(EXP, "ws_b"))
    from reselect import strip
    _M["strip"] = strip


def _k(L, t, kind):
    if kind == "flex":
        return t * L ** 3
    return 1.0 / (4.0 * H_BUILDING ** 3 / (t * L ** 3) + 3.0 * H_BUILDING / (t * L))


def _ecc(gs, mid, size, tfun, kind):
    """Worst-direction stiffness eccentricity (fraction of plan dimension) and per direction; None if empty."""
    out = {}
    for orient, ax, key in (("H", 1, "y"), ("V", 0, "x")):
        sv = [g for g in gs if g["orient"] == orient]
        if not sv:
            continue
        k = np.array([_k(g["len"], tfun(g["t"]), kind) for g in sv])
        out[key] = abs(float(np.average([g["c"][ax] for g in sv], weights=k)) - mid[ax]) / size[ax]
    return (max(out.values()) if out else None), out


def one(job):
    arm, i = job
    rp = os.path.join(OUT, f"{arm}_{i}.json")
    if os.path.exists(rp):
        return None
    A = ARMS[arm]; S4 = _M["S4"]
    rec = dict(id=i, arm=arm)
    try:
        E = json.load(open(os.path.join(A["src"], f"{i}.json")))
        stored = {r["id"] for w in E["walls"] if not w.get("rejected") for r in w["rects"] if r.get("is_shear_wall")}
        floor = _M["strip"](E)
        floor, _frame = S4.to_principal_frame(floor)
        ep = {k: dict(gnn_score=float(v.get("gnn_score", 0.0))) for k, v in E.get("edge_predictions", {}).items()}
        sel = S4.ShearWallSelector(min_len_m=1.5, gnn_prior=0.5, partition_max_t=0.125, cap_anchors=True, **A["sel"])
        res = sel.select(floor, ep)
        rec["match"] = set(res["sw_rect_ids"]) == stored
        rec["n_stored_sw_rects"] = len(stored)
        cap = getattr(sel, "_m19", None)
        if cap and "post" in cap:
            tfun = sel._t_struct if arm == "new" else (lambda t: S4.engineering_thickness(t, True))
            is_wall = lambda g: g["len"] > 4.0 * S4.engineering_thickness(g["t"], True)  # noqa: E731
            cand = [g for g in cap["runs"] if arm == "pub" or is_wall(g)]
            rec.update(n_cand=len(cand), n_pre=len(cap["pre"]), n_post=len(cap["post"]))
            for stage, gs in (("cand", cand), ("pre", cap["pre"]), ("post", cap["post"])):
                for kind in ("flex", "shear"):
                    w, d = _ecc(gs, cap["mid"], cap["size"], tfun, kind)
                    rec[f"ecc_{stage}_{kind}"] = w
                    rec[f"ecc_{stage}_{kind}_dir"] = d
    except Exception as e:  # noqa: BLE001
        rec["sel_error"] = repr(e)[-300:]
    w = os.path.join(OUT, "_w", str(os.getpid())); os.makedirs(w, exist_ok=True)
    m = os.path.join(w, "m.json")
    old = sys.argv
    try:
        sys.argv = ["x", "-i", os.path.join(A["src"], f"{i}.json"), "-o", m, "--stories", "4",
                    "--floor-height", "3.0"] + A["extra"]
        with contextlib.redirect_stdout(io.StringIO()):
            _M["X"].main()
        model = json.load(open(m))
        SN = _M["SN"]
        nodes, _deg = SN._principal_frame(model, SN._nodes_xyz(model))
        for kind in ("flexural", "shear"):
            c = SN.check_eccentricity(model, nodes, stiffness=kind)
            rec[f"chk_{kind}"] = c["status"]; rec[f"chk_{kind}_value"] = c["value"]
        # shear-wall area ratio per direction on the actual storey-1 slab (sum t L of the shear-wall panels / slab area)
        mp = SN._slab_mass_props(model, nodes, 0)
        swa = {"H": 0.0, "V": 0.0}
        for p1, p2, t in SN._story_panels(model, nodes, 0, sw_only=True):
            swa[SN._orient(p1, p2)] += t * float(np.linalg.norm(p2 - p1))
        if mp:
            rec.update(slab_area_m2=mp[0], sw_ratio_x=swa["H"] / mp[0], sw_ratio_y=swa["V"] / mp[0])
        fin = json.load(open(os.path.join(A["final"], f"{i}.json")))
        rec["final_ecc_status"] = (fin.get("checks") or {}).get("eccentricity")
        rec["final_score"] = fin.get("score")
        rec["torsion_acc"] = max(fin.get("torsion_ratio_X_acc") or 0, fin.get("torsion_ratio_Y_acc") or 0) or None
    except Exception as e:  # noqa: BLE001
        rec["chk_error"] = repr(e)[-300:]
    finally:
        sys.argv = old
    json.dump(rec, open(rp, "w"), default=float)
    return arm, i


def main():
    jobs = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ids = sorted(int(f[:-5]) for f in os.listdir(ARMS["new"]["src"]) if f.endswith(".json"))
    if n:
        import random; random.Random(2026).shuffle(ids); ids = sorted(ids[:n])
    todo = [(a, i) for i in ids for a in ARMS]
    os.makedirs(os.path.join(OUT, "_w"), exist_ok=True)
    print(f"{len(todo)} jobs, {jobs} workers, repo {REPO}", flush=True)
    with Pool(jobs, initializer=_init, maxtasksperchild=50) as pool:
        for k, _r in enumerate(pool.imap_unordered(one, todo, chunksize=4), 1):
            if k % 500 == 0:
                print(k, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
