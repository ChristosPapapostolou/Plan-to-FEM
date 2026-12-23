"""FE modelling variants on the ten evaluation plans.

Variants of the OpenSees check (tools/opensees_check.py options), each run on the ten 3-storey models of
  new       : ws_b/v11_cap_aci      (revision default: coarse grid, footprint slab, facade infill, merged beams,
              shear walls at most 0.25 m thick; ACI E so that variant C isolates EC2)
  published : ws_b/v0_published     (submitted manuscript)

  A  published check (defaults)
  B  revision check: conform (members split at the joints they pass through, wall node under every frame end on a
     wall edge) + 4 elements per beam (mid-span deflection read at the nodes)
  C  B + EC2 Ecm = 33,000 MPa (C30/37) instead of 25,743 MPa (ACI 4700 sqrt(fc))
  D  B + cracked stiffness 0.5 (EN 1998-1 4.3.1(7))
  E  B + EC2 + cracked
  F  B + accidental eccentricity +-0.05 L (EN 1998-1 4.3.2)
  G  B + spandrels: beams over openings between collinear piers 0.9 m deep (3.0 m storey - 2.1 m door), wall width
  M* mesh: B with shell size 1.5 / 0.375 / 0.1875 m (deployed 0.75), and 8 elements per beam

Usage: python fe_items.py [--jobs 2] [--only new|published]
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
WSB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ws_b")
HERE = os.path.dirname(os.path.abspath(__file__))
# FE_SET=eval10: the ten real drawings (eval10, true scale, final code; storeys per project), revision system only,
# models from export_eval10_models.py (ACI base); results in fe_items_eval10/.
FE_SET = os.environ.get("FE_SET", "")
OUT = os.path.join(HERE, "fe_items_eval10" if FE_SET == "eval10" else "fe_items")
SYSTEMS = ({"new": os.path.join(HERE, "eval10_models", "aci")} if FE_SET == "eval10"
           else {"new": "v15_budget_aci", "published": "v0_published"})
B = dict(conform=True, beam_sub=4)
VARIANTS = {
    "A_published_check": dict(audit_mesh=True),
    "B_revision_check": dict(B, audit_mesh=True),
    "C_ec2": dict(B, e_mpa=33000.0),
    "D_cracked": dict(B, crack=0.5),
    "E_ec2_cracked": dict(B, e_mpa=33000.0, crack=0.5),
    "F_acc_ecc": dict(B, acc_ecc=0.05),
    "G_spandrel_0.9": dict(B, spandrel_h=0.9),
    "M_mesh_1.5": dict(B, target_el=1.5),
    "M_mesh_0.375": dict(B, target_el=0.375),
    "M_mesh_0.1875": dict(B, target_el=0.1875),
    "M_beam_8": dict(conform=True, beam_sub=8),
}
MESH_ONLY_NEW = ("M_mesh_1.5", "M_mesh_0.375", "M_mesh_0.1875", "M_beam_8")
KEEP = ("ok", "T1", "T2", "T3", "T_X", "T_Y", "mode_dir", "max_uz_mm", "max_uz_support_mm", "max_beam_mid_mm",
        "max_beam_rel_mm", "min_span_over_defl", "roof_drift_X", "roof_drift_Y", "torsion_ratio_X", "torsion_ratio_Y",
        "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "edge_drift_X_acc", "edge_drift_Y_acc", "wall_shear_share_X",
        "wall_shear_share_Y", "wall_share_gravity", "equilibrium_err", "n_float_members", "n_hanging_nodes",
        "hanging_edges", "n_element_edges", "n_frame_splits", "n_conform_wall_nodes", "n_shell", "n_nodes",
        "W_seismic_kN", "H", "EC8_T1_walls", "seconds", "beam_mid_method", "n_spandrel_beams", "n_cantilever_tips",
        "max_cantilever_tip_mm", "max_cantilever_len_m", "n_conform_tee_lines", "n_degenerate_shells")


def plans(system):
    d = os.path.join(WSB, SYSTEMS[system])
    return sorted(p for p in os.listdir(d) if os.path.isfile(os.path.join(d, p, "model_fem.json")))


def json_level(model):
    """Connectivity at the interchange level: node sharing at pier cuts, joints inside members, wall area ratios."""
    M = json.load(open(model))
    nodes = {n["id"]: np.array([n["x"], n["y"], n["z"]]) for n in M["nodes"]}
    coord = {}
    for i, p in nodes.items():
        coord.setdefault(tuple(np.round(p, 3)), set()).add(i)
    dup = sum(1 for v in coord.values() if len(v) > 1)
    # adjacent wall panels (same storey, collinear, touching) share their cut corner nodes?
    pan = []
    for wp in M.get("wall_panels", []):
        P = np.array([nodes[n] for n in wp["nodes"]])
        pan.append((wp, P))
    cuts = shared = 0
    for i in range(len(pan)):
        for j in range(i + 1, len(pan)):
            (wi, Pi), (wj, Pj) = pan[i], pan[j]
            if abs(Pi[:, 2].min() - Pj[:, 2].min()) > 1e-3:
                continue
            common = [(a, b) for a in wi["nodes"] for b in wj["nodes"] if np.linalg.norm(nodes[a] - nodes[b]) < 1e-3]
            if common:
                cuts += 1
                shared += all(a == b for a, b in common)
    # ground-storey wall area ratio per direction (structural walls only), on the slab area of storey 1
    st = sorted(M["stories"], key=lambda s: s["z_top"])[0]
    ax = ay = 0.0
    for wp, P in pan:
        if P[:, 2].min() > 1e-3 or wp.get("role") == "gravity":
            continue
        bot = P[np.isclose(P[:, 2], P[:, 2].min())]
        if len(bot) != 2:
            continue
        d = np.abs(bot[1, :2] - bot[0, :2])
        A = float(wp.get("thickness_m", 0.2)) * float(np.linalg.norm(d))
        if d[0] >= d[1]:
            ax += A
        else:
            ay += A
    slab_A = 0.0
    for sl in M.get("slabs", []):
        P = np.array([nodes[n] for n in sl["nodes"]])
        if abs(P[:, 2].mean() - st["z_top"]) < 1e-3:
            x, y = P[:, 0], P[:, 1]
            slab_A += abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return dict(dup_coord_nodes=dup, adjacent_panel_pairs=cuts, adjacent_pairs_sharing_nodes=shared,
                wall_ratio_x=ax / max(slab_A, 1e-9), wall_ratio_y=ay / max(slab_A, 1e-9), floor_area_m2=slab_A,
                E_mpa=M["materials"][0]["E_mpa"])


def job(system, plan, variant):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import opensees_check as oc
    model = os.path.join(WSB, SYSTEMS[system], plan, "model_fem.json")
    out = os.path.join(OUT, system, variant, plan + ".json")
    if os.path.exists(out):
        return out
    try:
        r = oc.analyse(model, **VARIANTS[variant])
        r = {k: r.get(k) for k in KEEP if k in r}
    except Exception as e:  # noqa: BLE001
        r = dict(ok=False, error=repr(e))
    if variant == "A_published_check":
        r.update(json_level(model))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(system=system, plan=plan, variant=variant, kwargs=VARIANTS[variant], **r), open(out, "w"),
              indent=1, default=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    jobs = []
    for system in SYSTEMS:
        if a.only and system != a.only:
            continue
        for v in VARIANTS:
            if system != "new" and v in MESH_ONLY_NEW:
                continue
            for p in plans(system):
                jobs.append((system, p, v))
    # the fine meshes are the slow ones: start them first
    jobs.sort(key=lambda j: 0 if "0.1875" in j[2] else 1 if "0.375" in j[2] else 2)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, path in enumerate(ex.map(job, *zip(*jobs)), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
