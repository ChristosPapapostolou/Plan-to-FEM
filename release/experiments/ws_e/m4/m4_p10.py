"""The measures of m4_corpus.py on P01-P10 (p01_p10/runs/<code>_<arm>; arms image and gt).

The stored Stage-4 output (floor_enriched.json) is re-selected with the capture points (must reproduce the stored
selection) and the stored model (model_fem.json, 3 storeys x 3.0 m) is checked with both pier stiffnesses (the
flexural verdict must reproduce the stored one in record.json).  Output: p10_gtmo.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_corpus as M  # noqa: E402

RUNS = os.path.join(M.EXP, "p01_p10", os.environ.get("P10_RUNS", "runs"))   # runs_scaled: scale supplied


def main():
    M._init()
    M.H_BUILDING = 9.0                       # 3 storeys x 3.0 m
    S4, SN = M._M["S4"], M._M["SN"]
    out = []
    for d in sorted(os.listdir(RUNS)):
        code, arm = d.split("_")
        w = lambda f: os.path.join(RUNS, d, f)  # noqa: E731
        E = json.load(open(w("floor_enriched.json")))
        rec = dict(code=code, arm=arm)
        stored = {r["id"] for x in E["walls"] if not x.get("rejected") for r in x["rects"] if r.get("is_shear_wall")}
        floor, _f = S4.to_principal_frame(M._M["strip"](E))
        ep = {k: dict(gnn_score=float(v.get("gnn_score", 0.0))) for k, v in E.get("edge_predictions", {}).items()}
        sel = S4.ShearWallSelector(min_len_m=1.5, gnn_prior=0.5, partition_max_t=0.125, cap_anchors=True,
                                   selection="budget", target_sw_ratio=0.01)
        res = sel.select(floor, ep)
        rec["match"] = set(res["sw_rect_ids"]) == stored
        cap = sel._m19
        is_wall = lambda g: g["len"] > 4.0 * S4.engineering_thickness(g["t"], True)  # noqa: E731
        cand = [g for g in cap["runs"] if is_wall(g)]
        rec.update(n_cand=len(cand), n_pre=len(cap["pre"]), n_post=len(cap["post"]))
        for stage, gs in (("cand", cand), ("pre", cap["pre"]), ("post", cap["post"])):
            for kind in ("flex", "shear"):
                rec[f"ecc_{stage}_{kind}"], rec[f"ecc_{stage}_{kind}_dir"] = M._ecc(gs, cap["mid"], cap["size"],
                                                                                   sel._t_struct, kind)
        model = json.load(open(w("model_fem.json")))
        nodes, _deg = SN._principal_frame(model, SN._nodes_xyz(model))
        for kind in ("flexural", "shear"):
            c = SN.check_eccentricity(model, nodes, stiffness=kind)
            rec[f"chk_{kind}"] = c["status"]; rec[f"chk_{kind}_value"] = c["value"]
        mp = SN._slab_mass_props(model, nodes, 0)
        swa = {"H": 0.0, "V": 0.0}
        for p1, p2, t in SN._story_panels(model, nodes, 0, sw_only=True):
            swa[SN._orient(p1, p2)] += t * float(np.linalg.norm(p2 - p1))
        rec.update(slab_area_m2=mp[0], sw_ratio_x=swa["H"] / mp[0], sw_ratio_y=swa["V"] / mp[0])
        R = json.load(open(w("record.json"))); G = json.load(open(w("solve.json")))["gross"]
        rec["final_ecc_status"] = R["checks"]["eccentricity"]; rec["final_score"] = R["score"]
        rec["torsion_class"] = {k: v for k, v in SN.torsion_classification(model, nodes).items() if k != "detail"}
        for k in ("nn_spacing", "area_per_col", "trib_median_by_source", "n_cols", "conc_m3_per_m2", "T1", "cr_T1",
                  "cr_roof_drift_X", "cr_roof_drift_Y", "torsion_ratio_X_acc", "torsion_ratio_Y_acc", "area_m2",
                  "wall_shear_share_X", "wall_shear_share_Y", "share"):
            rec[k] = R.get(k)
        rec["wall_share_gravity"] = G.get("wall_share_gravity"); rec["EC8_T1_walls"] = G.get("EC8_T1_walls")
        out.append(rec)
        print(code, arm, rec["match"], rec["final_ecc_status"], rec["chk_flexural"], rec["chk_shear"],
              round(rec["ecc_cand_flex"] or 0, 3), round(rec["ecc_pre_flex"] or 0, 3), round(rec["ecc_post_flex"] or 0, 3))
    json.dump(out, open(os.path.join(HERE, "p10_gtmo.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
