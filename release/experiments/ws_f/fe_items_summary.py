"""Summarise fe_items/ into fe_items_summary.md (medians and ranges over the ten plans)."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
SET = os.environ.get("FE_SET", "")
RES = "fe_items_eval10" if SET == "eval10" else "fe_items"
for p in glob.glob(os.path.join(HERE, RES, "*", "*", "*.json")):
    d = json.load(open(p))
    R.setdefault(d["system"], {}).setdefault(d["variant"], {})[d["plan"]] = d


def _sum_dicts(group, key):
    acc = {}
    for d in group.values():
        for k, v in (d.get(key) or {}).items():
            acc[k] = acc.get(k, 0) + v
    return ", ".join(f"{k} {v}" for k, v in acc.items() if v)



def col(sysname, var, key, f=lambda x: x):
    v = [f(d.get(key)) for d in R.get(sysname, {}).get(var, {}).values() if d.get(key) is not None]
    return np.array([x for x in v if x == x], float)


def med(sysname, var, key, fmt="{:.3f}", f=lambda x: x):
    a = col(sysname, var, key, f)
    if not len(a):
        return ""
    return (fmt + " (" + fmt + "–" + fmt + ")").format(np.median(a), a.min(), a.max())


L = ["# FE items on the ten evaluation plans (3 storeys, H = 9 m)", "",
     "Median (min–max) over the ten plans. `new` = revision models (ws_b/v15_budget_aci: shear-wall budget 1% per direction with the anchor walls inside it, partitions excluded, two distinct anchor lines, shear walls at most 0.25 m, near-duplicate walls and beams merged), `published` = submitted models "
     "(ws_b/v0_published). Variants: see fe_items.py.", ""]
if SET == "eval10":
    L = ["# FE items on the ten real drawings (eval10, true scale, final code)", "",
         "Median (min–max) over the ten plans. Storeys per project as in eval10 (house A 2, house B 2, apartment building 3, "
         "villas 1; 3.0 m each). `new` = the eval10 true-scale models re-exported with the ACI modulus "
         "(export_eval10_models.py), so that variant C isolates EC2. No published system. Variants: see fe_items.py.", ""]

VARS = ["A_published_check", "B_revision_check", "C_ec2", "D_cracked", "E_ec2_cracked", "F_acc_ecc", "G_spandrel_0.9"]
for s in ("new", "published"):
    L += [f"## {s}", "", "| Variant | solved | T1 (s) | T_X | T_Y | max node defl. (mm) | beam mid-span abs. (mm) | "
          "beam rel. to chord (mm) | min span/defl | roof drift X (‰) | roof drift Y (‰) | torsion X | torsion Y | "
          "wall shear X | coupling beams |", "|---" * 15 + "|"]
    for v in VARS:
        if v not in R.get(s, {}):
            continue
        n_ok = int(col(s, v, "ok", float).sum())
        L.append(f"| {v} | {n_ok}/{len(R[s][v])} | " + " | ".join([
            med(s, v, "T1"), med(s, v, "T_X"), med(s, v, "T_Y"), med(s, v, "max_uz_mm", "{:.2f}"),
            med(s, v, "max_beam_mid_mm", "{:.2f}"), med(s, v, "max_beam_rel_mm", "{:.2f}"),
            med(s, v, "min_span_over_defl", "{:.0f}"), med(s, v, "roof_drift_X", "{:.3f}", lambda x: 1000 * x),
            med(s, v, "roof_drift_Y", "{:.3f}", lambda x: 1000 * x), med(s, v, "torsion_ratio_X", "{:.2f}"),
            med(s, v, "torsion_ratio_Y", "{:.2f}"), med(s, v, "wall_shear_share_X", "{:.3f}"),
            str(int(col(s, v, "n_spandrel_beams").sum())) if len(col(s, v, "n_spandrel_beams")) else ""]) + " |")
    if "F_acc_ecc" in R.get(s, {}):
        L += ["", "Accidental eccentricity ±0.05 L (EN 1998-1 4.3.2), torsion ratio d_max / d_centre at roof:", "",
              "| | X | Y |", "|---|---|---|",
              f"| without | {med(s, 'F_acc_ecc', 'torsion_ratio_X', '{:.2f}')} | {med(s, 'F_acc_ecc', 'torsion_ratio_Y', '{:.2f}')} |",
              f"| with ±0.05 L (worse sign) | {med(s, 'F_acc_ecc', 'torsion_ratio_X_acc', '{:.2f}')} | "
              f"{med(s, 'F_acc_ecc', 'torsion_ratio_Y_acc', '{:.2f}')} |",
              f"| edge drift with ±0.05 L (‰) | {med(s, 'F_acc_ecc', 'edge_drift_X_acc', '{:.3f}', lambda x: 1000 * x)} | "
              f"{med(s, 'F_acc_ecc', 'edge_drift_Y_acc', '{:.3f}', lambda x: 1000 * x)} |"]
    a = R.get(s, {}).get("A_published_check", {})
    if a:
        tot = lambda k: int(sum(d.get(k, 0) or 0 for d in a.values()))
        b = R[s].get("B_revision_check", {})
        L += ["", "Connectivity:", "",
              f"- Interchange file: coordinates carrying more than one node id: {tot('dup_coord_nodes')}; adjacent "
              f"wall-panel pairs {tot('adjacent_panel_pairs')}, of which sharing all common corner nodes "
              f"{tot('adjacent_pairs_sharing_nodes')}.",
              f"- OpenSees mesh, published check: joints inside an element edge {tot('n_hanging_nodes')} "
              f"(edges by kind: {_sum_dicts(a, 'hanging_edges')}).",
              f"- OpenSees mesh, revision check (conform): {int(sum(d.get('n_hanging_nodes', 0) or 0 for d in b.values()))} "
              f"(edges: {_sum_dicts(b, 'hanging_edges')}); members split at joints "
              f"{int(sum(d.get('n_frame_splits', 0) or 0 for d in b.values()))}, wall nodes added under frame ends "
              f"{int(sum(d.get('n_conform_wall_nodes', 0) or 0 for d in b.values()))}.",
              f"- Ground-storey wall area ratio (structural walls / floor area): X {med(s, 'A_published_check', 'wall_ratio_x', '{:.4f}')}, "
              f"Y {med(s, 'A_published_check', 'wall_ratio_y', '{:.4f}')}; EC8 T1 = 0.05 H^0.75 = "
              f"{med(s, 'A_published_check', 'EC8_T1_walls', '{:.3f}')} s.", ""]

if "new" in R:
    L += ["## Mesh and beam-subdivision convergence (new models, revision check)", "",
          "| Shell size | solved | shells | T1 (s) | T1 / T1(0.1875) | roof drift Y (‰) | wall shear X | beam mid-span (mm) | time (s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    ref = {p: d.get("T1") for p, d in R["new"].get("M_mesh_0.1875", {}).items()}
    for v, lab in (("M_mesh_1.5", "1.5 m"), ("B_revision_check", "0.75 m (deployed)"), ("M_mesh_0.375", "0.375 m"),
                   ("M_mesh_0.1875", "0.1875 m")):
        if v not in R["new"]:
            continue
        rat = [d["T1"] / ref[p] for p, d in R["new"][v].items() if d.get("T1") and ref.get(p)]
        L.append(f"| {lab} | {int(col('new', v, 'ok', float).sum())}/{len(R['new'][v])} | "
                 f"{med('new', v, 'n_shell', '{:.0f}')} | {med('new', v, 'T1')} | "
                 + (f"{np.median(rat):.3f} ({min(rat):.3f}–{max(rat):.3f})" if rat else "") + " | "
                 f"{med('new', v, 'roof_drift_Y', '{:.3f}', lambda x: 1000 * x)} | {med('new', v, 'wall_shear_share_X')} | "
                 f"{med('new', v, 'max_beam_mid_mm', '{:.2f}')} | {med('new', v, 'seconds', '{:.0f}')} |")
    if "M_beam_8" in R["new"]:
        L += ["", f"Beam elements: 4 per beam → beam mid-span {med('new', 'B_revision_check', 'max_beam_mid_mm', '{:.2f}')} mm; "
              f"8 per beam → {med('new', 'M_beam_8', 'max_beam_mid_mm', '{:.2f}')} mm."]


open(os.path.join(HERE, RES + "_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
