"""
FEM Model Sanity Checker (roadmap step 5)
==========================================
Post-export structural sanity checks on the Stage 5 FEM JSON.  Every check
returns pass / warn / fail with a measured value, so the report doubles as a
quantitative evaluation metric for the GNN-generated layouts.

Checks:
  1. lateral_lines      >= 2 lateral-resisting SW lines in BOTH directions
  2. eccentricity       stiffness centre vs geometric centre (pier stiffness shear-flexible over the
                        building height by default; flexural k ~ t*L^3 as an option)
  3. beam_support       every beam end lands on a column / wall / other beam
  4. slab_span          max clear distance from slab interior to a support
  5. column_continuity  columns stack through all stories
  6. orphan_nodes       nodes not referenced by any element
Reported, not scored:
  torsion               torsional radius vs radius of gyration (EN 1998-1 4.2.3.2(6)):
                        r < l_s -> torsionally flexible (5.2.2.1(6))

Usage:
  python etabs/sanity.py -i model_fem.json -o sanity_report.json
  python etabs/sanity.py -i model_fem.json --strict      # exit 1 on any fail
"""

from __future__ import annotations
import argparse, json, logging, math, os, sys

import numpy as np

logger = logging.getLogger(__name__)

PASS, WARN, FAIL = "pass", "warn", "fail"
_SCORE = {PASS: 1.0, WARN: 0.5, FAIL: 0.0}


# =============================================================================
# helpers
# =============================================================================

def _nodes_xyz(model):
    return {n["id"]: np.array([n["x"], n["y"], n["z"]], float)
            for n in model.get("nodes", [])}


AXIS_TOL_DEG = 5.0


def _dominant_angle(segs):
    """Length-weighted dominant direction (deg, in (-45, 45]) from the circular mean of 4*phi."""
    sx = sy = 0.0
    for p1, p2, *_ in segs:
        d = np.asarray(p2, float)[:2] - np.asarray(p1, float)[:2]
        L = float(np.hypot(*d))
        if L < 1e-9:
            continue
        phi = np.arctan2(d[1], d[0])
        sx += L * np.cos(4 * phi); sy += L * np.sin(4 * phi)
    if sx == 0.0 and sy == 0.0:
        return 0.0
    return float(np.degrees(np.arctan2(sy, sx) / 4.0))


def _principal_frame(model, nodes, tol_deg=AXIS_TOL_DEG):
    """Rotate node plan coordinates into the dominant shear-wall direction, so the direction-based
    checks (lateral lines, eccentricity) see a rotated building as an axis-aligned one.  Distances,
    supports and continuity are unaffected by a rigid rotation."""
    theta = _dominant_angle(_story_panels(model, nodes, 0, sw_only=True))
    if abs(theta) <= tol_deg or not nodes:
        return nodes, 0.0
    P = np.vstack([v[:2] for v in nodes.values()]); c0 = P.mean(axis=0)
    c, s = np.cos(np.radians(-theta)), np.sin(np.radians(-theta)); R = np.array([[c, -s], [s, c]])
    out = {}
    for k, v in nodes.items():
        xy = R @ (v[:2] - c0) + c0
        out[k] = np.array([xy[0], xy[1], v[2]], float)
    return out, theta


def _off_axis(p1, p2, tol_deg=AXIS_TOL_DEG):
    d = np.abs(np.asarray(p2, float)[:2] - np.asarray(p1, float)[:2])
    a = float(np.degrees(np.arctan2(d[1], d[0])))
    return min(a, 90.0 - a) > tol_deg


def _story_panels(model, nodes, story=0, sw_only=True):
    """SW wall panels of one story as bottom-edge segments [(p1,p2,t)]."""
    segs = []
    for wp in model.get("wall_panels", []):
        if wp.get("story") != story:
            continue
        if sw_only and not wp.get("is_shear_wall"):
            continue
        ids = wp.get("nodes", [])
        if len(ids) < 2 or ids[0] not in nodes or ids[1] not in nodes:
            continue
        p1, p2 = nodes[ids[0]][:2], nodes[ids[1]][:2]   # BL, BR
        segs.append((p1, p2, float(wp.get("thickness_m", 0.2))))
    return segs


def _columns_xy(model, nodes, story=0):
    out = []
    for fm in model.get("frame_members", []):
        if fm.get("type") == "column" and fm.get("story") == story:
            n = nodes.get(fm["start_node"])
            if n is not None:
                out.append(n[:2])
    return out


def _dist_pt_seg(pt, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0)
    return float(np.linalg.norm(pt - (a + t * ab)))


def _orient(p1, p2):
    d = np.abs(p2 - p1)
    return "H" if d[0] >= d[1] else "V"


# =============================================================================
# checks
# =============================================================================

def check_lateral_lines(model, nodes, *, line_tol=0.40, min_lines=2):
    """>= min_lines distinct SW lines resisting each direction."""
    segs = _story_panels(model, nodes, 0, sw_only=True)
    offs = {"H": [], "V": []}   # H walls resist X, V walls resist Y
    for p1, p2, _t in segs:
        o = _orient(p1, p2)
        perp = 1 if o == "H" else 0
        offs[o].append(float((p1[perp] + p2[perp]) / 2))

    def _n_lines(vals):
        lines = []
        for v in sorted(vals):
            if not lines or v - lines[-1] > line_tol:
                lines.append(v)
        return len(lines)

    nx_, ny_ = _n_lines(offs["H"]), _n_lines(offs["V"])
    status = PASS if (nx_ >= min_lines and ny_ >= min_lines) else FAIL
    return dict(name="lateral_lines", status=status,
                value=dict(x_dir=nx_, y_dir=ny_),
                detail=f"{nx_} SW lines resisting X, {ny_} resisting Y "
                       f"(need >= {min_lines} each)")


def _merge_collinear(segs, *, off_tol=0.20, gap_tol=0.20):
    """Merge collinear touching wall panels back into continuous piers.

    The exporter splits long piers into <=3 m sub-panels; weighting each
    sub-panel by t*L^3 would massively understate the pier stiffness."""
    out = []
    for orient in ("H", "V"):
        ax = 0 if orient == "H" else 1
        perp = 1 - ax
        items = [(p1, p2, t) for (p1, p2, t) in segs
                 if _orient(p1, p2) == orient and not _off_axis(p1, p2)]
        used = [False] * len(items)
        for i, (p1, p2, t) in enumerate(items):
            if used[i]:
                continue
            used[i] = True
            band = (p1[perp] + p2[perp]) / 2
            lo = min(p1[ax], p2[ax]); hi = max(p1[ax], p2[ax])
            tmax = t
            changed = True
            while changed:
                changed = False
                for j, (q1, q2, tq) in enumerate(items):
                    if used[j]:
                        continue
                    if abs((q1[perp] + q2[perp]) / 2 - band) > off_tol:
                        continue
                    qlo = min(q1[ax], q2[ax]); qhi = max(q1[ax], q2[ax])
                    if qlo <= hi + gap_tol and qhi >= lo - gap_tol:
                        lo = min(lo, qlo); hi = max(hi, qhi)
                        tmax = max(tmax, tq)
                        used[j] = True
                        changed = True
            a, b = np.zeros(2), np.zeros(2)
            a[perp] = b[perp] = band
            a[ax], b[ax] = lo, hi
            out.append((a, b, tmax))
    out += [(p1, p2, t) for (p1, p2, t) in segs if _off_axis(p1, p2)]   # off-axis piers kept as exported
    return out


def check_eccentricity(model, nodes, *, warn_frac=0.10, fail_frac=0.20, stiffness="shear"):
    """Stiffness centre (per direction, PIER level) vs plan centre.

    Pier stiffness: stiffness="shear" (default) is a shear-flexible cantilever over the building height
    (_wall_k; as torsion_classification), so squat piers are not overweighted by L^3; stiffness="flexural" is
    k ~ t*L^3, the measure the shear-wall selector balances on (the check before the revision). The 10% / 20%
    bands are triage thresholds, not EN 1998-1 criteria (see torsion_classification for those)."""
    segs = _merge_collinear(_story_panels(model, nodes, 0, sw_only=True))
    Hb = float(sum(st.get("height", 0.0) for st in model.get("stories", [])))
    slab_pts = []
    for sl in model.get("slabs", []):
        if sl.get("story") == 0:
            slab_pts += [nodes[i][:2] for i in sl.get("nodes", [])
                         if i in nodes]
    if not segs or not slab_pts:
        return dict(name="eccentricity", status=WARN, value=None,
                    detail="no SW panels or slab found")

    slab_pts = np.vstack(slab_pts)
    lo, hi = slab_pts.min(axis=0), slab_pts.max(axis=0)
    gc = (lo + hi) / 2.0            # bbox centre (matches the SW selector)
    plan_w = hi - lo
    plan_w[plan_w < 1e-6] = 1e-6

    # walls along X (H) resist X: their stiffness centre y-position matters,
    # walls along Y (V) resist Y: x-position matters.
    ky_sum = kx_sum = 0.0
    x_cr = y_cr = 0.0
    for p1, p2, t in segs:
        L = float(np.linalg.norm(p2 - p1))
        k = _wall_k(L, t, Hb, stiffness)
        c = (p1 + p2) / 2
        if _orient(p1, p2) == "H":       # resists X -> y position
            kx_sum += k
            y_cr += k * c[1]
        else:                             # resists Y -> x position
            ky_sum += k
            x_cr += k * c[0]
    ecc = {}
    if ky_sum > 0:
        ecc["x"] = abs(x_cr / ky_sum - gc[0]) / plan_w[0]
    if kx_sum > 0:
        ecc["y"] = abs(y_cr / kx_sum - gc[1]) / plan_w[1]
    if not ecc:
        return dict(name="eccentricity", status=FAIL, value=None,
                    detail="no lateral stiffness in one or both directions")

    worst = max(ecc.values())
    status = PASS if worst < warn_frac else WARN if worst < fail_frac else FAIL
    sugg = ""
    if status != PASS:
        axis = max(ecc, key=ecc.get)
        sugg = (f"strengthen SW on the far side along {axis} "
                f"(or add columns) to re-centre stiffness")
    return dict(name="eccentricity", status=status,
                value={k: round(v, 4) for k, v in ecc.items()},
                stiffness="flexural" if stiffness == "flexural" or Hb <= 0 else "shear",
                detail=f"stiffness ecc ({'t L^3' if stiffness == 'flexural' or Hb <= 0 else 'shear-flexible'}): " +
                       ", ".join(f"{k}={100*v:.1f}%" for k, v in ecc.items()) +
                       f" of plan dim (warn>{100*warn_frac:.0f}%, "
                       f"fail>{100*fail_frac:.0f}%)",
                suggestion=sugg)


def _slab_mass_props(model, nodes, story=0):
    """Area, centroid and polar radius of gyration l_s of the storey slab (uniform mass over its outlines)."""
    A = Sx = Sy = Ixx = Iyy = 0.0           # about the origin, summed over the slab blocks
    for sl in model.get("slabs", []):
        if sl.get("story") != story:
            continue
        P = [nodes[i][:2] for i in sl.get("nodes", []) if i in nodes]
        if len(P) < 3:
            continue
        P = np.vstack(P); x, y = P[:, 0], P[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        a = cr.sum() / 2.0
        s = 1.0 if a >= 0 else -1.0         # orientation-independent
        A += s * a
        Sx += s * ((x + x1) * cr).sum() / 6.0; Sy += s * ((y + y1) * cr).sum() / 6.0
        Ixx += s * ((y ** 2 + y * y1 + y1 ** 2) * cr).sum() / 12.0
        Iyy += s * ((x ** 2 + x * x1 + x1 ** 2) * cr).sum() / 12.0
    if A < 1e-9:
        return None
    c = np.array([Sx / A, Sy / A])
    Ip = Ixx + Iyy - A * float(c @ c)
    return A, c, float(np.sqrt(max(Ip, 0.0) / A))


def _wall_k(L, t, H, stiffness):
    """Lateral stiffness of a pier, up to the factor E: flexural t*L^3 (as check_eccentricity), or shear-flexible
    cantilever over the building height H, k = [H^3/(3EI) + kappa*H/(GA)]^-1 with I = tL^3/12, A = tL,
    G = 0.4E, kappa = 1.2."""
    if stiffness == "flexural" or H <= 0:
        return t * L ** 3
    return 1.0 / (4.0 * H ** 3 / (t * L ** 3) + 3.0 * H / (t * L))


def torsion_classification(model, nodes, *, ecc_frac=0.30, stiffness="shear"):
    """Torsional classification of the lateral system, EN 1998-1 4.2.3.2(6) and 5.2.2.1(6).

    Storey-1 shear walls at pier level; pier stiffness shear-flexible over the building height (default) or
    flexural k ~ t*L^3 (stiffness="flexural", as check_eccentricity). Torsional radii
    r_x = sqrt(K_theta / K_y), r_y = sqrt(K_theta / K_x) about the stiffness centre; l_s = polar radius of gyration
    of the slab (uniform mass). The system is torsionally flexible if min(r_x, r_y) < l_s (a lower behaviour factor
    in EN 1998-1 5.2.2.2); the torsional part of plan regularity also needs e_0 <= 0.30 r in both directions.
    Reported, not scored: it classifies the layout rather than flagging an export error."""
    segs = _merge_collinear(_story_panels(model, nodes, 0, sw_only=True))
    mp = _slab_mass_props(model, nodes, 0)
    H = [(p1, p2, t) for p1, p2, t in segs if _orient(p1, p2) == "H"]
    V = [(p1, p2, t) for p1, p2, t in segs if _orient(p1, p2) == "V"]
    if mp is None or not H or not V:
        return dict(r_over_ls=None, flexible=None, regular=None,
                    detail="no slab or no shear wall in one direction: not classified")
    _A, cm, l_s = mp
    Hb = float(sum(st.get("height", 0.0) for st in model.get("stories", [])))
    kx = np.array([_wall_k(np.linalg.norm(p2 - p1), t, Hb, stiffness) for p1, p2, t in H])   # resist X, act at y
    ky = np.array([_wall_k(np.linalg.norm(p2 - p1), t, Hb, stiffness) for p1, p2, t in V])   # resist Y, act at x
    yh = np.array([(p1[1] + p2[1]) / 2 for p1, p2, _t in H])
    xv = np.array([(p1[0] + p2[0]) / 2 for p1, p2, _t in V])
    cr = np.array([np.average(xv, weights=ky), np.average(yh, weights=kx)])
    kt = float(np.sum(kx * (yh - cr[1]) ** 2) + np.sum(ky * (xv - cr[0]) ** 2))
    r_x, r_y = np.sqrt(kt / ky.sum()), np.sqrt(kt / kx.sum())
    e0x, e0y = abs(cr[0] - cm[0]), abs(cr[1] - cm[1])
    ratio = float(min(r_x, r_y) / l_s) if l_s > 0 else None
    flexible = bool(ratio is not None and ratio < 1.0)
    regular = bool(not flexible and e0x <= ecc_frac * r_x and e0y <= ecc_frac * r_y)
    return dict(r_over_ls=None if ratio is None else round(ratio, 4), stiffness=stiffness, r_x_m=round(float(r_x), 3),
                r_y_m=round(float(r_y), 3), l_s_m=round(l_s, 3), e0x_m=round(float(e0x), 3),
                e0y_m=round(float(e0y), 3), flexible=flexible, regular=regular,
                detail=f"r_x={r_x:.2f} m, r_y={r_y:.2f} m, l_s={l_s:.2f} m (min r / l_s = {ratio:.2f}); "
                       f"e0x={e0x:.2f} m, e0y={e0y:.2f} m -> "
                       + ("torsionally flexible (r < l_s)" if flexible else
                          "torsionally regular" if regular else f"not flexible, but e0 > {ecc_frac:.2f} r"))


def _beam_support_distance(model, nodes, *, tol=0.20):
    """Every beam end must land on a column, a wall top edge, or another beam."""
    beams = [fm for fm in model.get("frame_members", [])
             if fm.get("type") == "beam" and fm.get("story") == 0]
    cols = _columns_xy(model, nodes, 0)
    walls = _story_panels(model, nodes, 0, sw_only=False)

    beam_segs = []
    for b in beams:
        a, c = nodes.get(b["start_node"]), nodes.get(b["end_node"])
        if a is not None and c is not None:
            beam_segs.append((a[:2], c[:2]))

    n_ends = n_direct = n_beam = n_unsup = 0
    unsupported = []
    for bi, (a, c) in enumerate(beam_segs):
        for pt in (a, c):
            n_ends += 1
            if cols and min(np.linalg.norm(pt - q) for q in cols) <= tol:
                n_direct += 1
                continue
            if walls and min(_dist_pt_seg(pt, w1, w2)
                             for w1, w2, _ in walls) <= tol:
                n_direct += 1
                continue
            hit = False
            for bj, (u, v) in enumerate(beam_segs):
                if bj == bi:
                    continue
                if _dist_pt_seg(pt, u, v) <= tol:
                    hit = True
                    break
            if hit:
                n_beam += 1
            else:
                n_unsup += 1
                unsupported.append([round(float(pt[0]), 2),
                                    round(float(pt[1]), 2)])

    if n_unsup:
        status = FAIL
    elif n_beam > 0.5 * max(n_ends, 1):
        status = WARN
    else:
        status = PASS
    return dict(name="beam_support", status=status,
                value=dict(ends=n_ends, direct=n_direct,
                           via_beam=n_beam, unsupported=n_unsup),
                detail=f"{n_direct}/{n_ends} ends on column/wall, "
                       f"{n_beam} on other beams, {n_unsup} unsupported"
                       + (f" at {unsupported[:5]}" if unsupported else ""))



def check_beam_support(model, nodes, *, tol=0.20):
    """Every beam end must land on a column, a wall top edge, or another beam, AND be connected.

    The distance test (_beam_support_distance, 0.20 m) is necessary but not sufficient: an FE package
    joins elements only at shared joints.  The check therefore also fails when (i) a beam end is not on a
    joint shared with a column, a wall panel or another beam, or (ii) any frame member or wall panel has
    no element path to the base (a floating sub-assembly).
    """
    r = _beam_support_distance(model, nodes, tol=tol)
    fms = model.get("frame_members", []); wps = model.get("wall_panels", [])
    col = {n for f in fms if f.get("type") == "column" for n in (f["start_node"], f["end_node"])}
    wall = {n for w in wps for n in w.get("nodes", [])}
    deg = {}
    for f in fms:
        for n in (f["start_node"], f["end_node"]):
            deg[n] = deg.get(n, 0) + 1
    ends = [n for f in fms if f.get("type") == "beam" for n in (f["start_node"], f["end_node"])]
    unjoined = sum(1 for n in ends if n not in col and n not in wall and deg.get(n, 0) < 2)
    par = {}

    def fnd(a):
        par.setdefault(a, a)
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for f in fms:
        par[fnd(f["start_node"])] = fnd(f["end_node"])
    for w in wps:
        for k in w["nodes"][1:]:
            par[fnd(w["nodes"][0])] = fnd(k)
    if nodes:
        zmin = min(float(v[2]) for v in nodes.values())
        based = {fnd(k) for k, v in nodes.items() if float(v[2]) <= zmin + 1e-3}
    else:
        based = set()
    floating = (sum(1 for f in fms if fnd(f["start_node"]) not in based)
                + sum(1 for w in wps if w.get("nodes") and fnd(w["nodes"][0]) not in based))
    v = dict(r.get("value") or {})
    v.update(unjoined=unjoined, floating=floating)
    r["value"] = v
    if unjoined or floating:
        r["status"] = FAIL
        r["suggestion"] = (r.get("suggestion") or "") + " re-export with the joint-connectivity step (etabs/connect.py)"
    r["detail"] = (r.get("detail", "") + f"; {unjoined} beam ends not on a shared joint, "
                   f"{floating} members without a path to the base")
    return r

def check_slab_span(model, nodes, *, max_span=6.0, grid=0.5):
    """Max clear distance from any slab interior point to a vertical support."""
    polys = []          # one outline per storey-1 slab (a footprint may have several blocks)
    for sl in model.get("slabs", []):
        if sl.get("story") == 0:
            P = [nodes[i][:2] for i in sl.get("nodes", []) if i in nodes]
            if len(P) >= 3:
                polys.append(np.vstack(P))
    if not polys:
        return dict(name="slab_span", status=WARN, value=None,
                    detail="no slab found")
    poly = np.vstack(polys)

    supports = [np.asarray(c) for c in _columns_xy(model, nodes, 0)]
    for p1, p2, _t in _story_panels(model, nodes, 0, sw_only=False):
        L = np.linalg.norm(p2 - p1)
        n = max(2, int(L / grid) + 1)
        supports += [p1 + t * (p2 - p1) for t in np.linspace(0, 1, n)]
    if not supports:
        return dict(name="slab_span", status=FAIL, value=None,
                    detail="no vertical supports at all")
    sup = np.vstack(supports)

    lo, hi = poly.min(axis=0), poly.max(axis=0)
    from matplotlib.path import Path as _MplPath
    paths = [_MplPath(p) for p in polys]

    worst = 0.0
    xs = np.arange(lo[0], hi[0] + grid, grid)
    ys = np.arange(lo[1], hi[1] + grid, grid)
    for x in xs:
        for y in ys:
            if not any(pp.contains_point((x, y)) for pp in paths):
                continue
            d = float(np.min(np.linalg.norm(sup - np.array([x, y]), axis=1)))
            worst = max(worst, d)

    warn_at, fail_at = 0.75 * max_span, 1.0 * max_span
    status = PASS if worst <= warn_at else WARN if worst <= fail_at else FAIL
    return dict(name="slab_span", status=status,
                value=round(worst, 2),
                detail=f"max distance from slab interior to a vertical "
                       f"support = {worst:.2f} m "
                       f"(warn>{warn_at:.1f}, fail>{fail_at:.1f})")


COL_LINE_TOL = 0.01   # m, column-line clustering tolerance in check_column_continuity


def check_column_continuity(model, nodes):
    """Columns should exist at the same plan position on every story."""
    n_stories = len(model.get("stories", [])) or 1
    # Column lines are clustered with a tolerance of COL_LINE_TOL (twice the exporter's 5 mm node-merge
    # tolerance); rounding to 0.01 m split lines whose storeys differ by a fraction of a millimetre across a
    # rounding boundary.
    pts = []
    for fm in model.get("frame_members", []):
        if fm.get("type") != "column":
            continue
        n = nodes.get(fm["start_node"])
        if n is None:
            continue
        pts.append((float(n[0]), float(n[1]), int(fm.get("story", 0))))
    par = list(range(len(pts)))

    def _f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    cell: dict[tuple, list] = {}
    for i, (x, y, _s) in enumerate(pts):
        cx, cy = int(math.floor(x / COL_LINE_TOL)), int(math.floor(y / COL_LINE_TOL))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cell.get((cx + dx, cy + dy), []):
                    if abs(pts[j][0] - x) <= COL_LINE_TOL and abs(pts[j][1] - y) <= COL_LINE_TOL:
                        par[_f(i)] = _f(j)
        cell.setdefault((cx, cy), []).append(i)
    locs: dict[int, set] = {}
    for i, (_x, _y, st) in enumerate(pts):
        locs.setdefault(_f(i), set()).add(st)

    broken = [(round(pts[r][0], 2), round(pts[r][1], 2)) for r, st in locs.items() if len(st) != n_stories]
    status = PASS if not broken else WARN if len(broken) <= 2 else FAIL
    return dict(name="column_continuity", status=status,
                value=dict(locations=len(locs), discontinuous=len(broken)),
                detail=f"{len(locs)} column locations, "
                       f"{len(broken)} not continuous over all "
                       f"{n_stories} stories"
                       + (f" e.g. {broken[:3]}" if broken else ""))


def check_orphan_nodes(model, nodes):
    used = set()
    for wp in model.get("wall_panels", []):
        used.update(wp.get("nodes", []))
    for fm in model.get("frame_members", []):
        used.add(fm.get("start_node"))
        used.add(fm.get("end_node"))
    for sl in model.get("slabs", []):
        used.update(sl.get("nodes", []))
    orphans = [nid for nid in nodes if nid not in used]
    status = PASS if not orphans else WARN
    return dict(name="orphan_nodes", status=status,
                value=len(orphans),
                detail=f"{len(orphans)} nodes not referenced by any element")


# =============================================================================
# runner
# =============================================================================

def run_checks(model: dict, *, max_span=6.0, principal_frame=True, ecc_stiffness="shear") -> dict:
    nodes = _nodes_xyz(model)
    frame_deg = 0.0
    if principal_frame:
        nodes, frame_deg = _principal_frame(model, nodes)
    checks = [
        check_lateral_lines(model, nodes),
        check_eccentricity(model, nodes, stiffness=ecc_stiffness),
        check_beam_support(model, nodes),
        check_slab_span(model, nodes, max_span=max_span),
        check_column_continuity(model, nodes),
        check_orphan_nodes(model, nodes),
    ]
    score = sum(_SCORE[c["status"]] for c in checks) / len(checks)
    n_fail = sum(1 for c in checks if c["status"] == FAIL)
    n_warn = sum(1 for c in checks if c["status"] == WARN)
    return dict(
        model_id=model.get("model_id", model.get("floor_id", "")),
        score=round(score, 3),
        n_pass=len(checks) - n_fail - n_warn,
        n_warn=n_warn, n_fail=n_fail,
        frame_angle_deg=round(frame_deg, 3),
        checks=checks,
        torsion=torsion_classification(model, nodes),
    )


def main():
    ap = argparse.ArgumentParser(description="FEM model sanity checks")
    ap.add_argument("-i", "--input", required=True, help="model_fem.json")
    ap.add_argument("-o", "--output", default=None,
                    help="Report path (default: <input dir>/sanity_report.json)")
    ap.add_argument("--max-span", type=float, default=6.0)
    ap.add_argument("--no-principal-frame", action="store_true",
                    help="Classify walls along the drawing axes (behaviour before the orientation fix)")
    ap.add_argument("--ecc-stiffness", choices=("shear", "flexural"), default="shear",
                    help="Pier stiffness in the eccentricity check: shear-flexible cantilever (default) or t*L^3 "
                         "(the check before the revision)")
    ap.add_argument("--strict", action="store_true",
                    help="Exit with code 1 if any check fails")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    with open(args.input) as f:
        model = json.load(f)
    report = run_checks(model, max_span=args.max_span, principal_frame=not args.no_principal_frame,
                        ecc_stiffness=args.ecc_stiffness)

    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.input)), "sanity_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 64)
    print("  FEM SANITY REPORT")
    print("=" * 64)
    for c in report["checks"]:
        flag = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}[c["status"]]
        print(f"  [{flag}] {c['name']:20s} {c['detail']}")
        if c.get("suggestion"):
            print(f"         -> {c['suggestion']}")
    print(f"  [INFO] {'torsion':20s} {report['torsion']['detail']}")
    print("-" * 64)
    print(f"  score = {report['score']:.2f}  "
          f"(pass={report['n_pass']}, warn={report['n_warn']}, "
          f"fail={report['n_fail']})")
    print(f"  report -> {out}")
    print("=" * 64)

    if args.strict and report["n_fail"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
