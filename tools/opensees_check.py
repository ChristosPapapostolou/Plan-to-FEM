"""Independent solver check of Plan-to-FEM models with OpenSeesPy (v3: slab load carried by beams and supports;
beam strong axis vertical).

Maps model_fem.json (the pipeline's interchange schema) to an OpenSees 3D model and runs
  (0) a connectivity audit        -> beam ends not connected to any support, floating sub-assemblies
  (1) linear gravity analysis     -> convergence, equilibrium (sum of reactions = applied load)
  (2) modal analysis              -> periods and effective modal mass on the diaphragm DOFs
  (3) lateral-force pattern X / Y -> base-shear share carried by walls, torsion ratio d_max/d_centre

Two connectivity modes:
  'as_exported' : elements are connected only where they share a node in model_fem.json (as an FE
                  package would read the file). Floating sub-assemblies (no element path to the base)
                  are reported and removed so that the rest can be solved.
  'snap'        : a beam end that is not on a support is snapped to the nearest column (point) or wall
                  edge (projection) within `snap_tol` (0.20 m, the tolerance the coherence check uses);
                  wall meshes receive a node at every snapped point. Remaining floating parts are removed.

Idealization (kept close to the ETABS export described in the paper):
  * walls: ShellMITC4 + ElasticMembranePlateSection, each pier meshed into ~0.75 m elements
  * columns, beams: elasticBeamColumn, gross rectangular sections (no cracking factors)
  * slabs: not modelled as elements; one rigid diaphragm per storey (as in the export);
    seismic mass (slab + SDL + 0.3 live + self-weight of the storey) lumped at the master node
  * slab gravity load distributed to the vertical-support nodes of each storey (nearest node, 0.25 m grid)
  * base nodes (z < 1 mm) fully fixed
Units: kN, m, s, t.  Loads: concrete 25 kN/m3; seismic mass G + 0.3 Q. SDL and live load are read from the model
(metadata.floor_loads, written by the exporter since 2026-12: 3.0 / 2.0 kPa by default); models without it, such as
the submitted ones, use SDL 1.5 kPa and live 2.0 kPa.
"""
from __future__ import annotations
import json, math, sys, time
import numpy as np

G_ACC, GAMMA_C = 9.81, 25.0
SDL, LIVE, PSI2 = 1.5, 2.0, 0.3   # fallback for models without metadata.floor_loads (the submitted models)
GRAV_EI = 0.001     # flexural stiffness factor of the struts that idealize a gravity-only wall panel
SLIVER_M = 0.02     # wall panels shorter than this are collapsed onto one joint line instead of meshed


def _poly_props(xy):
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2.0
    if abs(A) < 1e-9:
        return 0.0, xy.mean(0), 0.0
    cx = ((x + x1) * cr).sum() / (6 * A); cy = ((y + y1) * cr).sum() / (6 * A)
    Ixx = abs(((y * y + y * y1 + y1 * y1) * cr).sum() / 12.0)
    Iyy = abs(((x * x + x * x1 + x1 * x1) * cr).sum() / 12.0)
    A = abs(A)
    return A, np.array([cx, cy]), abs(Ixx + Iyy - A * (cx * cx + cy * cy))


def _point_in_poly(px, py, poly):
    x, y = poly[:, 0], poly[:, 1]
    inside = np.zeros(px.shape, bool); j = len(poly) - 1
    for i in range(len(poly)):
        inside ^= ((y[i] > py) != (y[j] > py)) & (px < (x[j] - x[i]) * (py - y[i]) / (y[j] - y[i] + 1e-12) + x[i])
        j = i
    return inside


def _seg_proj(p, a, b):
    ab = b - a; L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
    q = a + t * ab
    return float(np.linalg.norm(p - q)), t, q


def analyse(model_path: str, *, connect='as_exported', snap_tol=0.20, target_el=0.75, elf_coeff=0.10, slab_load='members',
            e_mpa=None, crack=1.0, beam_sub=1, acc_ecc=0.0, audit_mesh=False, conform=False, spandrel_h=0.0,
            line_shears=False, sdl=None, live=None) -> dict:
    """Revision options (defaults reproduce the published check):
      e_mpa      : concrete modulus override in MPa (e.g. 33000 = EC2 Ecm of C30/37, the export default since the
                   revision; the submitted models carry 25,743 MPa = 4700 sqrt(fc))
      crack      : stiffness factor for cracked sections (EN 1998-1 4.3.1(7): 0.5). Multiplies the shell modulus and
                   the flexural and torsional inertia of beams and columns; axial area unchanged
      beam_sub   : elements per beam; with >= 2 the mid-span deflection is read at the mid node instead of the
                   simply-supported formula 5wL^4/384EI
      acc_ecc    : accidental eccentricity as a fraction of the floor dimension perpendicular to the load
                   (EN 1998-1 4.3.2: 0.05); the lateral case is rerun with storey torques +-F*e and the larger
                   torsion ratio is reported
      audit_mesh : count nodes that lie inside an element edge without being one of its nodes (non-conforming mesh
                   or unconnected joints, R1 M9e)
      conform    : connect what the audit finds: a wall mesh node under every frame end on a wall edge, a shared
                   vertical mesh line where a wall ends on another wall (T-junction) or crosses it, and frames
                   split at every joint they pass through (as ETABS auto-meshing does at analysis time). Also
                   counts the self-weight of joints at exactly mid-storey half to each floor in the seismic mass
      line_shears: also report the base shear of each wall line under the lateral load cases:
                   line_shear_X / _Y = [[line coordinate (m), share of the base shear], ...], walls parallel
                   to the load grouped by their line (within 0.4 m)
      spandrel_h : depth (m) given to beams that span an opening between two collinear wall piers (coupling
                   beams), with the wall thickness as width: a spandrel/lintel bound (R1 M9c). 0 = storey tie beam
                   section as exported
      sdl, live  : override the superimposed dead and live floor loads (kPa). By default they are read from
                   the model's metadata.floor_loads, else 1.5 / 2.0 kPa (the submitted models)"""
    import openseespy.opensees as ops
    t0 = time.time()
    M = json.load(open(model_path))
    out = dict(model=model_path, connect=connect, ok=False, e_mpa=e_mpa, crack=crack, beam_sub=beam_sub,
               acc_ecc=acc_ecc, target_el=target_el)
    mat = M['materials'][0]
    E = (e_mpa or mat['E_mpa']) * 1e3; nu = mat.get('poisson', 0.2); Gm = E / (2 * (1 + nu))
    secs = {s['name']: s for s in M.get('column_sections', []) + M.get('beam_sections', [])}
    # wall material per section (gravity facade panels may be masonry); frames, shear walls and slabs use mat
    mats = {m_['name']: m_ for m_ in M['materials']}
    wsec_mat = {s_['name']: mats.get(s_.get('material'), mat) for s_ in M.get('wall_sections', [])}
    nodes = {n['id']: np.array([n['x'], n['y'], n['z']], float) for n in M['nodes']}
    levels = sorted({round(s['z_top'], 3) for s in M['stories']})
    H = max(levels)
    fms = M.get('frame_members', [])

    # ---------------- wall geometry
    walls = []
    for wp in M.get('wall_panels', []):
        P = np.array([nodes[n] for n in wp['nodes']])
        zb, zt = P[:, 2].min(), P[:, 2].max()
        bot = P[np.isclose(P[:, 2], zb)]
        if len(bot) != 2: continue
        a, b = bot[0, :2].copy(), bot[1, :2].copy()
        # canonical end order, so the panels of one wall stack are meshed from the same end on every storey and
        # their intermediate nodes (a + (b - a) t) round to the same joint
        if (round(b[0], 3), round(b[1], 3)) < (round(a[0], 3), round(a[1], 3)): a, b = b, a
        if np.linalg.norm(b - a) < 1e-3 or zt - zb < 1e-3: continue
        wm = wsec_mat.get(wp.get('section'), mat)
        Ew = (e_mpa if e_mpa and wm.get('type') != 'masonry' else wm['E_mpa']) * 1e3
        walls.append(dict(a=a, b=b, zb=float(zb), zt=float(zt), t=float(wp.get('thickness_m', 0.2)), ids=set(wp['nodes']), extra=[],
                          gravity=wp.get('role') == 'gravity', E=Ew, nu=wm.get('poisson', nu),
                          gamma=wm.get('unit_weight_kn_m3', GAMMA_C), masonry=wm.get('type') == 'masonry'))
    wall_node_ids = set().union(*[w['ids'] for w in walls]) if walls else set()

    # ---------------- (0) connectivity audit of beam ends
    deg = {}
    for f in fms:
        for n in (f['start_node'], f['end_node']): deg[n] = deg.get(n, 0) + 1
    col_xy = {}
    for f in fms:
        if f['type'] == 'column':
            for n in (f['start_node'], f['end_node']):
                col_xy.setdefault(round(nodes[n][2], 3), []).append((n, nodes[n][:2]))
    beam_ends = [n for f in fms if f['type'] == 'beam' for n in (f['start_node'], f['end_node'])]
    col_nodes = {n for f in fms if f['type'] == 'column' for n in (f['start_node'], f['end_node'])}
    on_support = lambda n: n in col_nodes or n in wall_node_ids
    loose = sorted({n for n in beam_ends if not on_support(n)})
    out['n_beam_ends'] = len(beam_ends)
    out['n_beam_end_nodes_off_support'] = len(loose)
    out['n_dangling_beam_ends'] = sum(1 for n in beam_ends if deg.get(n, 0) == 1 and n not in wall_node_ids)
    moved = {}
    n_snap_col = n_snap_wall = 0
    if connect == 'snap':
        for n in loose:
            p = nodes[n]; z = round(p[2], 3)
            best = (snap_tol + 1e-9, None, None)
            for cid, cxy in col_xy.get(z, []):
                d = float(np.linalg.norm(p[:2] - cxy))
                if d < best[0]: best = (d, ('col', cid), np.r_[cxy, p[2]])
            for w in walls:
                for edge_z in (w['zt'], w['zb']):
                    if abs(edge_z - p[2]) > 1e-3: continue
                    d, t, q = _seg_proj(p[:2], w['a'], w['b'])
                    if d < best[0]: best = (d, ('wall', w, t), np.r_[q, p[2]])
            if best[1] is None: continue
            moved[n] = best[2]
            if best[1][0] == 'col': n_snap_col += 1
            else:
                n_snap_wall += 1
                w, t = best[1][1], best[1][2]
                if 1e-3 < t < 1 - 1e-3: w['extra'].append(t)
        # a point snapped onto the top edge of one storey's pier is also on the bottom edge of the pier above
        for w in walls:
            for w2 in walls:
                if w2 is w or abs(w2['zb'] - w['zt']) > 1e-3: continue
                if np.allclose(w2['a'], w['a'], atol=5e-3) and np.allclose(w2['b'], w['b'], atol=5e-3):
                    w2['extra'] = sorted(set(w2['extra']) | set(w['extra']))
    out['n_snapped_to_column'] = n_snap_col; out['n_snapped_to_wall'] = n_snap_wall
    pos = lambda n: moved.get(n, nodes[n])
    split_pts = []
    if conform:
        # (a) a frame end (column foot/head, beam end) on the top or bottom edge of a wall panel gets a mesh node
        ends = np.array([pos(n) for f in fms for n in (f['start_node'], f['end_node'])]) if fms else np.zeros((0, 3))
        n_wall_ins = 0
        for w in walls:
            for ez in (w['zb'], w['zt']):
                cand = ends[np.abs(ends[:, 2] - ez) < 1e-3] if len(ends) else ends
                for p in cand:
                    d, t, _ = _seg_proj(p[:2], w['a'], w['b'])
                    if d < 3e-3 and 1e-3 < t < 1 - 1e-3 and t not in w['extra']:
                        w['extra'].append(t); n_wall_ins += 1
        # (c) a wall that ends on another wall of the same storey (a T-junction) shares the vertical joint: the
        # through wall gets a mesh line there, so the two panels have common nodes over the full height
        n_tee = 0
        for w in walls:
            for w2 in walls:
                if w2 is w or abs(w2['zb'] - w['zb']) > 1e-3 or abs(w2['zt'] - w['zt']) > 1e-3: continue
                for p in (w2['a'], w2['b']):
                    d, t, _ = _seg_proj(p, w['a'], w['b'])
                    if d < 1e-3 and 1e-3 < t < 1 - 1e-3 and t not in w['extra']:
                        w['extra'].append(t); n_tee += 1
        out['n_conform_tee_lines'] = n_tee
        # (d) two walls of the same storey whose plan lines cross inside both (an L or T corner drawn with each
        # wall running past the other, typically by about a wall thickness) share a vertical mesh line at the
        # crossing; without it the two panels pass through each other unconnected, and finer meshes connect
        # them only where mesh nodes happen to fall within the 5 mm merge radius
        n_cross = 0
        for i_w, w in enumerate(walls):
            for w2 in walls[i_w + 1:]:
                if abs(w2['zb'] - w['zb']) > 1e-3 or abs(w2['zt'] - w['zt']) > 1e-3: continue
                d1 = w['b'] - w['a']; d2 = w2['b'] - w2['a']
                L1 = float(np.linalg.norm(d1)); L2 = float(np.linalg.norm(d2))
                den = float(d1[0] * d2[1] - d1[1] * d2[0])
                if L1 < 1e-6 or L2 < 1e-6 or abs(den) < 0.1 * L1 * L2: continue   # parallel within ~6 deg
                r = w2['a'] - w['a']
                t1 = float(r[0] * d2[1] - r[1] * d2[0]) / den; t2 = float(r[0] * d1[1] - r[1] * d1[0]) / den
                if not (1e-3 / L1 < t1 < 1 - 1e-3 / L1 and 1e-3 / L2 < t2 < 1 - 1e-3 / L2): continue
                for ww, tt in ((w, t1), (w2, t2)):
                    if all(abs(tt - x) > 1e-9 for x in ww['extra']): ww['extra'].append(tt)
                n_cross += 1
        out['n_conform_crossings'] = n_cross
        for w in walls:
            for w2 in walls:
                if w2 is w or abs(w2['zb'] - w['zt']) > 1e-3: continue
                if np.allclose(w2['a'], w['a'], atol=5e-3) and np.allclose(w2['b'], w['b'], atol=5e-3):
                    w2['extra'] = sorted(set(w2['extra']) | set(w['extra']))
        out['n_conform_wall_nodes'] = n_wall_ins
        # (b) frames are split at every joint they pass through (wall corners and mesh nodes, columns, other ends);
        # the wall mesh joints are added once the walls are meshed (below)
        split_pts = [p for p in ends]

    # ---------------- build OpenSees model
    ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6)
    key2tag, xyz = {}, {}
    # sliver panels (< SLIVER_M long, e.g. a pier split a few mm from its corner) get no element: a shell a few
    # millimetres wide makes the stiffness matrix singular, and skipping it would leave the two sides
    # disconnected. Their far edge is collapsed onto the near edge instead (alias), so both sides share joints.
    alias = [(w['b'], w['a'], w['zb'], w['zt']) for w in walls if float(np.linalg.norm(w['b'] - w['a'])) < SLIVER_M]
    def node_at(p):
        p = np.asarray(p, float)
        for _ in range(len(alias)):   # follow chains of adjacent slivers to the first near edge
            for b_, a_, zb_, zt_ in alias:
                if zb_ - 1e-3 <= p[2] <= zt_ + 1e-3 and float(np.linalg.norm(p[:2] - b_)) < 1e-3:
                    p = np.r_[a_, p[2]]; break
            else:
                break
        # merge within 5 mm, also across bin boundaries (the joints of one wall stack can differ by a few mm
        # between storeys after the connectivity step, and an exact bin lookup then splits the stack)
        k = (round(p[0] / 0.005), round(p[1] / 0.005), round(p[2] / 0.005))
        t = key2tag.get(k)
        if t is None:
            for dk in ((i, j, l) for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)):
                t2 = key2tag.get((k[0] + dk[0], k[1] + dk[1], k[2] + dk[2]))
                if t2 is not None and float(np.linalg.norm(xyz[t2] - np.asarray(p, float))) <= 0.005:
                    return t2
        if t is None:
            t = len(key2tag) + 1; key2tag[k] = t; xyz[t] = np.asarray(p, float)
            ops.node(t, float(p[0]), float(p[1]), float(p[2]))
        return t
    ele_nodes, ele_kind, ele_w, ele_dims = {}, {}, {}, {}
    ele_fac = {}   # beam tag -> (length, facade line loads) from the exporter (facade_walls='infill')
    base_line = {}
    sec_tags = {}; wall_base = set(); gwall_base = set(); support = set(); beam_chains = []
    ops.geomTransf('Linear', 1, 1.0, 0.0, 0.0)
    ops.geomTransf('Linear', 2, 0.0, 0.0, 1.0)
    out['n_sliver_panels'] = len(alias)
    for w in walls:
        L = float(np.linalg.norm(w['b'] - w['a'])); h = w['zt'] - w['zb']
        if L < SLIVER_M: continue   # collapsed onto its near edge (alias above)
        if w['gravity']:
            # gravity-only facade wall: storey-high axial struts at <= target_el spacing (end struts on the
            # panel corners, which the ring beam shares), each with the wall area of its tributary length and
            # GRAV_EI of its flexural stiffness, so the wall carries vertical load but almost no lateral load.
            # (Mirrors the ETABS modifiers f22 = 1, f11 = f12 = m = 0.001; an orthotropic shell crashes this
            # OpenSeesPy build.)
            nh = max(1, math.ceil(L / target_el))
            ts = sorted(set([i / nh for i in range(nh + 1)] + list(w['extra'])))
            ts = [t for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > 0.02 / L] if L > 0 else ts
            if len(ts) < 2: ts = [0.0, 1.0]   # a sliver panel still gets one element between its two ends
            if ts[-1] < 1.0: ts[-1] = 1.0
            for k, t in enumerate(ts):
                trib = L * ((ts[min(k + 1, len(ts) - 1)] - ts[max(k - 1, 0)]) / 2.0)
                p = w['a'] + (w['b'] - w['a']) * t
                i1, i2 = node_at(np.r_[p, w['zb']]), node_at(np.r_[p, w['zt']])
                A = w['t'] * trib; Iw = GRAV_EI * w['t'] * trib ** 3 / 12; It = GRAV_EI * trib * w['t'] ** 3 / 12
                tag = 200000 + len(ele_nodes) + 1
                ops.element('elasticBeamColumn', tag, i1, i2, A, w['E'], w['E'] / (2 * (1 + w['nu'])), It + Iw, Iw, It, 1)
                ele_nodes[tag] = (i1, i2); ele_kind[tag] = 'gwall'; ele_w[tag] = w['gamma'] * A * h
                ele_dims[tag] = (trib, w['t'])
                support.update((i1, i2))
                if w['zb'] < 1e-3: gwall_base.add(tag)    # element tags: base nodes may be shared with walls/columns
            continue
        if w['t'] not in sec_tags:
            sec_tags[w['t']] = len(sec_tags) + 10
            ops.section('ElasticMembranePlateSection', sec_tags[w['t']], crack * E, nu, w['t'], 0.0)
        nh = max(1, math.ceil(L / target_el)); nv = max(1, math.ceil(h / target_el))
        grid = [i / nh for i in range(nh + 1)]
        if conform and w['extra']:
            # a regular grid line within 2 cm of a joint line yields to it, so the joint is a mesh node
            grid = [t for t in grid if t in (0.0, 1.0) or all(abs(t - x) * L > 0.02 for x in w['extra'])]
        ts = sorted(set(grid + list(w['extra'])))
        # merge lines closer than 2 cm; under conform a joint line is kept down to the 5 mm joint-merge radius (a
        # wall meeting another 1-2 cm from its end would otherwise lose its only connection). The gap sits just
        # below the merge radius so that no joint is both too far to merge and too close to keep its line; a strip
        # whose two lines the merge collapses has no area and is skipped below
        gap = lambda t: (0.0049 if conform and (t > 1 - 1e-9 or any(abs(t - x) < 1e-9 for x in w['extra']))  # noqa: E731
                         else 0.02) / L
        ts = [t for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > gap(t)] if L > 0 else ts
        if len(ts) < 2: ts = [0.0, 1.0]   # a sliver panel still gets one element between its two ends
        if ts[-1] < 1.0: ts[-1] = 1.0
        g = [[node_at(np.r_[w['a'] + (w['b'] - w['a']) * t, w['zb'] + h * j / nv]) for t in ts] for j in range(nv + 1)]
        for j in range(nv):
            for i in range(len(ts) - 1):
                tag = 100000 + len(ele_nodes) + 1
                q4 = (g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i])
                if conform and len(set(q4)) < 4:
                    # a strip a few mm wide whose two sides were merged into the same joints (5 mm bins): no
                    # area, and its neighbours already share those joints
                    out['n_degenerate_shells'] = out.get('n_degenerate_shells', 0) + 1
                    continue
                ops.element('ShellMITC4', tag, *q4, sec_tags[w['t']])
                ele_nodes[tag] = q4; ele_kind[tag] = 'wall'
                ele_w[tag] = GAMMA_C * w['t'] * L * (ts[i + 1] - ts[i]) * h / nv
        if w['zb'] < 1e-3:
            wall_base.update(g[0])
            # base joints of this wall with its direction and line coordinate (line_shears)
            dxy = w['b'] - w['a']; horiz = abs(dxy[0]) >= abs(dxy[1])
            for t_ in g[0]:
                base_line[t_] = ('X' if horiz else 'Y', float((w['a'][1] + w['b'][1]) / 2 if horiz else (w['a'][0] + w['b'][0]) / 2))
        for row in g: support.update(row)
    n_split = 0; n_spandrel = 0
    def _on_wall(p):
        # on the top or bottom edge of a wall panel (where the wall's own mesh joints already split a beam)
        for w in walls:
            for ez in (w['zb'], w['zt']):
                if abs(p[2] - ez) < 1e-3 and _seg_proj(p[:2], w['a'], w['b'])[0] < 3e-3: return True
        return False
    def _coupling_wall_t(p1, p2):
        # beam in the plane of a wall pier at each end, with no wall under its mid-point: a coupling beam over an
        # opening. Returns the (smaller) pier thickness, or None.
        d = p2[:2] - p1[:2]; L = float(np.linalg.norm(d))
        if L < 0.1 or abs(p1[2] - p2[2]) > 1e-3: return None
        u = d / L; ts_ = []
        for p in (p1, p2):
            t_end = None
            for w in walls:
                if abs(w['zt'] - p[2]) > 1e-3: continue
                wd = w['b'] - w['a']; wl = float(np.linalg.norm(wd))
                if wl < 1e-6 or abs(u[0] * wd[1] - u[1] * wd[0]) / wl > 0.02: continue
                if _seg_proj(p[:2], w['a'], w['b'])[0] < 1e-3: t_end = w['t']; break
            if t_end is None: return None
            ts_.append(t_end)
        mid = (p1 + p2) / 2
        for w in walls:
            if abs(w['zt'] - mid[2]) < 1e-3 and _seg_proj(mid[:2], w['a'], w['b'])[0] < 1e-3: return None
        return min(ts_)
    if conform:
        split_pts = list(split_pts) + [xyz[t] for t in xyz]
        if beam_sub > 1:
            # subdivision points of every horizontal beam, so collinear beams that overlap share all their joints
            for f in fms:
                if f['type'] != 'beam': continue
                q1, q2 = pos(f['start_node']), pos(f['end_node'])
                if abs(float(q2[2] - q1[2])) > np.linalg.norm(q2[:2] - q1[:2]): continue
                split_pts += [q for q in (q1 + (q2 - q1) * k / beam_sub for k in range(1, beam_sub)) if not _on_wall(q)]
        split_pts = np.array(split_pts).reshape(-1, 3)
    for f in fms:
        p1, p2 = pos(f['start_node']), pos(f['end_node'])
        s = secs[f['section']]; bw, dd = s['width_m'], s['depth_m']
        # local axes: beams use vecxz = global Z, so local z is vertical and vertical bending is about local y;
        # Iy therefore takes the strong-axis value b*d^3/12 (depth d vertical). Columns are square.
        A = bw * dd; Iy = bw * dd ** 3 / 12; Iz = dd * bw ** 3 / 12
        if spandrel_h > 0 and f['type'] == 'beam':
            tw = _coupling_wall_t(p1, p2)
            if tw:
                bw, dd = tw, max(dd, spandrel_h); A = bw * dd; Iy = bw * dd ** 3 / 12; Iz = dd * bw ** 3 / 12
                n_spandrel += 1
        aa, bb = max(bw, dd), min(bw, dd)
        J = aa * bb ** 3 * (1 / 3 - 0.21 * bb / aa * (1 - bb ** 4 / (12 * aa ** 4)))
        i1, i2 = node_at(p1), node_at(p2)
        if i1 == i2: continue
        if conform:
            # the joints the ends were merged into (within 5 mm, e.g. a wall corner): the member runs between
            # them, so its intermediate joints are found on that line
            p1, p2 = xyz[i1].copy(), xyz[i2].copy()
        # steeper than 45 deg -> vertical-member transformation (vecxz = X); a column whose ends differ by a few mm
        # in plan otherwise received vecxz = Z, nearly parallel to its axis, and crashed OpenSees natively
        vert = abs(float(p2[2] - p1[2])) > np.linalg.norm(p2[:2] - p1[:2])
        Lf = float(np.linalg.norm(p2 - p1))
        nsub = beam_sub if (f['type'] == 'beam' and not vert and beam_sub > 1) else 1
        ts_f = [k / nsub for k in range(nsub + 1)]
        if conform and len(split_pts):
            ab = p2 - p1; tt = (split_pts - p1) @ ab / (Lf * Lf)
            dd_ = np.linalg.norm(split_pts - (p1 + tt[:, None] * ab), axis=1)
            # 3 mm: a beam along an oblique wall top can be off the wall's mesh line by 1-2 mm (below the 5 mm joint
            # merge used everywhere else)
            ins = sorted({round(float(t), 6) for t in tt[(dd_ < 3e-3) & (tt > 1e-4) & (tt < 1 - 1e-4)]})
            if nsub > 1:
                # a subdivision point on a wall edge would be a joint inside the wall edge (the beam rests on the
                # wall); there the wall mesh joints already split the beam
                ts_f = [t for t in ts_f if t in (0.0, 1.0) or not _on_wall(p1 + (p2 - p1) * t)]
            if ins:
                n_split += len(ins)
                ts_f = sorted(set(ts_f) | set(ins))
            # both ends always stay; an interior point closer than 4.9 mm to the last kept point or to the far end is
            # dropped (the earlier filter could drop every point of a member shorter than about 2 cm, end included,
            # and so remove the member). 4.9 mm, just below the 5 mm joint merge, as for the wall mesh lines: a
            # joint exactly 5 mm from an end is then a node of the member, not a joint inside it
            kept = [0.0]
            for t in ts_f:
                if 0.0 < t < 1.0 and (t - kept[-1]) * Lf > 0.0049 and (1.0 - t) * Lf > 0.0049: kept.append(t)
            ts_f = kept + [1.0]
        nseg = len(ts_f) - 1
        chain = [i1] + [node_at(p1 + (p2 - p1) * t) for t in ts_f[1:-1]] + [i2]
        if (beam_sub > 1 or conform) and f['type'] == 'beam' and not vert: beam_chains.append(chain)
        for k in range(nseg):
            if chain[k] == chain[k + 1]: continue
            tag = 200000 + len(ele_nodes) + 1
            ops.element('elasticBeamColumn', tag, chain[k], chain[k + 1], A, E, Gm, crack * J, crack * Iy, crack * Iz,
                        1 if vert else 2)
            ele_dims[tag] = (bw, dd)
            if f.get('loads'):
                # facade line loads (relative positions d1..d2 on the whole member) -> this sub-element's share
                a0, a1 = ts_f[k], ts_f[k + 1]; nsub = 1.0 / (a1 - a0)
                sub = [dict(l, d1=(max(l['d1'], a0) - a0) * nsub, d2=(min(l['d2'], a1) - a0) * nsub)
                       for l in f['loads'] if min(l['d2'], a1) > max(l['d1'], a0)]
                if sub: ele_fac[tag] = (Lf * (a1 - a0), sub)
            ele_nodes[tag] = (chain[k], chain[k + 1]); ele_kind[tag] = f['type']
            ele_w[tag] = GAMMA_C * A * Lf * (ts_f[k + 1] - ts_f[k])
        if f['type'] == 'column': support.update((i1, i2))

    # ---------------- remove floating sub-assemblies (no element path to the base)
    par = {t: t for t in xyz}
    def fnd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for en in ele_nodes.values():
        for k in en[1:]: par[fnd(en[0])] = fnd(k)
    based = {fnd(t) for t, p in xyz.items() if p[2] < 1e-3}
    float_ele = [e for e, en in ele_nodes.items() if fnd(en[0]) not in based]
    out['n_frame_splits'] = n_split; out['n_spandrel_beams'] = n_spandrel
    out['n_float_members'] = sum(1 for e in float_ele if ele_kind[e] in ('beam', 'column'))
    out['n_float_beams'] = sum(1 for e in float_ele if ele_kind[e] == 'beam')
    out['n_beams'] = sum(1 for f in fms if f['type'] == 'beam')
    out['float_frac'] = out['n_float_beams'] / max(out['n_beams'], 1)
    out['float_weight_kN'] = sum(ele_w[e] for e in float_ele)
    for e in float_ele:
        ops.remove('element', e); ele_nodes.pop(e)
    used = {t for en in ele_nodes.values() for t in en}
    for t in [t for t in list(xyz) if t not in used]:
        ops.remove('node', t); xyz.pop(t)
    support &= set(xyz); wall_base &= set(xyz); gwall_base &= set(ele_nodes)
    # base force carried by the gravity-wall struts themselves (global end forces at their base node); a
    # node reaction would also include any wall or column that shares the base node
    g_base = lambda dof: sum(ops.eleForce(e)[dof - 1] for e in gwall_base)

    if audit_mesh:
        # a joint strictly inside an element edge that is not a node of that element is not connected to it:
        # a non-conforming shell mesh (e.g. across the cut of a split pier) or a beam end resting on a wall edge
        # between mesh nodes
        tags_a = np.array(list(xyz)); P = np.array([xyz[t] for t in tags_a])
        edges = set()
        for e, en in ele_nodes.items():
            pairs = [(en[i], en[(i + 1) % len(en)]) for i in range(len(en))] if len(en) == 4 else [tuple(en)]
            for a_, b_ in pairs: edges.add((min(a_, b_), max(a_, b_), ele_kind[e]))
        hang, hang_edges = set(), {'wall': 0, 'beam': 0, 'column': 0, 'gwall': 0}
        for a_, b_, kind in edges:
            pa, pb = xyz[a_], xyz[b_]; ab = pb - pa; L2 = float(ab @ ab)
            if L2 < 1e-10: continue
            lo, hi = np.minimum(pa, pb) - 1e-3, np.maximum(pa, pb) + 1e-3
            m = np.all((P >= lo) & (P <= hi), axis=1)
            if m.sum() <= 2: continue
            Q = P[m]; t = (Q - pa) @ ab / L2
            d = np.linalg.norm(Q - (pa + t[:, None] * ab), axis=1)
            inner = (d < 1e-3) & (t > 1e-6) & (t < 1 - 1e-6)
            if inner.any():
                hang.update(int(x) for x in tags_a[m][inner]); hang_edges[kind] = hang_edges.get(kind, 0) + 1
        out['n_hanging_nodes'] = len(hang); out['hanging_edges'] = hang_edges; out['n_element_edges'] = len(edges)

    # ---------------- gravity loads (self-weight to element nodes)
    load = {}
    def add(t, w): load[t] = load.get(t, 0.0) + w
    for e, en in ele_nodes.items():
        for t in en: add(t, ele_w[e] / len(en))
    # facade infill line loads (facade_walls='infill'): in the gravity case a uniform load on the beam (its total
    # facade force over the beam length; the overlap is usually the whole beam); in the seismic mass, the
    # end-joint shares
    fac_tot, fac_nodal, W_facade = {}, {}, 0.0
    for e, (Lb, lds) in ele_fac.items():
        if e not in ele_nodes: continue
        i1, i2 = ele_nodes[e]
        for l in lds:
            F = l['w_kn_m'] * Lb * (l['d2'] - l['d1']); dc = 0.5 * (l['d1'] + l['d2'])
            fac_tot[e] = fac_tot.get(e, 0.0) + F; W_facade += F
            fac_nodal[i1] = fac_nodal.get(i1, 0.0) + F * (1 - dc); fac_nodal[i2] = fac_nodal.get(i2, 0.0) + F * dc
    out['W_facade_kN'] = W_facade
    W_wall = sum(ele_w[e] for e in ele_nodes if ele_kind[e] in ('wall', 'gwall'))
    W_frame = sum(ele_w[e] for e in ele_nodes if ele_kind[e] not in ('wall', 'gwall'))
    base = [t for t, p in xyz.items() if p[2] < 1e-3]
    for t in base: ops.fix(t, 1, 1, 1, 1, 1, 1)

    # ---------------- diaphragms, lumped mass, slab gravity load
    slabs = {}
    for sl in M.get('slabs', []):
        P = np.array([nodes[n] for n in sl['nodes']])
        slabs.setdefault(round(P[:, 2].mean(), 3), []).append(P[:, :2])
    slab_t = M['slab_sections'][0]['thickness_m'] if M.get('slab_sections') else 0.15
    fl = (M.get('metadata') or {}).get('floor_loads') or {}
    sdl = float(sdl if sdl is not None else fl.get('sdl_kpa', SDL))
    live = float(live if live is not None else fl.get('live_kpa', LIVE))
    psi2 = float(fl.get('psi2', PSI2))
    q_mass = GAMMA_C * slab_t + sdl + psi2 * live
    q_grav = GAMMA_C * slab_t + sdl + live
    masters, smass, W_slab, A_floor, ext = {}, {}, 0.0, 0.0, {}
    beam_load = {}; beams_at = {}
    for e, en in ele_nodes.items():
        if ele_kind[e] == 'beam':
            p1, p2 = xyz[en[0]], xyz[en[1]]
            if abs(p1[2] - p2[2]) < 1e-3 and np.linalg.norm(p2[:2] - p1[:2]) > 1e-3:
                beams_at.setdefault(round(float(p1[2]), 3), []).append((e, p1[:2], p2[:2]))
    self_load = dict(load)
    for t, w in fac_nodal.items(): self_load[t] = self_load.get(t, 0.0) + w   # facade mass
    for z in levels:
        lvl = [t for t, p in xyz.items() if abs(p[2] - z) < 1e-3]
        polys = slabs.get(z, [])
        if not lvl or not polys: continue
        props = [_poly_props(pp) for pp in polys]
        allp = np.vstack(polys); ext[z] = allp.max(0) - allp.min(0)   # floor dimensions L_x, L_y
        At = sum(p[0] for p in props)
        cen = sum(p[0] * p[1] for p in props) / At
        Ip = sum(p[2] + p[0] * float(np.sum((p[1] - cen) ** 2)) for p in props)
        iz = levels.index(z)
        z_lo = levels[iz - 1] if iz > 0 else 0.0
        z_hi = levels[iz + 1] if iz + 1 < len(levels) else z
        if conform:
            # each joint's self-weight once: joints exactly at mid-storey (a mesh row there) count half to each
            # floor. The published check counts them in both floors, which overstates the seismic mass by up to
            # ~4% at the 0.75 m mesh (more on coarser meshes)
            lo_b, hi_b = (z_lo + z) / 2, ((z + z_hi) / 2 if iz + 1 < len(levels) else np.inf)
            def _share(zt):
                if zt < lo_b - 1e-6 or zt > hi_b + 1e-6: return 0.0
                return 0.5 if abs(zt - lo_b) <= 1e-6 or abs(zt - hi_b) <= 1e-6 else 1.0
            w_self = sum(w * _share(xyz[t][2]) for t, w in self_load.items())
        else:
            w_self = sum(w for t, w in self_load.items() if (z_lo + z) / 2 - 1e-6 < xyz[t][2] <= (z + z_hi) / 2 + 1e-6)
        m = (q_mass * At + w_self) / G_ACC
        mt = 900000 + len(masters) + 1
        ops.node(mt, float(cen[0]), float(cen[1]), float(z)); ops.fix(mt, 0, 0, 1, 1, 1, 0)
        ops.mass(mt, m, m, 0.0, 0.0, 0.0, m * Ip / At)
        ops.rigidDiaphragm(3, mt, *lvl)
        masters[z] = mt; smass[z] = m; A_floor += At
        sup_l = [t for t in lvl if t in support] or lvl
        sxy = np.array([xyz[t][:2] for t in sup_l])
        for poly, (A, _, _) in zip(polys, props):
            xs = np.arange(poly[:, 0].min(), poly[:, 0].max() + 0.25, 0.25)
            ys = np.arange(poly[:, 1].min(), poly[:, 1].max() + 0.25, 0.25)
            X, Y = [v.ravel() for v in np.meshgrid(xs, ys)]
            ins = _point_in_poly(X, Y, poly)
            if not ins.any(): continue
            pts = np.c_[X[ins], Y[ins]]
            idx = np.empty(len(pts), int)
            for k0 in range(0, len(pts), 2000):
                blk = pts[k0:k0 + 2000]
                idx[k0:k0 + 2000] = np.argmin(((blk[:, None, :] - sxy[None]) ** 2).sum(-1), 1)
            q = q_grav * A / len(pts)
            if slab_load == 'members' and beams_at.get(z):
                # each slab sample goes to the nearest load-carrying member: a vertical-support joint or a beam
                bt = beams_at[z]; Aa = np.array([b[1] for b in bt]); Bb = np.array([b[2] for b in bt])
                AB = Bb - Aa; L2 = np.maximum((AB ** 2).sum(1), 1e-12)
                for k0 in range(0, len(pts), 2000):
                    blk = pts[k0:k0 + 2000]
                    ds = np.sqrt(((blk[:, None, :] - sxy[None]) ** 2).sum(-1).min(1))
                    tt = np.clip(((blk[:, None, :] - Aa[None]) * AB[None]).sum(-1) / L2[None], 0, 1)
                    db = np.sqrt((((Aa[None] + tt[..., None] * AB[None]) - blk[:, None, :]) ** 2).sum(-1))
                    jb = db.argmin(1); dbm = db[np.arange(len(blk)), jb]
                    for kk in range(len(blk)):
                        if dbm[kk] < ds[kk] - 1e-9:
                            beam_load[bt[jb[kk]][0]] = beam_load.get(bt[jb[kk]][0], 0.0) + q
                        else:
                            add(sup_l[idx[k0 + kk]], q)
            else:
                for k in idx: add(sup_l[k], q)
            W_slab += q_grav * A
    out.update(n_nodes=len(xyz), n_shell=sum(1 for e in ele_nodes if ele_kind[e] == 'wall'),
               n_gwall_struts=sum(1 for e in ele_nodes if ele_kind[e] == 'gwall'),
               n_frame=sum(1 for e in ele_nodes if ele_kind[e] not in ('wall', 'gwall')), n_dof=6 * len(xyz), H=H,
               n_stories=len(levels), floor_area_m2=A_floor, W_gravity_kN=W_wall + W_frame + W_slab + W_facade)
    out['W_seismic_kN'] = sum(smass.values()) * G_ACC
    out['floor_loads'] = dict(slab_t_m=slab_t, sdl_kpa=sdl, live_kpa=live, psi2=psi2, q_mass_kpa=q_mass)

    def _setup():
        ops.wipeAnalysis()
        ops.constraints('Transformation'); ops.numberer('RCM'); ops.system('UmfPack')
        ops.test('NormDispIncr', 1e-8, 10); ops.algorithm('Linear')

    # ---------------- (1) gravity
    _setup(); ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
    applied = 0.0
    for t, w in load.items():
        if xyz[t][2] > 1e-3:
            ops.load(t, 0, 0, -w, 0, 0, 0); applied += w
    for e, wtot in beam_load.items():
        en = ele_nodes[e]; Lb = float(np.linalg.norm(xyz[en[1]][:2] - xyz[en[0]][:2]))
        ops.eleLoad('-ele', e, '-type', '-beamUniform', 0.0, -wtot / Lb); applied += wtot
    for e, wtot in fac_tot.items():
        en = ele_nodes[e]; Lb = float(np.linalg.norm(xyz[en[1]] - xyz[en[0]]))
        ops.eleLoad('-ele', e, '-type', '-beamUniform', 0.0, -wtot / Lb); applied += wtot
    out['slab_share_on_beams'] = sum(beam_load.values()) / max(W_slab, 1e-9)
    ops.integrator('LoadControl', 1.0); ops.analysis('Static')
    out['gravity_ok'] = ops.analyze(1) == 0
    if out['gravity_ok']:
        ops.reactions()
        Rz = sum(ops.nodeReaction(t, 3) for t in base)
        out['equilibrium_err'] = abs(Rz - applied) / applied
        uz_all = np.array([-1000 * ops.nodeDisp(t, 3) for t in xyz])
        uz_sup = np.array([-1000 * ops.nodeDisp(t, 3) for t in support if xyz[t][2] > 1e-3])
        out['max_uz_support_mm'] = float(uz_sup.max()) if len(uz_sup) else float('nan')
        out['max_uz_mm'] = float(uz_all.max()); out['n_uz_gt25mm'] = int((uz_all > 25).sum())
        # beam mid-span deflection under the slab line load (simply-supported bound on the span term)
        mids, ratios = [], []
        for e in set(beam_load) | set(fac_tot):
            wtot = beam_load.get(e, 0.0) + fac_tot.get(e, 0.0)   # slab share + facade infill
            en = ele_nodes[e]; Lb = float(np.linalg.norm(xyz[en[1]][:2] - xyz[en[0]][:2]))
            bw_, dd_ = ele_dims[e]; Ib = bw_ * dd_ ** 3 / 12
            dm = -500 * (ops.nodeDisp(en[0], 3) + ops.nodeDisp(en[1], 3)) + 1000 * 5 * (wtot / Lb) * Lb ** 4 / (384 * E * Ib)
            mids.append(dm); ratios.append(Lb * 1000 / max(dm, 1e-9))
        out['max_beam_mid_mm'] = float(max(mids)) if mids else 0.0
        out['min_span_over_defl'] = float(min(ratios)) if ratios else float('nan')
        if beam_chains:
            # direct reading on the beam nodes: absolute deflection, and for every span between vertical supports
            # the deflection relative to the chord between them (the quantity span/deflection limits refer to)
            absm, relm, rat, cant = [], [], [], []
            for ch in beam_chains:
                if not all(t in xyz for t in ch): continue
                uz = np.array([-1000 * ops.nodeDisp(t, 3) for t in ch])
                xs = np.array([float(np.linalg.norm(xyz[t][:2] - xyz[ch[0]][:2])) for t in ch])
                absm.append(float(uz.max()))
                sup = [0] + [k for k in range(1, len(ch) - 1) if ch[k] in support] + [len(ch) - 1]
                # a chain end with no column or wall under it, beyond the last support of the chain: a cantilever
                # (or a beam that only meets other unsupported beams). Its tip is measured against that support,
                # since the chord between the chain ends would treat the free end as supported.
                inner = [k for k in range(len(ch)) if ch[k] in support]
                if inner:
                    for tip, s_ in ((0, inner[0]), (len(ch) - 1, inner[-1])):
                        if tip == s_ or ch[tip] in support: continue
                        cant.append((float(uz[tip] - uz[s_]), abs(xs[tip] - xs[s_])))
                for a_, b_ in zip(sup[:-1], sup[1:]):
                    if b_ - a_ < 2: continue
                    Ls = xs[b_] - xs[a_]
                    chord = uz[a_] + (uz[b_] - uz[a_]) * (xs[a_ + 1:b_] - xs[a_]) / max(Ls, 1e-9)
                    r = float((uz[a_ + 1:b_] - chord).max())
                    relm.append(r); rat.append(Ls * 1000 / max(r, 1e-9))
            out['max_beam_mid_mm'] = float(max(absm)) if absm else 0.0
            out['max_beam_rel_mm'] = float(max(relm)) if relm else 0.0
            out['min_span_over_defl'] = float(min(rat)) if rat else float('nan')
            ci = int(np.argmax([c[0] for c in cant])) if cant else -1
            out['n_cantilever_tips'] = len(cant)
            out['max_cantilever_tip_mm'] = cant[ci][0] if cant else 0.0
            out['max_cantilever_len_m'] = cant[ci][1] if cant else 0.0
            out['beam_mid_method'] = f'direct, {beam_sub} elements per beam' + (', split at joints' if conform else '')
        else:
            out['beam_mid_method'] = 'end average + 5wL^4/384EI'
        out['wall_share_gravity'] = sum(ops.nodeReaction(t, 3) for t in wall_base) / Rz
        out['gwall_share_gravity'] = g_base(3) / Rz
        tags = list(xyz); worst = np.argsort(-uz_all)[:5]
        inc = {}
        for e, en in ele_nodes.items():
            for t in en: inc.setdefault(t, []).append(ele_kind[e])
        out['worst_uz'] = [(round(float(uz_all[i]), 1), [round(float(c), 2) for c in xyz[tags[i]]], inc.get(tags[i], [])) for i in worst]
    ops.remove('loadPattern', 1); ops.reset()

    # ---------------- (2) modal analysis on condensed diaphragm DOFs (mass lumped at masters only)
    mdofs = [(z, mt, d) for z, mt in masters.items() for d in (1, 2, 6)]
    Fm = np.zeros((len(mdofs), len(mdofs))); ok_all = True
    for j, (_, mtj, dj) in enumerate(mdofs):
        _setup(); ops.timeSeries('Linear', 100 + j); ops.pattern('Plain', 100 + j, 100 + j)
        ops.load(mtj, *[1.0 if k == dj else 0.0 for k in range(1, 7)])
        ops.integrator('LoadControl', 1.0); ops.analysis('Static')
        if ops.analyze(1) != 0: ok_all = False; break
        for i, (_, mti, di) in enumerate(mdofs): Fm[i, j] = ops.nodeDisp(mti, di)
        ops.remove('loadPattern', 100 + j); ops.reset()
    out['eigen_ok'] = False
    if ok_all:
        from scipy.linalg import eigh
        Kc = np.linalg.inv((Fm + Fm.T) / 2)
        Mc = np.diag([smass[z] if d in (1, 2) else ops.nodeMass(mt, 6) for z, mt, d in mdofs])
        lam, phi = eigh(Kc, Mc)
        if lam.min() > 0:
            T = 2 * np.pi / np.sqrt(lam)
            out['T1'], out['T2'], out['T3'] = (float(x) for x in T[:3])
            def eff(dsel):
                r = np.array([1.0 if d == dsel else 0.0 for _, _, d in mdofs])
                Lm = phi.T @ Mc @ r; mm = np.einsum('ji,jk,ki->i', phi, Mc, phi)
                return Lm ** 2 / mm / (r @ Mc @ r)
            ex, ey, er = eff(1), eff(2), eff(6)
            out['mode_dir'] = ''.join('X' if ex[i] >= max(ey[i], er[i]) else 'Y' if ey[i] >= er[i] else 'T' for i in range(3))
            out['mode1_mx'], out['mode1_my'], out['mode1_rz'] = float(ex[0]), float(ey[0]), float(er[0])
            out['T_X'] = float(T[int(np.argmax(ex))]); out['T_Y'] = float(T[int(np.argmax(ey))])
            out['T_rz'] = float(T[int(np.argmax(er))])
            out['eigen_ok'] = True

    # ---------------- (3) lateral force pattern (EN 1998 distribution, V = elf_coeff * W)
    smz = sum(smass[z] * z for z in masters)
    for d, dof in (('X', 1), ('Y', 2)):
        _setup(); ops.timeSeries('Linear', 10 + dof); ops.pattern('Plain', 10 + dof, 10 + dof)
        for z, mt in masters.items():
            F = elf_coeff * out['W_seismic_kN'] * smass[z] * z / smz
            ops.load(mt, F * (dof == 1), F * (dof == 2), 0, 0, 0, 0)
        ops.integrator('LoadControl', 1.0); ops.analysis('Static')
        if ops.analyze(1) == 0:
            ops.reactions()
            V = -sum(ops.nodeReaction(t, dof) for t in base)
            out[f'wall_shear_share_{d}'] = -sum(ops.nodeReaction(t, dof) for t in wall_base) / V
            out[f'gwall_shear_share_{d}'] = -g_base(dof) / V
            if line_shears:
                lines = []   # [coordinate, shear] clusters of walls parallel to the load
                for t_, (o_, c_) in sorted(base_line.items(), key=lambda kv: kv[1][1]):
                    if o_ != d: continue
                    v_ = -ops.nodeReaction(t_, dof)
                    if lines and abs(c_ - lines[-1][0]) <= 0.4: lines[-1][1] += v_
                    else: lines.append([c_, v_])
                out[f'line_shear_{d}'] = [[round(c_, 3), round(v_ / V, 5)] for c_, v_ in lines]
            zr = max(masters); u_c = ops.nodeDisp(masters[zr], dof)
            roof = [t for t, p in xyz.items() if abs(p[2] - zr) < 1e-3]
            u_max = max(abs(ops.nodeDisp(t, dof)) for t in roof)
            out[f'roof_drift_{d}'] = abs(u_c) / H
            out[f'torsion_ratio_{d}'] = u_max / max(abs(u_c), 1e-12)
        ops.remove('loadPattern', 10 + dof); ops.reset()
        if acc_ecc > 0:
            # EN 1998-1 4.3.2 / 4.3.3.3.3: storey torque M = F * e_a, e_a = +-acc_ecc * L perpendicular to the action
            tr, ed = [], []
            for sgn in (1, -1):
                pid = 20 + 2 * dof + (sgn < 0)
                _setup(); ops.timeSeries('Linear', pid); ops.pattern('Plain', pid, pid)
                for z, mt in masters.items():
                    F = elf_coeff * out['W_seismic_kN'] * smass[z] * z / smz
                    e_a = sgn * acc_ecc * float(ext[z][1 if dof == 1 else 0])
                    ops.load(mt, F * (dof == 1), F * (dof == 2), 0, 0, 0, F * e_a)
                ops.integrator('LoadControl', 1.0); ops.analysis('Static')
                if ops.analyze(1) == 0:
                    zr = max(masters); u_c = ops.nodeDisp(masters[zr], dof)
                    u_max = max(abs(ops.nodeDisp(t, dof)) for t, p in xyz.items() if abs(p[2] - zr) < 1e-3)
                    tr.append(u_max / max(abs(u_c), 1e-12)); ed.append(u_max / H)
                ops.remove('loadPattern', pid); ops.reset()
            if tr:
                out[f'torsion_ratio_{d}_acc'] = float(max(tr)); out[f'edge_drift_{d}_acc'] = float(max(ed))

    out['EC8_T1_walls'] = 0.05 * H ** 0.75
    out['ok'] = bool(out.get('gravity_ok') and out.get('eigen_ok'))
    out['seconds'] = time.time() - t0
    ops.wipe()
    return out


if __name__ == '__main__':
    mode = sys.argv[2] if len(sys.argv) > 2 else 'as_exported'
    print(json.dumps(analyse(sys.argv[1], connect=mode), indent=1, default=float))
