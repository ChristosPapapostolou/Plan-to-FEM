"""
Stage 5 - ETABS Export
=======================
Converts the Stage 4 enriched floor plan into a 3D ETABS structural model.

Takes the 2D wall layout with shear wall predictions and:
  1. Extrudes walls vertically using the floor height
  2. Defines concrete material and wall section properties
  3. Creates shear wall panels as ETABS Area objects (shell elements)
  4. Creates non-shear-wall segments as frame elements
  5. Handles partial shear walls via sw_ratio_left / sw_ratio_right
  6. Supports multi-story stacking

Data flow:
  Stage 4 enriched JSON  ->  ETABSHandler  ->  ETABS .edb model
                         ->  or standalone JSON for other FEM software

Usage:
  # With live ETABS connection
  from pipeline.stage5_etabs_export import ETABSExporter
  exporter = ETABSExporter(enriched_json, n_stories=10, floor_height=2.8)
  exporter.build_model()       # builds node/element lists
  exporter.push_to_etabs()     # sends to ETABS via COM

  # Without ETABS (export JSON for other FEM tools)
  exporter.export_json("model_fem.json")

References:
  [1] CSI ETABS API Documentation
  [2] Zhao et al., Adv. Eng. Informatics 55 (2023) 101886
"""

from __future__ import annotations
import json, logging, math, os, uuid
from dataclasses import dataclass, field
from typing import Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


# ======================================================================
# Data classes for the 3D structural model
# ======================================================================

@dataclass
class Node3D:
    """A point in 3D space."""
    id: str = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_dict(self):
        return {"id": self.id, "x": round(self.x, 4),
                "y": round(self.y, 4), "z": round(self.z, 4)}


@dataclass
class WallPanel:
    """
    A rectangular wall panel (ETABS Area/Shell element).
    Defined by 4 corner node IDs (bottom-left, bottom-right, top-right, top-left).
    """
    id: str = ""
    nodes: list = field(default_factory=list)  # 4 node IDs
    section: str = ""
    thickness_m: float = 0.20
    is_shear_wall: bool = False
    story: int = 0
    wall_id: str = ""      # parent wall from Stage 2
    rect_id: str = ""      # parent rect from Stage 2
    # "shear" (lateral + gravity), "gravity" (facade wall that carries the floor but no lateral load,
    # see ETABSExporter._find_facade_runs) or "partition" (wall_mode="all", non-structural)
    role: str = ""

    def to_dict(self):
        return {
            "id": self.id, "type": "wall",
            "nodes": self.nodes, "section": self.section,
            "thickness_m": self.thickness_m,
            "is_shear_wall": self.is_shear_wall,
            "role": self.role or ("shear" if self.is_shear_wall else "partition"),
            "story": self.story,
        }


@dataclass
class FrameMember:
    """A beam/column frame element between two nodes."""
    id: str = ""
    start_node: str = ""
    end_node: str = ""
    section: str = ""
    member_type: str = "beam"  # beam, column, brace
    story: int = 0
    # Columns only: the rule that placed the column (see ETABSExporter._add_column) and,
    # after tributary sizing, the floor area it carries on its storey (m2; -1 = not computed).
    source: str = ""
    trib_area_m2: float = -1.0
    # Beams only: distributed gravity loads, e.g. facade infill (pattern "FACADE"):
    # {"pattern", "d1", "d2" (relative distances from start_node), "w_kn_m"}
    loads: list = field(default_factory=list)

    def to_dict(self):
        d = {
            "id": self.id, "type": self.member_type,
            "start_node": self.start_node, "end_node": self.end_node,
            "section": self.section, "story": self.story,
        }
        if self.member_type == "column":
            d["source"] = self.source
            if self.trib_area_m2 >= 0:
                d["trib_area_m2"] = round(self.trib_area_m2, 3)
        if self.loads:
            d["loads"] = [dict(l) for l in self.loads]
        return d


@dataclass
class Slab:
    """
    A floor slab panel (ETABS Area/Shell element) covering a story footprint.
    Defined by N boundary node IDs (CCW) and carries a rigid diaphragm.
    """
    id: str = ""
    nodes: list = field(default_factory=list)  # boundary node IDs (CCW)
    section: str = ""
    thickness_m: float = 0.20
    story: int = 0
    diaphragm: str = ""

    def to_dict(self):
        return {
            "id": self.id, "type": "slab",
            "nodes": self.nodes, "section": self.section,
            "thickness_m": self.thickness_m,
            "story": self.story, "diaphragm": self.diaphragm,
        }


@dataclass
class WallSection:
    """A wall section property (concrete shell)."""
    name: str = ""
    material: str = "CONC"
    thickness_m: float = 0.20
    is_shear_wall: bool = True
    role: str = ""
    # ETABS shell property modifiers (f11, f22, f12, m11, m22, m12, v13, v23, mass, weight); None = all 1.
    # Local axis 1 is horizontal along the wall, axis 2 vertical.
    modifiers: Optional[list] = None

    def to_dict(self):
        d = {"name": self.name, "material": self.material,
             "thickness_m": self.thickness_m,
             "role": self.role or ("shear" if self.is_shear_wall else "partition")}
        if self.modifiers:
            d["modifiers"] = dict(zip(("f11", "f22", "f12", "m11", "m22", "m12", "v13", "v23", "mass", "weight"),
                                      self.modifiers))
        return d


# Gravity-only facade wall: full vertical membrane stiffness (f22) and weight/mass, 0.1% of the horizontal
# membrane, in-plane shear and bending stiffness, so the panel carries the floor without joining the
# lateral system (at 1% the panels of small MSD plans with few short shear walls still drew up to 13% of
# the base shear in the OpenSees check).
GRAVITY_WALL_MODIFIERS = [0.001, 1.0, 0.001, 0.001, 0.001, 0.001, 1.0, 1.0, 1.0, 1.0]


@dataclass
class BeamSection:
    """A concrete beam frame section (depth x width)."""
    name: str = ""
    material: str = "CONC"
    width_m: float = 0.30
    depth_m: float = 0.50

    def to_dict(self):
        return {"name": self.name, "material": self.material,
                "width_m": self.width_m, "depth_m": self.depth_m}


@dataclass
class SlabSection:
    """A concrete floor slab section (shell)."""
    name: str = ""
    material: str = "CONC"
    thickness_m: float = 0.20

    def to_dict(self):
        return {"name": self.name, "material": self.material,
                "thickness_m": self.thickness_m}


@dataclass
class ColumnSection:
    """A concrete column frame section (square b x b)."""
    name: str = ""
    material: str = "CONC"
    width_m: float = 0.40
    depth_m: float = 0.40

    def to_dict(self):
        return {"name": self.name, "material": self.material,
                "width_m": self.width_m, "depth_m": self.depth_m}


# ======================================================================
# ETABS Exporter
# ======================================================================

class ETABSExporter:
    """
    Converts Stage 4 enriched output to a 3D structural model and
    optionally pushes it to ETABS via COM.

    Parameters
    ----------
    enriched_json : dict
        Stage 4 enriched floor JSON (with edge_predictions and rene_features).
    n_stories : int
        Number of stories to extrude.
    floor_height_m : float
        Floor-to-floor height (overrides JSON value if set).
    base_z : float
        Z coordinate of the ground floor base.
    concrete_fc_mpa : float
        Concrete compressive strength for material definition.
    sw_thickness_default : float
        Default shear wall thickness if not predicted.
    sw_max_thickness_m : float or None
        Upper limit of the structural thickness of a shear-wall panel (default 0.25 m). The drawn thickness of an
        external wall includes insulation and finishes; it is kept for selection, pier/column geometry and the
        weight of non-structural walls, but the shear-wall section is at most this thickness. None or 0: the drawn
        thickness (the submitted models).
    min_sw_ratio : float
        Minimum sw_ratio to create a shear wall panel.
    merge_overlapping_walls : bool
        Merge shear-wall piers that lie on (almost) one line and overlap into one pier (default). The layouts
        can carry the same wall twice, a few millimetres to centimetres apart; the overlap was then modelled
        with two panels (double concrete and stiffness) whose meshes cross without shared joints. False
        reproduces the submitted models.
    """

    def __init__(
        self,
        enriched_json: dict,
        *,
        n_stories: int = 1,
        floor_height_m: Optional[float] = None,
        base_z: float = 0.0,
        concrete_fc_mpa: float = 30.0,
        concrete_model: str = "ec2",
        sw_thickness_default: float = 0.20,
        sw_max_thickness_m: Optional[float] = 0.25,
        min_sw_ratio: float = 0.05,
        split_sw_by_ratio: bool = False,
        add_beams: bool = True,
        add_slabs: bool = True,
        add_diaphragm: bool = True,
        beam_mode: str = "perimeter_sw",
        beam_width_m: float = 0.30,
        beam_depth_m: float = 0.50,
        slab_thickness_m: float = 0.20,
        sdl_kpa: float = 3.0,
        live_kpa: float = 2.0,
        wall_mode: str = "structural",
        add_columns: bool = True,
        max_pier_len_m: float = 3.0,
        col_max_len_m: float = 1.2,
        col_size_m: float = 0.40,
        boundary_columns: bool = True,
        column_mode: str = "grid",
        max_span_m: float = 6.0,
        connect_joints: bool = True,
        merge_overlapping_beams: bool = True,
        merge_overlapping_walls: bool = True,
        max_beam_run_m: Optional[float] = None,
        principal_frame: bool = True,
        axis_tol_deg: float = 5.0,
        snap_tol_m: float = 0.30,
        column_grid: str = "coarse",
        column_source: str = "hybrid",
        pier_columns: str = "ec8",
        column_sizing: str = "tributary",
        column_load_kpa: float = 16.0,
        gnn_snap_m: float = 1.0,
        slab_cover_m: float = 4.5,
        slab_outline: str = "footprint",
        footprint_close_m: float = 3.0,
        facade_walls: str = "infill",
        facade_tol_m: float = 0.40,
        facade_min_len_m: float = 1.0,
        gravity_wall_min_t_m: float = 0.15,
        facade_material: str = "masonry",
        masonry_e_mpa: float = 3000.0,
        masonry_unit_weight_kn_m3: float = 12.0,
    ):
        self.data = enriched_json
        # Facade walls (revision 2026-11, R1 M9b/d).  In wall_mode="structural" the walls not selected as
        # shear walls are dropped, including the facade, so the ring beam needs a post every max_span.
        #   "gravity" : non-shear walls that lie on the slab outline (within facade_tol_m, parallel to it,
        #               >= facade_min_len_m after removing shear-wall stretches) are kept as gravity-only
        #               wall panels (role "gravity", section GW<t>, ETABS modifiers GRAVITY_WALL_MODIFIERS),
        #               placed exactly under the ring beam.  They support the ring beam, the slab and the
        #               grid (no grid or span column on them) but are excluded from the lateral checks.
        #               Thickness: the measured wall thickness, at least gravity_wall_min_t_m.
        #   "infill"  : (default; authors' decision 2026-11-29) the same facade walls are non-structural masonry
        #               infill, as in conventional RC-frame practice.  They are not model elements and do
        #               not support anything; each storey's facade weight is a line load (pattern FACADE)
        #               on the ring beam of the floor it stands on, w = masonry_unit_weight x t x
        #               (storey height - beam depth), only where wall exists (openings carry no load).
        #               The ground-storey facade stands on the foundation.  The column layout is the same
        #               as with "drop"; tributary column sizing includes the facade load.
        #   "drop"    : WS-B behaviour, no facade walls and no facade load.
        self.facade_walls = facade_walls
        self.facade_tol = facade_tol_m
        self.facade_min_len = facade_min_len_m
        self.gravity_wall_min_t = gravity_wall_min_t_m
        # Facade material (authors' decision 2026-11-28: masonry infill).  "masonry": the gravity panels use
        # material MASONRY (E = masonry_e_mpa, unit weight masonry_unit_weight_kn_m3; EN 1996-1-1 3.7.2
        # E = 1000 fk with fk about 3 MPa for clay-block infill) and are not counted as RC concrete.
        # "rc": concrete gravity walls (material CONC).
        self.facade_material = facade_material
        self.masonry_e = masonry_e_mpa
        self.masonry_gamma = masonry_unit_weight_kn_m3
        self._facade_runs = []
        # Slab outline (revision 2026-11, R1 M9a).
        #   "footprint" : the building outline traced from all walls (see _footprint_polygons): gaps
        #                 narrower than 2 x footprint_close_m (= the 6 m maximum slab span) are bridged;
        #                 wider re-entrant corners, notches and gaps between blocks are not slab.  The ring
        #                 beam follows the outline, and no grid column, span point or interior beam is placed
        #                 outside it.  Courtyards enclosed on all sides remain slab.
        #   "hull"      : convex hull of all wall end points (published).
        self.slab_outline = slab_outline
        self.footprint_close_m = footprint_close_m
        self._slab_polys = []
        # Column system (revision 2026-11).  The published configuration is
        #   column_grid="dense", pier_columns="legacy", column_sizing="legacy"   (--published-columns)
        # column_grid   : "coarse" | "dense"   axis preset of structural_grid.GRID_PRESETS
        # column_source : "hybrid" -> GNN predictions choose among the unsupported grid intersections and the
        #                             span rule fills gaps > max_span (coarse); GNN points replace the grid
        #                             points (dense, as published)
        #                 "rules"  -> rule engine only; GNN column predictions are ignored
        # pier_columns  : "ec8"    -> a pier with l_w / b_w <= 4 is a column (EN 1998-1 5.1.2 defines a wall
        #                             as l_w / b_w > 4); every longer pier stays a wall panel; no extra
        #                             columns at pier ends or at the joints of split piers
        #                 "legacy" -> piers shorter than col_max_len become columns and boundary columns are
        #                             placed at pier ends and split joints
        # column_sizing : "tributary" -> after the connectivity step every column, posts included, is sized
        #                                from the floor area it carries (nearest-support partition of each
        #                                storey slab, walls sampled as supports) summed over the storeys
        #                                above; one section per column line
        #                 "legacy"    -> grid/GNN columns sized from local axis spacing, all others col_size_m
        self.column_grid = column_grid
        self.column_source = column_source
        self.pier_columns = pier_columns
        self.column_sizing = column_sizing
        self.column_load_kpa = column_load_kpa
        self.gnn_snap_m = gnn_snap_m
        # slab_cover_m > 0 (default 4.5 m, the slab_span warning level): coarse grid only; after the grid, GNN and
        # span rules, columns are added until no slab
        # point is farther than slab_cover_m from a column or shear wall (structural_grid.cover_slab)
        self.slab_cover_m = slab_cover_m
        # Orientation: the pier, grid, beam and column rules work along two orthogonal plan axes.  With
        # principal_frame the plan is rotated into its dominant wall direction before the model is built
        # and the nodes are rotated back afterwards, so a rotated building is treated like an
        # axis-aligned one.  Piers that still deviate from the frame axes by more than axis_tol_deg keep
        # their own direction instead of being projected onto an axis.
        self.principal_frame = principal_frame
        self.axis_tol_deg = axis_tol_deg
        self.snap_tol_m = snap_tol_m       # largest end-point move allowed when a pier is snapped to an axis
        self.frame_angle_deg = 0.0
        self._frame = None
        self.n_stories = n_stories
        self.floor_h = floor_height_m or enriched_json.get("floor_height_m", 2.8)
        self.base_z = base_z
        self.fc = concrete_fc_mpa
        # concrete_model: "ec2" -> EN 1992-1-1 Table 3.1 (Ecm = 22 ((fck + 8) / 10)^0.3 GPa, rounded to whole GPa as
        # in the table: 33 GPa for C30/37; alpha = 1.0e-5 / K; 25 kN/m3). "aci" -> the submitted models
        # (E = 4700 sqrt(fc) = 25,743 MPa for 30 MPa, alpha = 5.5e-6 = the ETABS per-degF default).
        if concrete_model not in ("ec2", "aci"):
            raise ValueError(f"concrete_model must be 'ec2' or 'aci', not {concrete_model!r}")
        self.concrete_model = concrete_model
        if concrete_model == "ec2":
            self.conc_E = 1000.0 * round(22.0 * ((self.fc + 8.0) / 10.0) ** 0.3)
            self.conc_alpha = 1.0e-5
        else:
            self.conc_E = round(4700 * math.sqrt(self.fc), 1)
            self.conc_alpha = 0.0000055
        self.conc_gamma = 25.0
        self.sw_t_default = sw_thickness_default
        self.sw_max_t = sw_max_thickness_m if sw_max_thickness_m and sw_max_thickness_m > 0 else None
        self.n_sw_capped = 0
        self.min_sw = min_sw_ratio
        # Rules-mode (default): a selected shear wall is modelled as ONE
        # continuous pier.  The old behaviour split each wall by the GNN
        # left/right ratios, shattering walls into ~0.2 m stubs.
        self.split_sw_by_ratio = split_sw_by_ratio

        # Gravity / floor system options.
        #   wall_mode: which walls are extruded as concrete shell panels --
        #     "structural" : only the predicted shear-wall piers (default).
        #                    Non-structural partitions are dropped so they
        #                    don't over-stiffen the model or steal lateral
        #                    load from the real shear walls.
        #     "all"        : every architectural wall (legacy behaviour).
        #   beam_mode: which wall tops receive a tie/spandrel beam --
        #     "perimeter"    : slab boundary ring only
        #     "perimeter_sw" : ring + a beam over every shear-wall pier (default)
        #     "all_walls"    : ring + a beam over every wall top
        self.wall_mode = wall_mode
        self.add_beams = add_beams
        self.add_slabs = add_slabs
        self.add_diaphragm = add_diaphragm
        self.beam_mode = beam_mode
        self.beam_width_m = beam_width_m
        self.beam_depth_m = beam_depth_m
        self.slab_thickness_m = slab_thickness_m
        # Floor loads (revision 2026-12): written to model_fem.json metadata and read by tools/opensees_check.py.
        # Defaults follow Greek residential practice (0.20 m slab, g_k 3.0 kPa incl.
        # partitions, q_k 2.0 kPa); the submitted models used 0.15 m, 1.5 kPa, 2.0 kPa.
        self.sdl_kpa = sdl_kpa
        self.live_kpa = live_kpa
        # Columns: short shear-wall piers (< col_max_len_m) are modelled as
        # columns rather than stubby walls; long piers get boundary columns at
        # their ends; the building perimeter gets corner columns.  This gives a
        # real gravity/lateral frame instead of a wall-only model.
        self.add_columns = add_columns
        self.max_pier_len = max_pier_len_m
        self.col_max_len = col_max_len_m
        self.col_size = col_size_m
        self.boundary_columns = boundary_columns
        # column_mode:
        #   "grid"   : structural-grid placement (axes from wall centerlines,
        #              columns at unsupported grid points, span enforcement,
        #              tributary-area sizing).  If the enriched JSON already
        #              carries a "columns" list (GNN-predicted), those points
        #              are used instead of the rules.
        #   "corner" : legacy behaviour (column at every footprint corner).
        self.column_mode = column_mode
        self.max_span = max_span_m
        # Joint connectivity (etabs/connect.py): snap beam ends onto supports, merge near-support joints,
        # posts under unsupported corner joints and on unsupported beam runs longer than max_beam_run.
        self.connect_joints = connect_joints
        # Collinear beams on one storey that overlap (a slab-outline ring edge, a wall-top tie beam and a grid
        # beam on the same line with different end joints) are rebuilt as one chain of non-overlapping beams.
        # False reproduces the submitted models, which carried such duplicates.
        self.merge_overlapping_beams = merge_overlapping_beams
        self.merge_overlapping_walls = merge_overlapping_walls
        self.wall_merge_stats = dict(groups=0, piers_before=0, piers_after=0, overlap_m=0.0)
        self.max_beam_run = max_span_m if max_beam_run_m is None else max_beam_run_m
        self.connect_stats = {}
        self.merge_stats = {}
        self._in_repair = False
        self._grid = None            # GridResult from structural_grid
        self._grid_beam_lines = []   # interior beam spans [((x1,y1),(x2,y2))]

        # Built model
        self.nodes: dict[str, Node3D] = {}
        self.wall_panels: list[WallPanel] = []
        self.frame_members: list[FrameMember] = []
        self.slabs: list[Slab] = []
        self.wall_sections: dict[str, WallSection] = {}
        self.beam_sections: dict[str, BeamSection] = {}
        self.slab_sections: dict[str, SlabSection] = {}
        self.column_sections: dict[str, ColumnSection] = {}
        self._col_keys: set = set()
        self.diaphragms: list[str] = []
        self.stories: list[dict] = []

    # ------------------------------------------------------------------
    # Build the 3D model
    # ------------------------------------------------------------------

    def build_model(self):
        """Convert 2D enriched floor plan to 3D structural model."""
        logger.info("Building 3D model: %d stories x %.1fm",
                    self.n_stories, self.floor_h)
        if self.principal_frame:
            self._enter_principal_frame()

        edge_preds = self.data.get("edge_predictions", {})

        # Collect all 2D wall rects with their properties
        rects_2d = []
        for w in self.data.get("walls", []):
            if w.get("rejected"):
                continue
            pts = {p["id"]: (p["x"], p["y"]) for p in w.get("points", [])}
            for r in w.get("rects", []):
                p1 = pts.get(r["p1_id"])
                p2 = pts.get(r["p2_id"])
                if p1 is None or p2 is None:
                    continue

                # Determine if this rect is a shear wall
                is_sw = r.get("is_shear_wall", False)
                sw_ratio_l = 0.0
                sw_ratio_r = 0.0

                # Check edge predictions (from GNN-EP)
                ep = edge_preds.get(r["id"])
                if ep:
                    sw_ratio_l = ep.get("sw_ratio_left", 0.0)
                    sw_ratio_r = ep.get("sw_ratio_right", 0.0)
                    is_sw = ep.get("is_shear_wall", is_sw)

                # Use engineering thickness if available, else architectural
                thickness = r.get("eng_thickness_m", 0.0)
                if thickness < 0.05:
                    thickness = r.get("thickness_m", self.sw_t_default)

                entry = {
                    "rect_id": r["id"],
                    "wall_id": w["wall_id"],
                    "p1": p1, "p2": p2,
                    "thickness": thickness,
                    "length": r.get("length_m", 0),
                    "is_sw": is_sw,
                    "sw_ratio_l": sw_ratio_l,
                    "sw_ratio_r": sw_ratio_r,
                    "pier_id": r.get("pier_id"),
                    "pier_len": r.get("pier_len_m"),
                }
                ext = r.get("sw_extent")
                if is_sw and ext and (ext[0] > 1e-6 or ext[1] < 1 - 1e-6):
                    # Stage 4 capped this anchor wall: only the stretch ext = (f0, f1) of p1 -> p2 is a shear wall,
                    # the rest is an ordinary wall (facade infill on the outline, otherwise not modelled)
                    at = lambda f: (p1[0] + f * (p2[0] - p1[0]), p1[1] + f * (p2[1] - p1[1]))  # noqa: E731
                    L0 = entry["length"] or math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    for k, (f0, f1, sw) in enumerate(((0.0, ext[0], False), (ext[0], ext[1], True),
                                                      (ext[1], 1.0, False))):
                        if (f1 - f0) * L0 < 0.01:
                            continue
                        piece = dict(entry, p1=at(f0), p2=at(f1), length=(f1 - f0) * L0, is_sw=sw)
                        if not sw:
                            piece.update(rect_id=f"{r['id']}#{k}", pier_id=None, pier_len=None)
                        rects_2d.append(piece)
                    continue
                rects_2d.append(entry)

        logger.info("  %d wall rects to extrude", len(rects_2d))

        # Building footprint outline, computed from ALL wall rects up front so
        # the slab + perimeter beams cover the whole plan even when the
        # non-structural walls are dropped (wall_mode="structural").
        footprint_xy = []
        for rect in rects_2d:
            footprint_xy.append(rect["p1"])
            footprint_xy.append(rect["p2"])
        self._footprint_corners = self._hull_xy(footprint_xy)
        self._slab_polys = [list(self._footprint_corners)]
        self._footprint_ok = False
        if self.slab_outline == "footprint" and rects_2d:
            # Every shear wall must sit under a slab (it is part of the lateral system and carries floor load),
            # so >= 95% of the selected shear-wall length must lie inside the outline or within 1 m of it
            # (a wall end projecting less than that is still tied in).  If the vectorized facade has
            # a gap wider than one slab span, the exterior reaches into the plan and walls fall outside; the
            # gap bridge is then widened and, failing that, the convex hull is kept.  Partition stubs that
            # poke past the facade are dropped from the structural model and are not required to be covered.
            hull_a = abs(self._poly_area(self._footprint_corners))
            sw_rects = [r for r in rects_2d if r["is_sw"]] or rects_2d
            base = self.footprint_close_m
            for close in (base, 1.5 * base, 2.0 * base):
                self.footprint_close_m = close
                polys = self._footprint_polygons(rects_2d)
                fp_a = sum(abs(self._poly_area(p)) for p in polys)
                # wall ends projecting < 1 m past the outline are tied in through the diaphragm joints
                cover = self._wall_coverage(sw_rects, polys, tol=1.0) if polys else 0.0
                if polys and fp_a >= 0.25 * hull_a and cover >= 0.95:
                    self._slab_polys = polys
                    self._footprint_ok = True
                    logger.info("  slab outline: footprint (bridge %.1f m), %d polygon(s), %.1f m2 "
                                "(convex hull %.1f m2), wall coverage %.2f",
                                2 * close, len(polys), fp_a, hull_a, cover)
                    break
            else:
                logger.warning("  slab outline: footprint does not cover the walls; using the convex hull")
            self.footprint_close_m = base
            self.footprint_info = dict(ok=self._footprint_ok, area_m2=round(fp_a, 2), hull_area_m2=round(hull_a, 2),
                                       sw_coverage=round(cover, 3),
                                       wall_coverage=round(self._wall_coverage(rects_2d, polys), 3) if polys else 0.0,
                                       bridge_m=2 * close if self._footprint_ok else None)

        if self.wall_mode == "structural":
            n_struct = sum(1 for r in rects_2d if r["is_sw"])
            logger.info("  wall_mode=structural: keeping %d shear-wall rects, "
                        "dropping %d non-structural",
                        n_struct, len(rects_2d) - n_struct)

        # In structural mode, consolidate the selected shear-wall rects into
        # continuous piers so each pier is ONE clean panel (not a string of
        # short stubs), and so short piers can be demoted to columns.
        piers = None
        if self.wall_mode == "structural" and self.add_columns:
            piers = self._build_piers(rects_2d)
            if self.merge_overlapping_walls:
                piers = self._merge_overlapping_piers(piers)
            n_col_piers = sum(1 for pr in piers if pr["length"] < self.col_max_len)
            logger.info("  piers: %d total, %d wall piers, %d short->columns",
                        len(piers), len(piers) - n_col_piers, n_col_piers)

        # Facade walls kept as gravity-only panels under the ring beam; their ends become ring vertices
        # so the ring beam and the panel share joints.
        if self.facade_walls in ("gravity", "infill") and self.wall_mode == "structural" and rects_2d:
            self._facade_runs = self._find_facade_runs(rects_2d, piers or [])
            if self.facade_walls == "gravity":
                self._insert_ring_points([(r["p1"], r["p2"]) for r in self._facade_runs])
            outline = sum(self._ring_length(p) for p in self._slab_polys)
            fl = sum(r["length"] for r in self._facade_runs)
            self.facade_info = dict(n_runs=len(self._facade_runs), length_m=round(fl, 2),
                                    outline_m=round(outline, 2), share=round(fl / outline, 3) if outline else 0.0)
            logger.info("  facade: %d %s wall run(s), %.1f m of %.1f m outline",
                        len(self._facade_runs), self.facade_walls, fl, outline)

        # Structural grid: axes, column points (rule- or GNN-provided) and
        # interior beam spans.  Computed once in plan, reused per story.
        if self.add_columns and self.column_mode == "grid":
            self._compute_grid(rects_2d)

        # Extrude for each story
        for story in range(self.n_stories):
            z_bot = self.base_z + story * self.floor_h
            z_top = z_bot + self.floor_h
            story_label = f"Story{story + 1}"

            self.stories.append({
                "label": story_label,
                "z_bottom": z_bot,
                "z_top": z_top,
                "height": self.floor_h,
            })

            if piers is not None:
                self._build_story_piers(story, z_bot, z_top, piers)
            else:
                for rect in rects_2d:
                    if self.wall_mode == "structural" and not rect["is_sw"]:
                        continue
                    self._extrude_rect(rect, story, z_bot, z_top)
            for fr in (self._facade_runs if self.facade_walls == "gravity" else []):
                self._add_wall_panel(fr["p1"][0], fr["p1"][1], fr["p2"][0], fr["p2"][1], z_bot, z_top,
                                     fr["thickness"], False, story, fr["wall_id"], fr["rect_id"], role="gravity")

            # Columns for the lateral/gravity frame.
            if self.add_columns:
                if self._grid is not None:
                    self._build_grid_columns(story, z_bot, z_top)
                else:
                    self._build_corner_columns(story, z_bot, z_top)

            # Floor system at the top of this story: beams, slab, diaphragm.
            # Boundary nodes come from the precomputed footprint outline (not
            # from generated panels), so the slab covers the whole plan and the
            # perimeter beam spans between piers even in structural mode.
            if self.add_beams or self.add_slabs:
                rings = [[self._get_or_create_node(x, y, z_top).id for (x, y) in poly]
                         for poly in self._slab_polys]
                if self.add_beams:
                    self._build_story_beams(story, rings)
                if self.add_slabs:
                    for ring in rings:
                        self._build_story_slab(story, ring)

        # Generate wall sections
        self._build_sections()

        # Guaranteed load path: any beam end not landing on a column, a
        # wall panel edge, or another beam gets a gravity post underneath
        # (mirrors the step-5 sanity check exactly, so it cannot miss).
        if self.add_columns:
            if self.connect_joints:
                self._connect_joints()
            else:
                self._ensure_beam_supports()
        if self.add_beams and self.merge_overlapping_beams:
            # repeat: a merged chain can overlap beams of a neighbouring group that the first pass did not link
            tot = dict(lines=0, beams_before=0, beams_after=0, overlap_m=0.0, passes=0)
            for _ in range(4):
                self._merge_overlapping_beams()
                st = self.merge_stats
                if not st.get("lines"):
                    break
                tot["passes"] += 1
                for k in ("lines", "beams_before", "beams_after", "overlap_m"):
                    tot[k] += st[k]
            tot["overlap_m"] = round(tot["overlap_m"], 3)
            self.merge_stats = tot
            if isinstance(self.connect_stats, dict):
                self.connect_stats["overlapping_beams"] = tot
            if tot["lines"] and self.add_columns and self.connect_joints:
                # the rebuilt chains can leave a beam end off the joint it was snapped to (a slightly tilted
                # beam in the group): snap dangling ends again and drop the joints the merge left unused
                try:
                    from . import connect as _cn
                except ImportError:
                    import connect as _cn
                s6 = _cn.connect_model(self)
                n6 = _cn.drop_orphan_nodes(self)
                if isinstance(self.connect_stats, dict):
                    self.connect_stats["after_merge"] = dict(s6, orphan_nodes_removed=n6)
        if self.facade_walls == "infill" and self._facade_runs:
            self._assign_facade_loads()
        if self.add_columns:
            if self.column_sizing == "tributary":
                self._size_columns_by_tributary()

        if self._frame is not None:
            self._leave_principal_frame()

        n_sw = sum(1 for wp in self.wall_panels if wp.is_shear_wall)
        n_nw = len(self.wall_panels) - n_sw
        logger.info("  3D model: %d nodes, %d wall panels (%d SW, %d non-SW), "
                    "%d beams, %d slabs",
                    len(self.nodes), len(self.wall_panels), n_sw, n_nw,
                    len(self.frame_members), len(self.slabs))

    def _connect_joints(self, tol: float = 0.20):
        """Make the exported topology connected through shared joints (see etabs/connect.py).

        An FE package joins elements only where they share a node.  Beam ends that merely lie within `tol`
        of a support, slab-outline corners a few millimetres off a wall corner, and long beam-on-beam runs
        otherwise leave sub-assemblies without a load path to the base.  Order: snap dangling beam ends ->
        post under any end with nothing within tol -> snap again -> merge near-support joints and post
        unsupported corner joints -> limit unsupported beam runs to max_beam_run -> snap again -> drop
        orphan joints.  Counts are kept in self.connect_stats and written next to the JSON export.
        """
        try:
            from . import connect as _cn
        except ImportError:
            import sys as _sys
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in _sys.path:
                _sys.path.insert(0, _here)
            import connect as _cn
        s1 = _cn.connect_model(self, tol=tol)
        self._ensure_beam_supports(tol=tol)
        s2 = _cn.connect_model(self, tol=tol)
        s3 = _cn.support_joints(self, tol=tol)
        s5 = _cn.limit_spans(self, max_span=self.max_beam_run) if self.max_beam_run and self.max_beam_run > 0 else {}
        s4 = _cn.connect_model(self, tol=tol)
        n_orph = _cn.drop_orphan_nodes(self)
        self.connect_stats = {"pass1": s1, "pass2": s2, "joints": s3, "spans": s5, "pass3": s4,
                              "orphan_nodes_removed": n_orph}

    def _merge_overlapping_beams(self, tol: float = 1e-3):
        """Rebuild overlapping collinear beams as one chain of non-overlapping beams.

        `_build_story_beams` de-duplicates beams only by their end-joint pair, so a ring-beam edge, a wall-top tie
        beam and a grid beam that lie on the same line but end at different joints were all exported: the overlap
        carried two or three beams (double stiffness and self-weight), and the joints of one beam lay inside the
        other without being connected to it. On every line where beams overlap, the beams are replaced by one beam
        per interval between consecutive end joints that some original beam covers; every joint is kept and
        shared. Beams on lines without overlap are left untouched. Counts go to self.merge_stats.
        """
        nd = {n.id: np.array([n.x, n.y, n.z]) for n in self.nodes.values()}
        beams = [fm for fm in self.frame_members if fm.member_type == "beam"
                 and fm.start_node in nd and fm.end_node in nd]
        # group beams that overlap on a common line: both ends of one within `line_tol` of the other's line, at
        # most 5 degrees apart, same level, overlap > 1 cm (pairwise test, so slightly tilted beams are still
        # matched). 3 cm, well inside a beam width: the layouts can carry one beam line twice, 1-2 cm apart (e.g.
        # a ring edge and a wall-top beam on two copies of one wall), which a 2 mm tolerance missed
        line_tol = 0.03
        cos_max = math.cos(math.radians(5.0))
        seg = []
        for fm in beams:
            a, b = nd[fm.start_node], nd[fm.end_node]
            L = float(np.linalg.norm(b[:2] - a[:2]))
            if L >= tol and abs(a[2] - b[2]) <= tol:
                seg.append((fm, a, b, (b[:2] - a[:2]) / L, L))
        par = list(range(len(seg)))

        def _f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i

        by_z = {}
        for i, sg_ in enumerate(seg):
            by_z.setdefault(round(float(sg_[1][2]) / 0.01), []).append(i)
        for idx in by_z.values():
            for x, i in enumerate(idx):
                for j in idx[x + 1:]:
                    # measured on the longer beam's line (a short, slightly tilted beam's line drifts away from a
                    # long beam's far end)
                    k1, k2 = (i, j) if seg[i][4] >= seg[j][4] else (j, i)
                    _, a1, _, u1, L1 = seg[k1]
                    _, a2, b2, u2, _ = seg[k2]
                    if abs(float(u1 @ u2)) < cos_max:
                        continue
                    r1, r2 = a2[:2] - a1[:2], b2[:2] - a1[:2]
                    if max(abs(r1[0] * u1[1] - r1[1] * u1[0]), abs(r2[0] * u1[1] - r2[1] * u1[0])) > line_tol:
                        continue
                    t1, t2 = sorted((float(r1 @ u1), float(r2 @ u1)))
                    if min(L1, t2) - max(0.0, t1) > 0.01:
                        par[_f(i)] = _f(j)
        lines = {}
        for i, sg_ in enumerate(seg):
            lines.setdefault(_f(i), []).append((sg_[0], sg_[3]))
        st = dict(lines=0, beams_before=0, beams_after=0, overlap_m=0.0)
        remove, add = set(), []
        for key, grp in lines.items():
            if len(grp) < 2:
                continue
            ref_fm, u = max(grp, key=lambda g: float(np.linalg.norm(nd[g[0].end_node][:2] - nd[g[0].start_node][:2])))
            o = nd[ref_fm.start_node][:2]
            spans = []
            for fm, _ in grp:
                s1 = float((nd[fm.start_node][:2] - o) @ u); s2 = float((nd[fm.end_node][:2] - o) @ u)
                spans.append((min(s1, s2), max(s1, s2), fm))
            tot = sum(b - a for a, b, _ in spans)
            # union length of the intervals
            iv = sorted((a, b) for a, b, _ in spans)
            union, cur = 0.0, list(iv[0])
            for a, b in iv[1:]:
                if a <= cur[1] + tol:
                    cur[1] = max(cur[1], b)
                else:
                    union += cur[1] - cur[0]; cur = [a, b]
            union += cur[1] - cur[0]
            if tot - union <= 0.01:
                continue                                          # no overlap on this line
            # breakpoints: every end joint on the line (joints within tol merged)
            pts = sorted({(round(float((nd[n][:2] - o) @ u), 6), n) for _, _, fm in spans
                          for n in (fm.start_node, fm.end_node)})
            bps = []
            for sv, n in pts:
                if not bps or sv - bps[-1][0] > tol:
                    bps.append((sv, n))
            new = []
            for (s1, n1), (s2, n2) in zip(bps[:-1], bps[1:]):
                mid = 0.5 * (s1 + s2)
                cover = [fm for a, b, fm in spans if a - tol <= mid <= b + tol]
                if not cover or n1 == n2:
                    continue
                ref = max(cover, key=lambda f: (self.beam_sections[f.section].depth_m
                                                if f.section in self.beam_sections else 0.0))
                new.append(FrameMember(id=f"B_{uuid.uuid4().hex[:6]}", start_node=n1, end_node=n2,
                                       section=ref.section, member_type="beam", story=ref.story,
                                       loads=list(ref.loads)))
            remove.update(id(fm) for _, _, fm in spans)
            add.extend(new)
            st["lines"] += 1; st["beams_before"] += len(spans); st["beams_after"] += len(new)
            st["overlap_m"] += tot - union
        if remove:
            self.frame_members = [fm for fm in self.frame_members if id(fm) not in remove] + add
        st["overlap_m"] = round(st["overlap_m"], 3)
        self.merge_stats = st
        if isinstance(self.connect_stats, dict):
            self.connect_stats["overlapping_beams"] = st
        if st["lines"]:
            logger.info("  overlapping beams: %d lines, %d beams -> %d (%.1f m of overlap removed)",
                        st["lines"], st["beams_before"], st["beams_after"], st["overlap_m"])

    def _ensure_beam_supports(self, tol: float = 0.20):
        """Add a post under every otherwise-unsupported beam end.

        The tolerance must match check_beam_support in etabs/sanity.py, which
        audits this repair. It previously stood at 0.25 m against the audit's
        0.20 m, so every end falling in that 5 cm band was left unrepaired and
        then reported as unsupported: over the 4,572-plan MSD corpus all 2,944
        reported-unsupported ends lay in it, none beyond, the largest at exactly
        0.250 m. Keep the two values equal.
        """
        nd = {n.id: np.array([n.x, n.y, n.z]) for n in self.nodes.values()}
        n_posts = 0
        for story in range(self.n_stories):
            z_bot = self.base_z + story * self.floor_h
            z_top = z_bot + self.floor_h

            cols_xy = [nd[fm.start_node][:2]
                       for fm in self.frame_members
                       if fm.member_type == "column" and fm.story == story
                       and fm.start_node in nd]
            wall_edges = []
            for wp in self.wall_panels:
                if wp.story != story or len(wp.nodes) < 2:
                    continue
                a, b = nd.get(wp.nodes[0]), nd.get(wp.nodes[1])
                if a is not None and b is not None:
                    wall_edges.append((a[:2], b[:2]))
            beams = [fm for fm in self.frame_members
                     if fm.member_type == "beam" and fm.story == story]
            beam_segs = []
            for bm in beams:
                a, b = nd.get(bm.start_node), nd.get(bm.end_node)
                if a is not None and b is not None:
                    beam_segs.append((a[:2], b[:2]))

            def _seg_d(pt, a, b):
                ab = b - a
                dn = float(np.dot(ab, ab))
                if dn < 1e-12:
                    return float(np.linalg.norm(pt - a))
                t = np.clip(np.dot(pt - a, ab) / dn, 0.0, 1.0)
                return float(np.linalg.norm(pt - (a + t * ab)))

            for bi, (a, b) in enumerate(beam_segs):
                for pt in (a, b):
                    if cols_xy and min(np.linalg.norm(pt - c)
                                       for c in cols_xy) <= tol:
                        continue
                    if wall_edges and min(_seg_d(pt, w1, w2)
                                          for w1, w2 in wall_edges) <= tol:
                        continue
                    if any(_seg_d(pt, u, v) <= tol
                           for bj, (u, v) in enumerate(beam_segs)
                           if bj != bi):
                        continue
                    self._add_column(float(pt[0]), float(pt[1]),
                                     z_bot, z_top, story, source="post_beam_end")
                    cols_xy.append(np.array(pt))
                    n_posts += 1
        if n_posts:
            logger.info("  added %d gravity post(s) under unsupported "
                        "beam ends", n_posts)

    def _assign_facade_loads(self, tol: float = 0.05):
        """Facade infill as line loads on the ring beams (facade_walls="infill").

        A beam carries a facade run where the two are collinear (within `tol`) and overlap. The facade of storey
        k + 1 stands on the beams at the top of storey k (k = 0 .. n_stories - 2); the ground storey stands on the
        foundation. w = masonry unit weight x run thickness x (floor height - beam depth), on the overlap only.
        """
        nd = {k: np.array([n.x, n.y], float) for k, n in self.nodes.items()}
        gamma = self.masonry_gamma
        total, n_beams = 0.0, 0
        for fm in self.frame_members:
            if fm.member_type != "beam" or fm.story > self.n_stories - 2:
                continue
            p, q = nd.get(fm.start_node), nd.get(fm.end_node)
            if p is None or q is None:
                continue
            Lb = float(np.linalg.norm(q - p))
            if Lb < 1e-3:
                continue
            depth = self.beam_sections[fm.section].depth_m if fm.section in self.beam_sections else 0.5
            for r in self._facade_runs:
                a, b = np.asarray(r["p1"], float), np.asarray(r["p2"], float)
                u = b - a
                Lr = float(np.linalg.norm(u))
                if Lr < 1e-6:
                    continue
                u = u / Lr
                nrm = np.array([-u[1], u[0]])
                if abs(float(np.dot(p - a, nrm))) > tol or abs(float(np.dot(q - a, nrm))) > tol:
                    continue
                tp, tq = float(np.dot(p - a, u)), float(np.dot(q - a, u))
                lo, hi = max(min(tp, tq), 0.0), min(max(tp, tq), Lr)
                if hi - lo < tol:
                    continue
                # overlap in the beam's own relative coordinate (0 at start_node)
                d1, d2 = sorted(((lo - tp) / (tq - tp), (hi - tp) / (tq - tp)))
                w = gamma * r["thickness"] * max(self.floor_h - depth, 0.0)
                fm.loads.append(dict(pattern="FACADE", d1=round(d1, 4), d2=round(d2, 4), w_kn_m=round(w, 3)))
                total += w * Lb * (d2 - d1)
            n_beams += bool(fm.loads)
        self.facade_info.update(load_kN=round(total, 1), n_loaded_beams=n_beams)
        logger.info("  facade infill: %.0f kN on %d beam(s)", total, n_beams)

    def _facade_end_forces(self):
        """Facade line loads lumped to beam end joints (kN): {node_id: force}."""
        f = {}
        nd = {k: np.array([n.x, n.y], float) for k, n in self.nodes.items()}
        for fm in self.frame_members:
            if not fm.loads or fm.start_node not in nd or fm.end_node not in nd:
                continue
            Lb = float(np.linalg.norm(nd[fm.end_node] - nd[fm.start_node]))
            for l in fm.loads:
                F = l["w_kn_m"] * Lb * (l["d2"] - l["d1"])
                dc = 0.5 * (l["d1"] + l["d2"])
                f[fm.start_node] = f.get(fm.start_node, 0.0) + F * (1 - dc)
                f[fm.end_node] = f.get(fm.end_node, 0.0) + F * dc
        return f

    def _size_columns_by_tributary(self, cell: float = 0.25):
        """Size every column from the floor area it actually carries in the exported model.

        On each storey the slab polygon is sampled on a `cell` grid and every sample is assigned to its
        nearest vertical support: a column, or a point on the bottom edge of a wall panel of that storey
        (walls sampled every `cell`).  A column's tributary area on that storey is the area of its samples.
        The axial demand of a column line is N = w * (sum of its tributary areas over the storeys it
        spans), w = column_load_kpa; the square section follows b = sqrt(N / (0.35 fc)), at least 0.25 m,
        rounded up to 50 mm, and is used for the whole line.  Posts added by the connectivity step are
        sized the same way as grid and GNN columns, so no column keeps a default section.
        """
        from matplotlib.path import Path
        from scipy.spatial import cKDTree
        nd = {k: np.array([n.x, n.y, n.z], float) for k, n in self.nodes.items()}
        cols = [fm for fm in self.frame_members if fm.member_type == "column"]
        if not cols:
            return
        carried = {}
        for story in range(self.n_stories):
            # every slab of the storey (a footprint may consist of several blocks)
            polys = [np.array([nd[n][:2] for n in s.nodes if n in nd]) for s in self.slabs
                     if s.story == story and len(s.nodes) >= 3]
            sc = [fm for fm in cols if fm.story == story and fm.start_node in nd]
            if not polys or not sc:
                continue
            Gs = []
            for poly in polys:
                lo, hi = poly.min(axis=0), poly.max(axis=0)
                gx = np.arange(lo[0] + cell / 2, hi[0], cell)
                gy = np.arange(lo[1] + cell / 2, hi[1], cell)
                if len(gx) and len(gy):
                    G = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
                    Gs.append(G[Path(poly).contains_points(G)])
            G = np.vstack(Gs) if Gs else np.zeros((0, 2))
            if not len(G):
                continue
            sup = [nd[fm.start_node][:2] for fm in sc]
            for wp in self.wall_panels:
                if wp.story != story or len(wp.nodes) < 2 or wp.nodes[0] not in nd or wp.nodes[1] not in nd:
                    continue
                a, b = nd[wp.nodes[0]][:2], nd[wp.nodes[1]][:2]
                k = max(2, int(math.ceil(float(np.linalg.norm(b - a)) / cell)) + 1)
                sup.extend(a + t * (b - a) for t in np.linspace(0.0, 1.0, k))
            _, idx = cKDTree(np.asarray(sup)).query(G)
            counts = np.bincount(idx, minlength=len(sup))[:len(sc)]
            for fm, c in zip(sc, counts):
                fm.trib_area_m2 = float(c) * cell * cell
                carried[id(fm)] = fm.trib_area_m2
        lines = {}
        for fm in cols:
            p = nd.get(fm.start_node)
            if p is not None:
                lines.setdefault((round(p[0], 3), round(p[1], 3)), []).append(fm)
        # facade infill reaching a column top through the ring beam (beam-end share; walls take their own)
        fac = self._facade_end_forces() if self.facade_walls == "infill" else {}
        for fms in lines.values():
            n_ed = self.column_load_kpa * 1e3 * sum(carried.get(id(f), 0.0) for f in fms)   # N
            n_ed += 1e3 * sum(fac.get(f.end_node, 0.0) for f in fms)
            b = max(0.25, math.sqrt(n_ed / (0.35 * self.fc * 1e6)))
            b = round(math.ceil(b / 0.05 - 1e-9) * 0.05, 3)
            sec = self._column_section_name(b)
            for f in fms:
                f.section = sec
        used = {f.section for f in cols}
        self.column_sections = {k: v for k, v in self.column_sections.items() if k in used}
        logger.info("  tributary sizing: %d column lines, sections %s", len(lines), sorted(used))

    def _extrude_rect(self, rect, story, z_bot, z_top):
        """
        Extrude one 2D rect into 3D wall panel(s).

        If the rect has partial shear wall coverage (sw_ratio_l, sw_ratio_r),
        it gets split into up to 3 panels:
          - Left SW portion  (if sw_ratio_l > min_sw)
          - Middle non-SW gap
          - Right SW portion (if sw_ratio_r > min_sw)
        """
        x1, y1 = rect["p1"]
        x2, y2 = rect["p2"]
        t = rect["thickness"]
        total_len = rect["length"]

        if total_len < 0.01:
            return

        # Direction vector
        dx = x2 - x1
        dy = y2 - y1
        L = math.hypot(dx, dy)
        if L < 0.01:
            return

        rl = rect["sw_ratio_l"]
        rr = rect["sw_ratio_r"]

        if self.split_sw_by_ratio and rect["is_sw"] and (rl + rr) > self.min_sw:
            # Legacy: split into SW / non-SW portions by GNN ratio.
            segments = self._split_by_ratios(x1, y1, x2, y2, rl, rr)
            for seg_x1, seg_y1, seg_x2, seg_y2, is_sw_seg in segments:
                self._add_wall_panel(
                    seg_x1, seg_y1, seg_x2, seg_y2,
                    z_bot, z_top, t, is_sw_seg, story,
                    rect["wall_id"], rect["rect_id"])
        else:
            # Rules mode: whole rect is one continuous panel (SW or non-SW).
            self._add_wall_panel(
                x1, y1, x2, y2, z_bot, z_top, t,
                rect["is_sw"], story,
                rect["wall_id"], rect["rect_id"])

    def _split_by_ratios(self, x1, y1, x2, y2, rl, rr):
        """
        Split an edge into up to 3 segments based on shear wall ratios.

        Returns list of (x1, y1, x2, y2, is_shear_wall).
        """
        segments = []
        dx, dy = x2 - x1, y2 - y1

        # Clamp ratios
        rl = max(0.0, min(rl, 1.0))
        rr = max(0.0, min(rr, 1.0))
        if rl + rr > 1.0:
            rl = rr = 0.5

        # Left SW portion
        if rl > self.min_sw:
            mx = x1 + dx * rl
            my = y1 + dy * rl
            segments.append((x1, y1, mx, my, True))

        # Middle non-SW gap
        gap_start = rl if rl > self.min_sw else 0.0
        gap_end = 1.0 - rr if rr > self.min_sw else 1.0
        if gap_end - gap_start > self.min_sw:
            gx1 = x1 + dx * gap_start
            gy1 = y1 + dy * gap_start
            gx2 = x1 + dx * gap_end
            gy2 = y1 + dy * gap_end
            segments.append((gx1, gy1, gx2, gy2, False))

        # Right SW portion
        if rr > self.min_sw:
            mx = x2 - dx * rr
            my = y2 - dy * rr
            segments.append((mx, my, x2, y2, True))

        return segments if segments else [(x1, y1, x2, y2, False)]

    def _add_wall_panel(self, x1, y1, x2, y2, z_bot, z_top,
                        thickness, is_sw, story, wall_id, rect_id, role=""):
        """Create a wall panel from 2 bottom points + extrusion height."""
        # Create 4 corner nodes: BL, BR, TR, TL
        n_bl = self._get_or_create_node(x1, y1, z_bot)
        n_br = self._get_or_create_node(x2, y2, z_bot)
        n_tr = self._get_or_create_node(x2, y2, z_top)
        n_tl = self._get_or_create_node(x1, y1, z_top)

        # Structural thickness of a shear wall: at most sw_max_thickness_m (the drawn thickness includes
        # insulation and finishes)
        if is_sw and role != "gravity" and self.sw_max_t and thickness > self.sw_max_t + 1e-9:
            thickness = self.sw_max_t
            self.n_sw_capped += 1
        # Section name based on thickness, snapped to standard 25 mm increments
        # so sections are clean/physical and de-duplicate (e.g. no "SW206").
        t_mm = max(25, int(round(thickness * 1000 / 25.0)) * 25)
        thickness = t_mm / 1000.0
        gravity = role == "gravity"
        sec_name = f"GW{t_mm}" if gravity else f"SW{t_mm}" if is_sw else f"W{t_mm}"

        panel = WallPanel(
            id=f"WP_{uuid.uuid4().hex[:6]}",
            nodes=[n_bl.id, n_br.id, n_tr.id, n_tl.id],
            section=sec_name,
            thickness_m=thickness,
            is_shear_wall=is_sw,
            story=story,
            wall_id=wall_id,
            rect_id=rect_id,
            role=role,
        )
        self.wall_panels.append(panel)

        # Register the section
        if sec_name not in self.wall_sections:
            self.wall_sections[sec_name] = WallSection(
                name=sec_name,
                material="MASONRY" if gravity and self.facade_material == "masonry" else "CONC",
                thickness_m=thickness,
                is_shear_wall=is_sw,
                role=role,
                modifiers=list(GRAVITY_WALL_MODIFIERS) if gravity else None,
            )

    def _get_or_create_node(self, x, y, z, tol=0.005):
        """Find or create a 3D node, merging if within tolerance."""
        for nid, n in self.nodes.items():
            if (abs(n.x - x) < tol and abs(n.y - y) < tol
                    and abs(n.z - z) < tol):
                return n
        k = len(self.nodes) + 1
        while f"N_{k}" in self.nodes:          # unique also after drop_orphan_nodes has removed joints
            k += 1
        nid = f"N_{k}"
        n = Node3D(id=nid, x=round(x, 4), y=round(y, 4), z=round(z, 4))
        self.nodes[nid] = n
        return n

    def _build_sections(self):
        """Ensure we have sections for all referenced thicknesses."""
        # Already built during _add_wall_panel
        pass

    # ------------------------------------------------------------------
    # Floor system: beams, slab, rigid diaphragm
    # ------------------------------------------------------------------

    @staticmethod
    def _hull_xy(pts_xy):
        """
        Andrew's monotone-chain convex hull over (x, y) points.

        Returns the boundary corners in CCW order.  Computed from the full
        footprint cloud and used as the slab outline / perimeter-beam ring.
        It is an outer boundary, so strongly concave (L/U-shaped) plans get an
        over-covering slab -- acceptable for the near-rectangular footprints
        this pipeline targets.
        """
        pts = sorted(set((float(x), float(y)) for x, y in pts_xy))
        if len(pts) < 3:
            return pts

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        # Drop the last point of each chain (it is the first of the other).
        return lower[:-1] + upper[:-1]

    @staticmethod
    def _poly_area(P):
        """Signed shoelace area (positive for CCW)."""
        P = np.asarray(P, float)
        if len(P) < 3:
            return 0.0
        x, y = P[:, 0], P[:, 1]
        return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))

    @staticmethod
    def _wall_coverage(rects_2d, polys, *, tol: float = 0.30, step: float = 0.25) -> float:
        """Share of the total wall length lying inside the outline polygons (or within tol of them)."""
        from matplotlib.path import Path
        paths = [Path(np.asarray(p, float)) for p in polys]
        inside = total = 0.0
        for r in rects_2d:
            a, b = np.asarray(r["p1"], float), np.asarray(r["p2"], float)
            L = float(np.linalg.norm(b - a))
            if L < 1e-6:
                continue
            n = max(2, int(L / step) + 1)
            S = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
            hit = np.zeros(n, bool)
            for pth in paths:
                hit |= pth.contains_points(S, radius=tol) | pth.contains_points(S, radius=-tol)
            inside += L * hit.mean(); total += L
        return inside / total if total else 0.0

    @staticmethod
    def _snap_outline(P, segs, *, tol: float = 0.40, merge: float = 0.30, straight_deg: float = 8.0):
        """Move outline vertices onto the walls so the ring beam frames into them.

        A vertex within `tol` of a wall end point moves onto it; otherwise, within `tol` of a wall
        centreline, onto its projection.  Vertices then closer than `merge` to the previous one, and
        vertices where the outline turns by less than `straight_deg`, are dropped.
        """
        ends = np.array([p for a, b, _ in segs for p in (a, b)])
        out = []
        for v in np.asarray(P, float):
            d = np.linalg.norm(ends - v, axis=1); k = int(d.argmin())
            if d[k] <= tol:
                v = ends[k].copy()
            else:
                best = (tol, None)
                for a, b, _ in segs:
                    ab = b - a; L2 = float(ab @ ab)
                    if L2 < 1e-12:
                        continue
                    q = a + np.clip(float((v - a) @ ab) / L2, 0.0, 1.0) * ab
                    dq = float(np.linalg.norm(v - q))
                    if dq < best[0]:
                        best = (dq, q)
                if best[1] is not None:
                    v = best[1].copy()
            if not out or np.linalg.norm(v - out[-1]) > merge:
                out.append(v)
        if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= merge:
            out.pop()
        # collapse edges shorter than min_edge (zigzags left by snapping) into their midpoint
        min_edge = 1.0
        while len(out) > 3:
            L = [np.linalg.norm(out[(i + 1) % len(out)] - out[i]) for i in range(len(out))]
            i = int(np.argmin(L))
            if L[i] >= min_edge:
                break
            j = (i + 1) % len(out)
            mid = (out[i] + out[j]) / 2.0
            out[i] = mid
            out.pop(j)
        changed = True
        while changed and len(out) > 3:
            changed = False
            for i in range(len(out)):
                a, v, b = out[i - 1], out[i], out[(i + 1) % len(out)]
                u, w = v - a, b - v
                nu, nw = np.linalg.norm(u), np.linalg.norm(w)
                if nu < 1e-9 or nw < 1e-9 or \
                        math.degrees(math.acos(np.clip(float(u @ w) / (nu * nw), -1.0, 1.0))) < straight_deg:
                    out.pop(i); changed = True
                    break
        return np.array(out)

    def _footprint_polygons(self, rects_2d, *, res: float = 0.05, min_area: float = 4.0,
                            simplify: float = 0.20):
        """Building outline(s) traced from the walls, as CCW polygons on the wall centrelines.

        Every wall (structural or not) is drawn at its thickness on a `res` raster, in the plan's
        principal frame.  A morphological closing with a square of side 2 x footprint_close_m (default
        6 m, the maximum slab span) bridges every gap narrower than one slab span: door and window
        openings, facade segments the vectorizer missed, and notches a slab would span anyway.  Re-entrant
        corners, open notches and gaps between blocks wider than that remain outside.  A square rather
        than a disc keeps rectilinear corners sharp.  The enclosed area (rooms) is then filled, the
        outline moved inward by half the median wall thickness onto the wall centrelines, jags under 1 m
        smoothed, and the result simplified (Douglas-Peucker, `simplify` m).  Outlines below `min_area`
        m2 or 5% of the largest are dropped.  Courtyards enclosed on all sides remain inside the outline.
        """
        import cv2
        segs = [(np.asarray(r["p1"], float), np.asarray(r["p2"], float), max(float(r["thickness"]), 0.08))
                for r in rects_2d]
        pts = np.array([p for a, b, _ in segs for p in (a, b)])
        pad = self.footprint_close_m + 1.0
        lo = pts.min(axis=0) - pad
        hi = pts.max(axis=0) + pad
        while (hi - lo).prod() / res ** 2 > 3.0e7:      # keep the raster below ~30 Mpx
            res *= 1.5
        W, H = int(math.ceil((hi[0] - lo[0]) / res)) + 1, int(math.ceil((hi[1] - lo[1]) / res)) + 1
        mask = np.zeros((H, W), np.uint8)
        px = lambda p: (int(round((p[0] - lo[0]) / res)), int(round((p[1] - lo[1]) / res)))  # noqa: E731
        for a, b, t in segs:
            cv2.line(mask, px(a), px(b), 255, thickness=max(1, int(round(t / res))))
        side = 2 * max(1, int(round(self.footprint_close_m / res))) + 1
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (side, side)))
        free = (closed == 0).astype(np.uint8)
        _n, lab = cv2.connectedComponents(free, connectivity=4)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        solid = (~(np.isin(lab, border[border > 0]) & (free > 0))).astype(np.uint8) * 255
        inset = int(round(0.5 * float(np.median([t for _, _, t in segs])) / res))
        if inset > 0:
            solid = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * inset + 1, 2 * inset + 1)))
        k = max(1, int(round(1.5 / res)))      # steps and strips narrower than 1.5 m are smoothed out
        sq = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        solid = cv2.morphologyEx(cv2.morphologyEx(solid, cv2.MORPH_OPEN, sq), cv2.MORPH_CLOSE, sq)
        contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            a_m2 = cv2.contourArea(c) * res * res
            if a_m2 < min_area:
                continue
            c = cv2.approxPolyDP(c, simplify / res, True)[:, 0, :].astype(float)
            P = self._snap_outline(c * res + lo, segs)
            if len(P) < 3:
                continue
            if self._poly_area(P) < 0:
                P = P[::-1]
            polys.append((a_m2, [(float(x), float(y)) for x, y in P]))
        if not polys:
            return []
        big = max(a for a, _ in polys)
        return [p for a, p in sorted(polys, key=lambda t: -t[0]) if a >= 0.05 * big]

    @staticmethod
    def _ring_length(poly):
        P = np.asarray(poly, float)
        return float(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum()) if len(P) > 1 else 0.0

    def _find_facade_runs(self, rects_2d, piers):
        """Facade walls along the slab outline, to be kept as gravity-only panels.

        For every outline edge, the non-shear wall rects parallel to it (within 10 deg) whose end points lie
        within facade_tol of it are projected onto it; overlapping projections and gaps up to 0.30 m
        (vectorization breaks) are merged, and the stretches under a shear-wall pier on the same edge are
        removed.  Runs that end within 0.30 m of an outline corner are extended to it; runs shorter than
        facade_min_len are dropped (openings and stubs stay unsupported).  Each run lies exactly on the
        outline edge, so the panel top coincides with the ring beam.  Shear-wall pier ends within 0.20 m of
        an edge (close enough for the joint merge in connect.support_joints) are recorded in
        self._sw_ring_pts so the ring beam is also jointed to facade shear walls.
        """
        tol, sin_tol = self.facade_tol, math.sin(math.radians(10.0))
        runs, self._sw_ring_pts = [], []
        for poly in self._slab_polys:
            P = [np.asarray(p, float) for p in poly]
            for ei in range(len(P)):
                A, B = P[ei], P[(ei + 1) % len(P)]
                d = B - A
                L = float(np.hypot(*d))
                if L < 1e-6:
                    continue
                u = d / L
                nrm = np.array([-u[1], u[0]])

                def on_edge(p1, p2, tol_):
                    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
                    v = p2 - p1
                    lv = float(np.hypot(*v))
                    if lv < 1e-6 or abs(float(u[0] * v[1] - u[1] * v[0])) / lv > sin_tol:
                        return None
                    if max(abs(float((p1 - A) @ nrm)), abs(float((p2 - A) @ nrm))) > tol_:
                        return None
                    t1, t2 = sorted((float((p1 - A) @ u), float((p2 - A) @ u)))
                    t1, t2 = max(t1, 0.0), min(t2, L)
                    return (t1, t2) if t2 - t1 > 0.05 else None

                for pr in piers:
                    if on_edge(pr["ends"][:2], pr["ends"][2:], 0.20):
                        # the pier's own end point (not its projection, which would split the pier a few mm
                        # from its corner and leave a sliver panel)
                        for e in (pr["ends"][:2], pr["ends"][2:]):
                            te = float((np.asarray(e, float) - A) @ u)
                            if 0.05 < te < L - 0.05:
                                self._sw_ring_pts.append((ei, id(poly), tuple(float(v) for v in e)))
                if L < self.facade_min_len:
                    continue
                iv = []
                for r in rects_2d:
                    if not r["is_sw"]:
                        s = on_edge(r["p1"], r["p2"], tol)
                        if s:
                            iv.append((s[0], s[1], r))
                if not iv:
                    continue
                iv.sort(key=lambda x: x[0])
                merged = []
                for t0, t1, r in iv:
                    if merged and t0 <= merged[-1][1] + 0.30:
                        merged[-1][1] = max(merged[-1][1], t1)
                        merged[-1][2].append(r)
                    else:
                        merged.append([t0, t1, [r]])
                sw_iv = [s for pr in piers for s in [on_edge(pr["ends"][:2], pr["ends"][2:], tol)] if s]
                for t0, t1, rs in merged:
                    pieces = [(t0, t1)]
                    for a, b in sw_iv:
                        nxt = []
                        for c0, c1 in pieces:
                            if b <= c0 or a >= c1:
                                nxt.append((c0, c1))
                                continue
                            if a > c0:
                                nxt.append((c0, a))
                            if b < c1:
                                nxt.append((b, c1))
                        pieces = nxt
                    for c0, c1 in pieces:
                        c0 = 0.0 if c0 <= 0.30 else c0
                        c1 = L if c1 >= L - 0.30 else c1
                        if c1 - c0 < self.facade_min_len:
                            continue
                        t = float(np.median([r["thickness"] for r in rs]))
                        runs.append(dict(p1=tuple(float(v) for v in A + c0 * u),
                                         p2=tuple(float(v) for v in A + c1 * u),
                                         length=c1 - c0, thickness=max(t, self.gravity_wall_min_t),
                                         wall_id=rs[0]["wall_id"], rect_id=rs[0]["rect_id"]))
        return runs

    def _insert_ring_points(self, pairs):
        """Insert the end points of facade runs (and of facade shear-wall piers) into the slab outlines as
        collinear vertices, so the ring beam is divided there and shares a joint with each wall end."""
        pts = [np.asarray(p, float) for pr in pairs for p in pr]
        sw = getattr(self, "_sw_ring_pts", [])
        if not pts and not sw:
            return
        Q = np.vstack(pts) if pts else np.zeros((0, 2))
        out = []
        for poly in self._slab_polys:
            P = [tuple(map(float, p)) for p in poly]
            new = []
            for ei in range(len(P)):
                A, B = np.array(P[ei]), np.array(P[(ei + 1) % len(P)])
                new.append(P[ei])
                d = B - A
                L = float(np.hypot(*d))
                if L < 1e-6:
                    continue
                u = d / L
                cand = []          # (t along the edge, point)
                if len(Q):
                    t = (Q - A) @ u
                    off = np.abs((Q - A) @ np.array([-u[1], u[0]]))
                    sel = (off < 1e-6) & (t > 0.05) & (t < L - 0.05)
                    cand += [(float(tv), tuple(map(float, Q[i]))) for tv, i in zip(t[sel], np.flatnonzero(sel))]
                # shear-wall pier ends recorded for this edge (up to 0.20 m off it: the ring bends onto the corner)
                cand += [(float((np.asarray(p) - A) @ u), p) for (e_i, pid, p) in sw if e_i == ei and pid == id(poly)]
                last = 0.0
                for tv, p in sorted(cand):
                    if tv - last > 0.05 and tv < L - 0.05:
                        new.append(p)
                        last = tv
            out.append(new)
        self._slab_polys = out

    def _beam_section_name(self):
        """Register (once) and return the default beam section name."""
        w_mm = int(round(self.beam_width_m * 1000))
        d_mm = int(round(self.beam_depth_m * 1000))
        name = f"B{d_mm}X{w_mm}"
        if name not in self.beam_sections:
            self.beam_sections[name] = BeamSection(
                name=name, material="CONC",
                width_m=self.beam_width_m, depth_m=self.beam_depth_m)
        return name

    def _slab_section_name(self):
        """Register (once) and return the slab section name (t snapped to 25mm)."""
        t_mm = max(25, int(round(self.slab_thickness_m * 1000 / 25.0)) * 25)
        name = f"SLAB{t_mm}"
        if name not in self.slab_sections:
            self.slab_sections[name] = SlabSection(
                name=name, material="CONC", thickness_m=t_mm / 1000.0)
        return name

    def _build_story_beams(self, story, rings):
        """
        Floor-level beams at the top of `story`:
          - a perimeter ring beam along each slab boundary (always), plus
          - tie/spandrel beams over wall tops per `beam_mode`.
        Edges are de-duplicated so a wall top that lies on the ring is not
        doubled.  `rings` is a list of boundary node-id loops (one per slab).
        """
        sec = self._beam_section_name()
        edges = {}  # frozenset(a, b) -> (a, b)

        # 1. Perimeter ring along each slab boundary.
        for ring in rings:
            n = len(ring)
            for i in range(n):
                a, b = ring[i], ring[(i + 1) % n]
                if a != b:
                    edges[frozenset((a, b))] = (a, b)

        # 2. Interior tie/spandrel beams over wall tops.
        if self.beam_mode != "perimeter":
            for wp in self.wall_panels:
                if wp.story != story or len(wp.nodes) < 4:
                    continue
                if self.beam_mode == "perimeter_sw" and not wp.is_shear_wall:
                    continue
                a, b = wp.nodes[3], wp.nodes[2]  # TL, TR -> wall top edge
                if a != b:
                    edges.setdefault(frozenset((a, b)), (a, b))

        # 3. Interior grid beams: load paths along structural axes between
        #    vertical supports (columns / walls).  Without these, interior
        #    slab regions have no beam to span to.
        if self._grid_beam_lines and self.beam_mode != "perimeter":
            z_top = self.stories[story]["z_top"]
            for (p1, p2) in self._grid_beam_lines:
                a = self._get_or_create_node(p1[0], p1[1], z_top).id
                b = self._get_or_create_node(p2[0], p2[1], z_top).id
                if a != b:
                    edges.setdefault(frozenset((a, b)), (a, b))

        for a, b in edges.values():
            self.frame_members.append(FrameMember(
                id=f"B_{uuid.uuid4().hex[:6]}",
                start_node=a, end_node=b,
                section=sec, member_type="beam", story=story))

    def _build_story_slab(self, story, hull_ids):
        """One floor slab over the story footprint, carrying a rigid diaphragm."""
        if len(hull_ids) < 3:
            logger.warning("  story %d: <3 boundary nodes, slab skipped",
                           story + 1)
            return
        sec = self._slab_section_name()
        diaph = ""
        if self.add_diaphragm:
            diaph = f"D{story + 1}"
            if diaph not in self.diaphragms:
                self.diaphragms.append(diaph)
        self.slabs.append(Slab(
            id=f"SL_{uuid.uuid4().hex[:6]}",
            nodes=list(hull_ids),
            section=sec,
            thickness_m=self.slab_sections[sec].thickness_m,
            story=story,
            diaphragm=diaph))

    # ------------------------------------------------------------------
    # Columns: pier consolidation, short-pier demotion, boundary + corner
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Principal frame
    # ------------------------------------------------------------------
    @staticmethod
    def dominant_angle(segments):
        """Length-weighted dominant direction (degrees, in (-45, 45]) of a set of 2-D segments,
        from the circular mean of 4*phi, so walls at phi and phi + 90 deg reinforce each other."""
        sx = sy = 0.0
        for (x1, y1), (x2, y2) in segments:
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1e-9:
                continue
            phi = math.atan2(y2 - y1, x2 - x1)
            sx += L * math.cos(4 * phi); sy += L * math.sin(4 * phi)
        if sx == 0.0 and sy == 0.0:
            return 0.0
        return math.degrees(math.atan2(sy, sx) / 4.0)

    def _enter_principal_frame(self):
        """Rotate the enriched plan (wall points, predicted columns) by -theta about its centroid when
        its dominant wall direction deviates from the x axis by more than axis_tol_deg."""
        import copy
        segs, allp = [], []
        for w in self.data.get("walls", []):
            if w.get("rejected"):
                continue
            pts = {p["id"]: (p["x"], p["y"]) for p in w.get("points", [])}
            for r in w.get("rects", []):
                a, b = pts.get(r["p1_id"]), pts.get(r["p2_id"])
                if a is not None and b is not None:
                    segs.append((a, b)); allp += [a, b]
        theta = self.dominant_angle(segs)
        if abs(theta) <= self.axis_tol_deg or not allp:
            return
        cx = sum(p[0] for p in allp) / len(allp); cy = sum(p[1] for p in allp) / len(allp)
        c, s = math.cos(math.radians(-theta)), math.sin(math.radians(-theta))
        rot = lambda x, y: (cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy))
        data = copy.deepcopy(self.data)
        for w in data.get("walls", []):
            for p in w.get("points", []):
                p["x"], p["y"] = rot(p["x"], p["y"])
        for col in data.get("columns", []) or []:
            if "x" in col and "y" in col:
                col["x"], col["y"] = rot(col["x"], col["y"])
        self.data = data
        self._frame = (theta, cx, cy)
        self.frame_angle_deg = round(theta, 3)
        logger.info("  principal frame: plan rotated by %.2f deg for the build", -theta)

    def _leave_principal_frame(self):
        """Rotate every node back by +theta (the inverse of _enter_principal_frame)."""
        theta, cx, cy = self._frame
        c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
        for n in self.nodes.values():
            x, y = n.x - cx, n.y - cy
            n.x = round(cx + c * x - s * y, 4); n.y = round(cy + s * x + c * y, 4)
        self._frame = None

    def _split_bent_groups(self, groups, tol_m: float = 0.50):
        """A Stage-4 pier group is meant to be one collinear run.  Groups whose member end points lie
        more than tol_m off their common line (parallel offset walls, bends) are split into straight
        clusters, each emitted as its own pier, instead of being collapsed onto one averaged line."""
        out = {}
        for key, members in groups.items():
            P = np.array([p for r in members for p in (r["p1"], r["p2"])], float)
            c = P.mean(axis=0)
            vt = np.linalg.svd(P - c)[2]
            if len(members) < 2 or np.abs((P - c) @ vt[1]).max() <= tol_m:
                out[key] = members
                continue
            clusters = []          # [origin, unit direction, members]
            for r in sorted(members, key=lambda r: -math.dist(r["p1"], r["p2"])):
                a, b = np.array(r["p1"], float), np.array(r["p2"], float)
                d = b - a; L = float(np.hypot(*d)); d = d / L if L > 1e-9 else np.array([1.0, 0.0])
                for cl in clusters:
                    o, u, mem = cl
                    nrm = np.array([-u[1], u[0]])
                    if (abs(float(np.dot(d, u))) >= math.cos(math.radians(self.axis_tol_deg))
                            and abs(float(np.dot(a - o, nrm))) <= tol_m and abs(float(np.dot(b - o, nrm))) <= tol_m):
                        mem.append(r); break
                else:
                    clusters.append([a, d, [r]])
            for k, (_o, _u, mem) in enumerate(clusters):
                # the Stage-4 pier length refers to the whole group, not to this cluster
                out[key if k == 0 else f"{key}.{k}"] = [dict(r, pier_len=None) for r in mem]
        return out

    def _build_piers(self, rects_2d):
        """Group selected shear-wall rects into continuous piers.

        Rects are grouped by the pier id assigned in Stage 4 (collinear runs).
        Each pier returns its straight end-to-end endpoints, length and
        thickness, so it can be emitted as a single clean panel.
        """
        groups: dict = {}
        for r in rects_2d:
            if not r["is_sw"]:
                continue
            key = r["pier_id"] if r["pier_id"] is not None else f"rect:{r['rect_id']}"
            groups.setdefault(key, []).append(r)

        if self.principal_frame:
            groups = self._split_bent_groups(groups, tol_m=self.snap_tol_m)

        piers = []
        for key, members in groups.items():
            xs, ys = [], []
            for r in members:
                xs += [r["p1"][0], r["p2"][0]]
                ys += [r["p1"][1], r["p2"][1]]
            dx, dy = max(xs) - min(xs), max(ys) - min(ys)
            thickness = max(r["thickness"] for r in members)
            P = np.column_stack([xs, ys]).astype(float)
            c = P.mean(axis=0)
            d = np.linalg.svd(P - c)[2][0]
            ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
            perp = np.array(ys if dx >= dy else xs, float)
            snap_move = float(np.abs(perp - perp.mean()).max())
            if self.principal_frame and (min(ang, 90.0 - ang) > self.axis_tol_deg or snap_move > self.snap_tol_m):
                # off-axis pier (or one that snapping would move by more than snap_tol_m): straight
                # end-to-end panel along its own principal line
                t = (P - c) @ d
                a, b = c + d * t.min(), c + d * t.max()
                ends = (float(a[0]), float(a[1]), float(b[0]), float(b[1]))
                length = float(t.max() - t.min())
            elif dx >= dy:                     # horizontal pier
                ymean = sum(ys) / len(ys)
                ends = (min(xs), ymean, max(xs), ymean)
                length = dx
            else:                              # vertical pier
                xmean = sum(xs) / len(xs)
                ends = (xmean, min(ys), xmean, max(ys))
                length = dy
            plen = members[0].get("pier_len") or 0.0
            piers.append(dict(
                key=key, ends=ends, length=max(length, plen),
                thickness=thickness,
                wall_id=members[0]["wall_id"], rect_id=members[0]["rect_id"],
                center=((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)))
        return piers

    def _merge_overlapping_piers(self, piers, min_overlap: float = 0.01, max_deg: float = 5.0):
        """Merge shear-wall piers that are copies of one wall into a single pier.

        Two piers are copies when they are at most `max_deg` apart, both ends of the shorter lie within half the
        larger thickness of the longer one's line (the two walls overlap in plan) and they overlap by more than
        `min_overlap` along it. Groups are closed transitively; each becomes one pier on the line of its longest
        member, spanning the extent of all members, with the largest thickness. Counts go to self.wall_merge_stats.
        """
        n = len(piers)
        st = dict(groups=0, piers_before=0, piers_after=0, overlap_m=0.0)
        self.wall_merge_stats = st
        if n < 2:
            return piers
        seg = []
        for pr in piers:
            a = np.array(pr["ends"][:2], float)
            b = np.array(pr["ends"][2:], float)
            L = float(np.linalg.norm(b - a))
            seg.append((a, b, (b - a) / L if L > 1e-9 else np.array([1.0, 0.0]), L))
        par = list(range(n))

        def _f(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i

        cos_max = math.cos(math.radians(max_deg))
        for i in range(n):
            for j in range(i + 1, n):
                k1, k2 = (i, j) if seg[i][3] >= seg[j][3] else (j, i)
                a1, _, u1, L1 = seg[k1]
                a2, b2, u2, L2 = seg[k2]
                if L1 < 1e-9 or L2 < 1e-9 or abs(float(u1 @ u2)) < cos_max:
                    continue
                nrm = np.array([-u1[1], u1[0]])
                off = 0.5 * max(piers[k1]["thickness"], piers[k2]["thickness"])
                if abs(float((a2 - a1) @ nrm)) > off or abs(float((b2 - a1) @ nrm)) > off:
                    continue
                t1, t2 = sorted((float((a2 - a1) @ u1), float((b2 - a1) @ u1)))
                if min(L1, t2) - max(0.0, t1) > min_overlap:
                    par[_f(i)] = _f(j)
        groups = {}
        for i in range(n):
            groups.setdefault(_f(i), []).append(i)
        out = []
        for idx in groups.values():
            if len(idx) == 1:
                out.append(piers[idx[0]])
                continue
            ref = max(idx, key=lambda k: seg[k][3])
            o, _, u, _ = seg[ref]
            ts = [float((p - o) @ u) for k in idx for p in (seg[k][0], seg[k][1])]
            a, b = o + u * min(ts), o + u * max(ts)
            length = max(ts) - min(ts)
            out.append(dict(piers[ref], ends=(float(a[0]), float(a[1]), float(b[0]), float(b[1])),
                            # a Stage-4 pier length longer than the drawn extent is kept, as in _build_piers
                            length=max([length] + [piers[k]["length"] for k in idx]),
                            thickness=max(piers[k]["thickness"] for k in idx),
                            center=(float((a[0] + b[0]) / 2.0), float((a[1] + b[1]) / 2.0))))
            st["groups"] += 1
            st["piers_before"] += len(idx)
            st["piers_after"] += 1
            st["overlap_m"] += sum(seg[k][3] for k in idx) - length
        st["overlap_m"] = round(max(st["overlap_m"], 0.0), 3)
        if st["groups"]:
            logger.info("  overlapping shear-wall piers: %d group(s), %d piers -> %d (%.2f m of overlap removed)",
                        st["groups"], st["piers_before"], st["piers_after"], st["overlap_m"])
        return out

    def _build_story_piers(self, story, z_bot, z_top, piers):
        """Emit wall panels per pier and the column frame.

        - A pier shorter than col_max_len is modelled as a single column.
        - A pier longer than max_pier_len is split into N equal sub-piers
          (each <= max_pier_len) with a column at every joint, since real walls
          that long are interrupted by openings/columns rather than monolithic.
        - Otherwise the pier is one wall panel with boundary columns at its ends.
        """
        import math
        legacy = self.pier_columns == "legacy"
        for pr in piers:
            x1, y1, x2, y2 = pr["ends"]
            L = pr["length"]
            # legacy: piers under col_max_len are columns.  ec8: only piers with l_w / b_w <= 4 are columns;
            # EN 1998-1 5.1.2 classifies a member with l_w / b_w > 4 as a wall.
            demote = L < self.col_max_len if legacy else L <= 4.0 * max(pr["thickness"], 1e-3)
            if demote:
                cx, cy = pr["center"]
                self._add_column(cx, cy, z_bot, z_top, story, source="short_pier")
                continue

            # split long piers (20% tolerance so a 3.1 m wall stays whole)
            n = 1
            if L > self.max_pier_len * 1.2:
                n = int(math.ceil(L / self.max_pier_len))
            for k in range(n):
                ax1 = x1 + (x2 - x1) * k / n
                ay1 = y1 + (y2 - y1) * k / n
                ax2 = x1 + (x2 - x1) * (k + 1) / n
                ay2 = y1 + (y2 - y1) * (k + 1) / n
                self._add_wall_panel(ax1, ay1, ax2, ay2, z_bot, z_top,
                                     pr["thickness"], True, story,
                                     pr["wall_id"], pr["rect_id"])
            if self.boundary_columns and legacy:
                for k in range(n + 1):
                    jx = x1 + (x2 - x1) * k / n
                    jy = y1 + (y2 - y1) * k / n
                    self._add_column(jx, jy, z_bot, z_top, story, source="pier_boundary")

    def _build_corner_columns(self, story, z_bot, z_top):
        """Legacy: place a column at every footprint corner of this story."""
        for (x, y) in getattr(self, "_footprint_corners", []):
            self._add_column(x, y, z_bot, z_top, story, source="corner")

    # -- structural grid (new default) ---------------------------------

    @staticmethod
    def _import_structural_grid():
        import sys as _sys
        _here = os.path.dirname(os.path.abspath(__file__))
        _s3 = os.path.join(_here, "..", "stages", "stage_3")
        if _s3 not in _sys.path:
            _sys.path.insert(0, _s3)
        import structural_grid as sg
        return sg

    def _compute_grid(self, rects_2d):
        """
        Detect the structural grid and decide column points.

        Priority for column points:
          1. "columns" list in the enriched JSON (GNN node predictions,
             written by Stage 4) -- the model decides, rules only validate.
          2. structural_grid rule engine (grid + span; pier ends are handled
             by _build_story_piers so they are not duplicated here).
        Interior beam spans along grid axes are computed in both cases.
        """
        try:
            sg = self._import_structural_grid()
        except ImportError:
            logger.warning("structural_grid module not found -- "
                           "falling back to corner columns")
            self._grid = None
            return

        segs = [sg.Segment(np.array(r["p1"], float), np.array(r["p2"], float),
                           r["thickness"], bool(r["is_sw"]), r["rect_id"])
                for r in rects_2d]

        gnn_cols = (self.data.get("columns") or []) if self.column_source == "hybrid" else []
        preset = sg.GRID_PRESETS[self.column_grid]
        fp = self._slab_polys if getattr(self, "_footprint_ok", False) else None
        # gravity facade walls are vertical supports for the grid (no grid or span column on them)
        extra = [sg.Segment(np.array(r["p1"], float), np.array(r["p2"], float), r["thickness"], False, "facade")
                 for r in self._facade_runs] if self.facade_walls == "gravity" else []
        res = sg.place_columns(segs, max_span=self.max_span, pier_end_columns=False, footprint=fp,
                               extra_supports=extra, **preset)
        if gnn_cols and self.column_grid == "coarse":
            # The network chooses among the unsupported coarse-grid intersections; the span rule then
            # guarantees supports at <= max_span along every axis.
            n_rule = len(res.columns)
            res.columns = sg.select_columns(res, segs, [(c["x"], c["y"]) for c in gnn_cols],
                                            snap=self.gnn_snap_m, max_span=self.max_span,
                                            min_col_spacing=preset["min_col_spacing"], extra_supports=extra)
            logger.info("  coarse grid: %d rule columns -> %d (%d GNN-selected, %d span)", n_rule,
                        len(res.columns), sum(c.reason == "gnn" for c in res.columns),
                        sum(c.reason == "span" for c in res.columns))
        elif gnn_cols:
            # Published behaviour: GNN-predicted points replace the grid points; axes and beams from rules.
            res.columns = [sg.ColumnPoint(float(c["x"]), float(c["y"]),
                                          c.get("source", "gnn"),
                                          float(c.get("size_m", self.col_size)))
                           for c in gnn_cols]
            logger.info("  grid columns: %d GNN-predicted points", len(res.columns))
        if self.slab_cover_m and self.slab_cover_m > 0 and self.column_grid == "coarse":
            add = sg.cover_slab(res, segs, res.columns, d_max=self.slab_cover_m, extra_supports=extra)
            res.columns = res.columns + add
            logger.info("  slab coverage (<= %.1f m): %d column(s) added", self.slab_cover_m, len(add))
        sg.size_all_columns(res, self.n_stories, fc_mpa=self.fc)
        self._grid = res
        self._grid_beam_lines = sg.beam_lines(res, segs, extra_supports=extra)
        logger.info("  grid: %d x-axes, %d y-axes, %d columns, "
                    "%d interior beam spans",
                    len(res.axes_x), len(res.axes_y), len(res.columns),
                    len(self._grid_beam_lines))

    # ColumnPoint.reason -> column source tag written to the JSON
    _GRID_SOURCE = {"grid": "grid_rule", "span": "span_rule", "gnn": "gnn", "pier_end": "pier_boundary"}

    def _build_grid_columns(self, story, z_bot, z_top):
        for c in self._grid.columns:
            self._add_column(c.x, c.y, z_bot, z_top, story, size=c.size_m,
                             source=self._GRID_SOURCE.get(c.reason, c.reason))

    def _column_section_name(self, size=None):
        b = size or self.col_size
        b_mm = int(round(b * 1000))
        name = f"C{b_mm}X{b_mm}"
        if name not in self.column_sections:
            self.column_sections[name] = ColumnSection(
                name=name, material="CONC", width_m=b, depth_m=b)
        return name

    def _add_column(self, x, y, z_bot, z_top, story, size=None, source="other"):
        """Create one vertical column member (de-duplicated per story/location).

        `source` records the placement rule: grid_rule, span_rule, gnn, short_pier, pier_boundary, corner,
        post_beam_end, post_floating, post_corner, post_span.  When two rules place a column at the same
        location the first one wins, both for the tag and for the section.
        """
        key = (story, round(x, 3), round(y, 3))
        if key in self._col_keys:
            return
        self._col_keys.add(key)
        sec = self._column_section_name(size)
        n_b = self._get_or_create_node(x, y, z_bot)
        n_t = self._get_or_create_node(x, y, z_top)
        self.frame_members.append(FrameMember(
            id=f"C_{uuid.uuid4().hex[:6]}",
            start_node=n_b.id, end_node=n_t.id,
            section=sec, member_type="column", story=story, source=source))

    # ------------------------------------------------------------------
    # Export to ETABS via COM (uses the ETABSHandler)
    # ------------------------------------------------------------------

    def push_to_etabs(
        self,
        handler=None,
        *,
        attach: bool = False,
        program_path: Optional[str] = None,
        visible: bool = True,
        save_path: Optional[str] = None,
    ):
        """
        Push the built 3D model into ETABS.

        Parameters
        ----------
        handler : ETABSHandler, optional
            Pre-connected handler. If None, creates a new connection.
        save_path : str, optional
            Path to save the .edb file.
        """
        try:
            import comtypes.client
        except ImportError:
            logger.error("comtypes not available — ETABS push requires Windows + comtypes")
            return False

        close_handler = False
        if handler is None:
            try:
                from .etabs_handler import ETABSHandler
            except ImportError:
                from etabs.etabs_handler import ETABSHandler
            handler = ETABSHandler(
                attach=attach,
                specify_path=program_path is not None,
                program_path=program_path,
                visible=visible,
            )
            handler.connect_to_etabs()
            close_handler = True

        sap = handler._sap_model

        if sap is None:
            logger.error("ETABS push failed: _sap_model is None — connection not established")
            return False

        try:
            # 0. Initialize a blank model with kN/m units (unit code 6)
            ret = sap.InitializeNewModel(6)
            if ret != 0:
                logger.warning("ETABS: InitializeNewModel returned %s", ret)
            ret = sap.File.NewBlank()
            if ret != 0:
                logger.warning("ETABS: File.NewBlank returned %s", ret)
            logger.info("ETABS: new blank model initialized (kN/m)")

            # 1. Define material (use SetMaterial_1 so the concrete is design-aware)
            MATERIAL_CONCRETE = 2
            try:
                if self.concrete_model == "ec2":
                    ret = sap.PropMaterial.SetMaterial_1(
                        "CONC", MATERIAL_CONCRETE, "Europe", "EN 1992-1-1 per EN 206-1", f"C{int(self.fc)}/{int(self.fc) + 7}")
                else:
                    ret = sap.PropMaterial.SetMaterial_1(
                        "CONC", MATERIAL_CONCRETE, "ACI 318-19", "Normalweight", "4000Psi")
                if ret != 0:
                    raise RuntimeError(f"SetMaterial_1 returned {ret}")
            except Exception as e:
                logger.warning("ETABS: SetMaterial_1 failed (%s); falling back to SetMaterial", e)
                ret = sap.PropMaterial.SetMaterial("CONC", MATERIAL_CONCRETE)
                if ret != 0:
                    logger.warning("ETABS: SetMaterial returned %s", ret)

            E_mpa = self.conc_E
            ret = sap.PropMaterial.SetMPIsotropic(
                "CONC", E_mpa * 1000,  # kN/m²
                0.2, self.conc_alpha)
            if ret != 0:
                logger.warning("ETABS: SetMPIsotropic returned %s", ret)
            if self.concrete_model == "ec2":
                ret = sap.PropMaterial.SetWeightAndMass("CONC", 1, self.conc_gamma)
                if ret != 0:
                    logger.warning("ETABS: SetWeightAndMass(CONC) returned %s", ret)
            logger.info("ETABS: defined material CONC (fc=%.0f MPa, E=%.0f MPa)",
                        self.fc, E_mpa)
            if any(sec.material == "MASONRY" for sec in self.wall_sections.values()):
                # masonry infill for the gravity-only facade panels (eMatType 8 = Masonry); not verified in ETABS
                MATERIAL_MASONRY = 8
                ret = sap.PropMaterial.SetMaterial("MASONRY", MATERIAL_MASONRY)
                if ret != 0:
                    logger.warning("ETABS: SetMaterial(MASONRY) returned %s", ret)
                ret = sap.PropMaterial.SetMPIsotropic("MASONRY", self.masonry_e * 1000, 0.15, 0.000006)
                if ret != 0:
                    logger.warning("ETABS: SetMPIsotropic(MASONRY) returned %s", ret)
                ret = sap.PropMaterial.SetWeightAndMass("MASONRY", 1, self.masonry_gamma)
                if ret != 0:
                    logger.warning("ETABS: SetWeightAndMass(MASONRY) returned %s", ret)
                logger.info("ETABS: defined material MASONRY (E=%.0f MPa, %.1f kN/m3)",
                            self.masonry_e, self.masonry_gamma)

            # 2. Define wall sections (correct signature: Name, WallPropType, ShellType, MatProp, Thickness)
            for sec in self.wall_sections.values():
                # eWallPropType: 1=Specified
                # eShellType: 1=ShellThin, 2=ShellThick, 3=Membrane, 4=Plate, 5=Layered
                try:
                    ret = sap.PropArea.SetWall(
                        sec.name,
                        1,                  # eWallPropType.Specified
                        1,                  # eShellType.ShellThin
                        sec.material,
                        sec.thickness_m,
                    )
                    if ret != 0:
                        raise RuntimeError(f"SetWall returned {ret}")
                    if sec.modifiers:
                        # gravity-only facade wall (GRAVITY_WALL_MODIFIERS); not verified against ETABS
                        retm = sap.PropArea.SetModifiers(sec.name, list(sec.modifiers))
                        retm = retm[-1] if isinstance(retm, (tuple, list)) else retm
                        if retm != 0:
                            logger.warning("ETABS: SetModifiers(%s) returned %s", sec.name, retm)
                    logger.info("ETABS: defined section %s (t=%.0fmm)",
                                sec.name, sec.thickness_m * 1000)
                except Exception as e:
                    logger.warning("ETABS: could not define section %s: %s",
                                   sec.name, e)

            # 2b. Define beam frame sections (PropFrame.SetRectangle takes
            #     depth, width in the present units = metres).
            for bsec in self.beam_sections.values():
                try:
                    ret = sap.PropFrame.SetRectangle(
                        bsec.name, "CONC", bsec.depth_m, bsec.width_m)
                    if ret != 0:
                        raise RuntimeError(f"SetRectangle returned {ret}")
                    logger.info("ETABS: defined beam section %s (%.0fx%.0fmm)",
                                bsec.name, bsec.depth_m * 1000, bsec.width_m * 1000)
                except Exception as e:
                    logger.warning("ETABS: could not define beam section %s: %s",
                                   bsec.name, e)

            # 2c. Define floor slab sections (concrete shell).
            for ssec in self.slab_sections.values():
                try:
                    # eSlabType: 0=Slab ; eShellType: 1=ShellThin
                    ret = sap.PropArea.SetSlab(
                        ssec.name, 0, 1, "CONC", ssec.thickness_m)
                    if ret != 0:
                        raise RuntimeError(f"SetSlab returned {ret}")
                    logger.info("ETABS: defined slab section %s (t=%.0fmm)",
                                ssec.name, ssec.thickness_m * 1000)
                except Exception as e:
                    logger.warning("ETABS: could not define slab section %s: %s",
                                   ssec.name, e)

            # 3. Define stories FIRST, before any geometry, so areas auto-assign by Z.
            # ETABS expects stories ordered TOP-DOWN (highest first).
            n_stories = len(self.stories)
            if n_stories > 0:
                stories_top_down = list(reversed(self.stories))
                story_names = [s["label"] for s in stories_top_down]
                story_heights = [s["height"] for s in stories_top_down]
                try:
                    ret = sap.Story.SetStories_2(
                        self.base_z,          # base elevation
                        n_stories,            # number of stories
                        story_names,          # names (top -> bottom)
                        story_heights,        # heights
                        [False] * n_stories,  # is master story
                        [""] * n_stories,     # similar to story
                        [False] * n_stories,  # splice above
                        [0.0] * n_stories,    # splice height
                        [1] * n_stories,      # color
                    )
                    if ret != 0:
                        logger.warning("ETABS: SetStories_2 returned %s", ret)
                    else:
                        logger.info("ETABS: defined %d stories", n_stories)
                except Exception as e:
                    logger.warning("ETABS: story definition error: %s", e)

            # 3b. Define rigid diaphragms (one per story). SemiRigid=False -> rigid.
            for dname in self.diaphragms:
                try:
                    ret = sap.Diaphragm.SetDiaphragm(dname, False)
                    if ret != 0:
                        raise RuntimeError(f"SetDiaphragm returned {ret}")
                    logger.info("ETABS: defined rigid diaphragm %s", dname)
                except Exception as e:
                    logger.warning("ETABS: could not define diaphragm %s: %s",
                                   dname, e)

            # 4. Add nodes
            node_id_to_etabs = {}
            n_nodes_ok = 0
            for nid, n in self.nodes.items():
                try:
                    ret = sap.PointObj.AddCartesian(
                        float(n.x), float(n.y), float(n.z), "")
                    # comtypes returns (point_name, ret_code) for ByRef + return-value calls
                    if isinstance(ret, (tuple, list)):
                        point_name = ret[0] if ret else nid
                        ret_code = ret[-1] if len(ret) > 1 else 0
                    else:
                        point_name, ret_code = nid, ret
                    node_id_to_etabs[nid] = point_name or nid
                    if ret_code == 0:
                        n_nodes_ok += 1
                    else:
                        logger.warning("ETABS: AddCartesian for %s returned %s",
                                       nid, ret_code)
                except Exception as e:
                    logger.warning("ETABS: AddCartesian for %s raised %s", nid, e)
                    node_id_to_etabs[nid] = nid

            logger.info("ETABS: added %d / %d nodes", n_nodes_ok, len(self.nodes))

            # 4b. Restrain all nodes at the base elevation
            n_restraints = 0
            base_tol = 1e-3
            restraint = [True, True, True, True, True, True]  # Ux,Uy,Uz,Rx,Ry,Rz
            for nid, n in self.nodes.items():
                if abs(n.z - self.base_z) < base_tol:
                    try:
                        ret = sap.PointObj.SetRestraint(
                            node_id_to_etabs.get(nid, nid), restraint)
                        if not (isinstance(ret, (tuple, list)) and ret[-1] != 0):
                            n_restraints += 1
                    except Exception as e:
                        logger.debug("ETABS: SetRestraint for %s: %s", nid, e)
            logger.info("ETABS: applied %d base restraints", n_restraints)

            # 5. Add wall panels as Area objects (pass Python lists, not ctypes).
            # Use minimal AddByCoord args, then explicitly SetProperty and SetPier
            # so the section assignment and shear-wall tagging are unambiguous.
            n_walls = 0
            n_walls_fail = 0
            n_section_set = 0
            n_section_fail = 0
            n_piers = 0
            pier_seq = 0
            for wp in self.wall_panels:
                try:
                    n_pts = len(wp.nodes)
                    xs = [float(self.nodes[nid].x) for nid in wp.nodes]
                    ys = [float(self.nodes[nid].y) for nid in wp.nodes]
                    zs = [float(self.nodes[nid].z) for nid in wp.nodes]

                    ret = sap.AreaObj.AddByCoord(n_pts, xs, ys, zs, "")
                    # comtypes returns ByRef args + return code as a tuple.
                    # Locate the area name (a string) and the int return code.
                    area_name = ""
                    ret_code = 0
                    if isinstance(ret, (tuple, list)):
                        for v in ret:
                            if isinstance(v, str) and v:
                                area_name = v
                            elif isinstance(v, int):
                                ret_code = v
                    else:
                        ret_code = ret

                    if ret_code != 0 or not area_name:
                        n_walls_fail += 1
                        if n_walls_fail <= 3:
                            logger.warning(
                                "ETABS: AddByCoord for wall %s (sec=%s) returned %s name=%r",
                                wp.id, wp.section, ret_code, area_name)
                        continue

                    n_walls += 1

                    # Explicitly assign the wall section property (the PropName arg
                    # in AddByCoord is unreliable across ETABS versions).
                    try:
                        ret2 = sap.AreaObj.SetProperty(area_name, wp.section)
                        ret2_code = ret2[-1] if isinstance(ret2, (tuple, list)) else ret2
                        if ret2_code == 0:
                            n_section_set += 1
                        else:
                            n_section_fail += 1
                            if n_section_fail <= 3:
                                logger.warning(
                                    "ETABS: SetProperty(%s, %s) returned %s",
                                    area_name, wp.section, ret2_code)
                    except Exception as e:
                        n_section_fail += 1
                        if n_section_fail <= 3:
                            logger.warning(
                                "ETABS: SetProperty(%s, %s) raised: %s",
                                area_name, wp.section, e)

                    # Tag shear walls with a pier label so ETABS treats them as
                    # shear walls for design and results.
                    if wp.is_shear_wall:
                        pier_seq += 1
                        pier_label = f"P{pier_seq}"
                        try:
                            # Ensure the pier label exists before assignment
                            sap.PierLabel.SetPier(pier_label)
                        except Exception:
                            pass
                        try:
                            ret3 = sap.AreaObj.SetPier(area_name, pier_label)
                            ret3_code = ret3[-1] if isinstance(ret3, (tuple, list)) else ret3
                            if ret3_code == 0:
                                n_piers += 1
                        except Exception as e:
                            if n_piers < 3:
                                logger.debug(
                                    "ETABS: SetPier(%s, %s) raised: %s",
                                    area_name, pier_label, e)
                except Exception as e:
                    n_walls_fail += 1
                    if n_walls_fail <= 3:
                        logger.warning("ETABS: wall panel %s raised: %s", wp.id, e)

            logger.info("ETABS: added %d / %d wall panels (%d failed)",
                        n_walls, len(self.wall_panels), n_walls_fail)
            logger.info("ETABS: assigned sections to %d panels (%d failed)",
                        n_section_set, n_section_fail)
            logger.info("ETABS: tagged %d panels with pier labels (shear walls)",
                        n_piers)

            # 5b. Add floor slabs as Area objects and assign the rigid diaphragm.
            n_slabs = 0
            n_slabs_fail = 0
            for sl in self.slabs:
                try:
                    n_pts = len(sl.nodes)
                    xs = [float(self.nodes[nid].x) for nid in sl.nodes]
                    ys = [float(self.nodes[nid].y) for nid in sl.nodes]
                    zs = [float(self.nodes[nid].z) for nid in sl.nodes]

                    ret = sap.AreaObj.AddByCoord(n_pts, xs, ys, zs, "")
                    area_name = ""
                    ret_code = 0
                    if isinstance(ret, (tuple, list)):
                        for v in ret:
                            if isinstance(v, str) and v:
                                area_name = v
                            elif isinstance(v, int):
                                ret_code = v
                    else:
                        ret_code = ret

                    if ret_code != 0 or not area_name:
                        n_slabs_fail += 1
                        continue
                    n_slabs += 1

                    try:
                        sap.AreaObj.SetProperty(area_name, sl.section)
                    except Exception as e:
                        logger.warning("ETABS: slab SetProperty(%s, %s) raised: %s",
                                       area_name, sl.section, e)

                    if sl.diaphragm:
                        try:
                            sap.AreaObj.SetDiaphragm(area_name, sl.diaphragm)
                        except Exception as e:
                            logger.debug("ETABS: slab SetDiaphragm(%s, %s): %s",
                                         area_name, sl.diaphragm, e)
                except Exception as e:
                    n_slabs_fail += 1
                    if n_slabs_fail <= 3:
                        logger.warning("ETABS: slab %s raised: %s", sl.id, e)

            if self.slabs:
                logger.info("ETABS: added %d / %d floor slabs (%d failed)",
                            n_slabs, len(self.slabs), n_slabs_fail)

            # 5c. Assign each story's rigid diaphragm to ALL joints at that level,
            #     so the shear walls are tied together and share lateral load
            #     (the fix for the previous walls-only model). DiaphragmOption
            #     3 = use a defined diaphragm.
            if self.add_diaphragm and self.slabs:
                story_diaph = {sl.story: sl.diaphragm
                               for sl in self.slabs if sl.diaphragm}
                n_pt_diaph = 0
                for story_idx, dname in story_diaph.items():
                    z_top = self.stories[story_idx]["z_top"]
                    for nid, n in self.nodes.items():
                        if abs(n.z - z_top) >= 1e-3:
                            continue
                        try:
                            pname = node_id_to_etabs.get(nid, nid)
                            ret = sap.PointObj.SetDiaphragm(pname, 3, dname)
                            rc = ret[-1] if isinstance(ret, (tuple, list)) else ret
                            if rc == 0:
                                n_pt_diaph += 1
                        except Exception as e:
                            logger.debug("ETABS: SetDiaphragm joint %s: %s", nid, e)
                logger.info("ETABS: assigned rigid diaphragm to %d joints",
                            n_pt_diaph)

            # 6. Add frame members (facade infill: distributed loads in pattern FACADE; not verified in ETABS)
            n_frames = 0
            n_frames_fail = 0
            if any(fm.loads for fm in self.frame_members):
                ret = sap.LoadPatterns.Add("FACADE", 2, 0.0, True)   # eLoadPatternType 2 = SuperDead
                if (ret[-1] if isinstance(ret, (tuple, list)) else ret) != 0:
                    logger.warning("ETABS: LoadPatterns.Add(FACADE) returned %s", ret)
            for fm in self.frame_members:
                try:
                    n1 = self.nodes[fm.start_node]
                    n2 = self.nodes[fm.end_node]
                    ret = sap.FrameObj.AddByCoord(
                        float(n1.x), float(n1.y), float(n1.z),
                        float(n2.x), float(n2.y), float(n2.z),
                        "", fm.section)
                    ret_code = ret[-1] if isinstance(ret, (tuple, list)) else ret
                    if ret_code == 0 and fm.loads and isinstance(ret, (tuple, list)):
                        for l in fm.loads:   # MyType 1 = force/length, Dir 10 = gravity, relative distances
                            rl = sap.FrameObj.SetLoadDistributed(ret[0], l["pattern"], 1, 10, l["d1"], l["d2"],
                                                                 l["w_kn_m"], l["w_kn_m"], "Global", True, False)
                            if (rl[-1] if isinstance(rl, (tuple, list)) else rl) != 0:
                                logger.warning("ETABS: SetLoadDistributed(%s) returned %s", fm.id, rl)
                    if ret_code == 0:
                        n_frames += 1
                    else:
                        n_frames_fail += 1
                except Exception as e:
                    n_frames_fail += 1
                    if n_frames_fail <= 3:
                        logger.warning("ETABS: frame %s raised: %s", fm.id, e)

            if self.frame_members:
                logger.info("ETABS: added %d / %d frame members",
                            n_frames, len(self.frame_members))

            # 7. Refresh the view so the model actually redraws
            try:
                sap.View.RefreshView(0, False)
            except Exception as e:
                logger.debug("ETABS: RefreshView failed: %s", e)

            # 8. Save
            if save_path:
                ret = sap.File.Save(save_path)
                if ret != 0:
                    logger.warning("ETABS: File.Save returned %s", ret)
                else:
                    logger.info("ETABS: saved to %s", save_path)

            return True

        except Exception as e:
            logger.error("ETABS push failed: %s", e)
            return False

        finally:
            if close_handler:
                handler.disconnect_from_etabs()

    # ------------------------------------------------------------------
    # Export to standalone JSON (for OpenSees / Abaqus / ANSYS / other)
    # ------------------------------------------------------------------

    def export_json(self, path: str):
        """Export the 3D model as a FEM-ready JSON file."""
        model = {
            "metadata": {
                "source": "shear_wall_pipeline",
                "floor_id": self.data.get("floor_id", ""),
                "n_stories": self.n_stories,
                "floor_height_m": self.floor_h,
                "concrete_fc_mpa": self.fc,
                "wall_mode": self.wall_mode,
                "frame_angle_deg": self.frame_angle_deg,
                "columns": {"grid": self.column_grid, "source": self.column_source,
                            "pier_columns": self.pier_columns, "sizing": self.column_sizing,
                            "load_kpa": self.column_load_kpa},
                "concrete": self.concrete_model,
                "floor_loads": {"slab_thickness_m": self.slab_thickness_m, "sdl_kpa": self.sdl_kpa,
                                "live_kpa": self.live_kpa, "psi2": 0.3},
                "sw_max_thickness_m": self.sw_max_t,
                "n_sw_panels_capped": self.n_sw_capped,
                "overlapping_walls": dict(merged=self.merge_overlapping_walls, **self.wall_merge_stats),
                "slab_outline": self.slab_outline,
                "footprint": getattr(self, "footprint_info", None),
                "facade_walls": dict(mode=self.facade_walls,
                                     material=("masonry" if self.facade_walls == "infill" else self.facade_material),
                                     masonry_unit_weight_kn_m3=self.masonry_gamma,
                                     **(getattr(self, "facade_info", None) or {})),
            },
            "stories": self.stories,
            "materials": [{
                "name": "CONC",
                "type": "concrete",
                "fc_mpa": self.fc,
                "E_mpa": self.conc_E,
                "poisson": 0.2,
                "thermal_coeff": self.conc_alpha,
                "unit_weight_kn_m3": 25.0,
            }] + ([{
                "name": "MASONRY",
                "type": "masonry",
                "E_mpa": self.masonry_e,
                "poisson": 0.15,
                "thermal_coeff": 0.000006,
                "unit_weight_kn_m3": self.masonry_gamma,
            }] if any(s.material == "MASONRY" for s in self.wall_sections.values()) else []),
            "wall_sections": [s.to_dict() for s in self.wall_sections.values()],
            "beam_sections": [b.to_dict() for b in self.beam_sections.values()],
            "column_sections": [c.to_dict() for c in self.column_sections.values()],
            "slab_sections": [s.to_dict() for s in self.slab_sections.values()],
            "diaphragms": list(self.diaphragms),
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "wall_panels": [wp.to_dict() for wp in self.wall_panels],
            "slabs": [sl.to_dict() for sl in self.slabs],
            "frame_members": [fm.to_dict() for fm in self.frame_members],
            "summary": {
                "n_nodes": len(self.nodes),
                "n_wall_panels": len(self.wall_panels),
                "n_shear_walls": sum(1 for wp in self.wall_panels
                                     if wp.is_shear_wall),
                "n_frame_members": len(self.frame_members),
                "n_beams": sum(1 for fm in self.frame_members
                               if fm.member_type == "beam"),
                "n_columns": sum(1 for fm in self.frame_members
                                 if fm.member_type == "column"),
                "n_slabs": len(self.slabs),
                "n_diaphragms": len(self.diaphragms),
            },
        }

        with open(path, "w") as f:
            json.dump(model, f, indent=2)
        logger.info("Exported FEM model to %s", path)

    # ------------------------------------------------------------------
    # Export to Structure schema (compatible with existing ETABS handler)
    # ------------------------------------------------------------------

    def to_structure_dict(self) -> dict:
        """
        Convert to the Structure schema format used by the existing
        app.schemas.structure / builder.py / etabs_handler.py.

        Returns a dict compatible with Structure.model_dump().
        """
        nodes_list = []
        for n in self.nodes.values():
            nodes_list.append({
                "id": n.id, "x": n.x, "y": n.y, "z": n.z,
            })

        members_list = []
        # Wall panels as "members" with 4 nodes (for the existing handler,
        # we represent each wall panel as 4 frame edges)
        for wp in self.wall_panels:
            if len(wp.nodes) >= 4:
                for i in range(4):
                    j = (i + 1) % 4
                    members_list.append({
                        "id": f"{wp.id}_e{i}",
                        "start_node": wp.nodes[i],
                        "end_node": wp.nodes[j],
                        "section": wp.section,
                        "type": "wall_edge",
                    })

        for fm in self.frame_members:
            members_list.append({
                "id": fm.id,
                "start_node": fm.start_node,
                "end_node": fm.end_node,
                "section": fm.section,
                "type": fm.member_type,
            })

        return {
            "units": "kN_m",
            "nodes": nodes_list,
            "members": members_list,
        }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def print_summary(self):
        n_sw = sum(1 for wp in self.wall_panels if wp.is_shear_wall)
        n_nw = len(self.wall_panels) - n_sw

        print(f"\n{'='*60}")
        print(f"  STAGE 5 - ETABS EXPORT SUMMARY")
        print(f"{'='*60}")
        print(f"  Stories:        {self.n_stories} x {self.floor_h:.1f}m "
              f"= {self.n_stories * self.floor_h:.1f}m total")
        n_beams = sum(1 for fm in self.frame_members if fm.member_type == "beam")
        print(f"  Nodes:          {len(self.nodes)}")
        print(f"  Wall mode:      {self.wall_mode}")
        print(f"  Wall panels:    {len(self.wall_panels)} "
              f"({n_sw} shear wall, {n_nw} non-structural)")
        n_cols = sum(1 for fm in self.frame_members if fm.member_type == "column")
        print(f"  Beams:          {n_beams}  (mode='{self.beam_mode}')")
        print(f"  Columns:        {n_cols}  (short-pier + boundary + corner)")
        print(f"  Slabs:          {len(self.slabs)}")
        print(f"  Diaphragms:     {len(self.diaphragms)} "
              f"({'rigid' if self.add_diaphragm else 'none'})")
        print(f"  Frame members:  {len(self.frame_members)}")
        print(f"  Wall sections:  {len(self.wall_sections)}")
        for sec in self.wall_sections.values():
            tag = "SW" if sec.is_shear_wall else "GW, gravity only" if sec.role == "gravity" else "W"
            n = sum(1 for wp in self.wall_panels if wp.section == sec.name)
            print(f"    {sec.name:10s}  t={sec.thickness_m*1000:.0f}mm  "
                  f"[{tag}]  {n} panels")
        for bsec in self.beam_sections.values():
            n = sum(1 for fm in self.frame_members if fm.section == bsec.name)
            print(f"    {bsec.name:10s}  {bsec.depth_m*1000:.0f}x"
                  f"{bsec.width_m*1000:.0f}mm  [beam]  {n} members")
        for ssec in self.slab_sections.values():
            n = sum(1 for sl in self.slabs if sl.section == ssec.name)
            print(f"    {ssec.name:10s}  t={ssec.thickness_m*1000:.0f}mm  "
                  f"[slab]  {n} panels")
        print(f"{'='*60}")


# ======================================================================
# CLI entry point
# ======================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 5: Export enriched floor plan to ETABS / FEM JSON")
    parser.add_argument("-i", "--input", required=True,
                        help="Enriched floor JSON (Stage 4 output)")
    parser.add_argument("-o", "--output", default="model_fem.json",
                        help="Output FEM JSON path")
    parser.add_argument("--stories", type=int, default=1,
                        help="Number of stories to extrude")
    parser.add_argument("--floor-height", type=float, default=3.0,
                        help="Floor-to-floor height in meters")
    parser.add_argument("--concrete", choices=["ec2", "aci"], default="ec2",
                        help="ec2: EN 1992-1-1 Ecm (33 GPa for C30/37), alpha 1e-5 (default); "
                             "aci: E = 4700 sqrt(fc), alpha 5.5e-6 as in the submitted models")
    parser.add_argument("--sw-max-thickness", type=float, default=0.25,
                        help="Upper limit of the shear-wall structural thickness in m (default 0.25; the drawn "
                             "thickness includes insulation). 0: drawn thickness, as in the submitted models")
    parser.add_argument("--fc", type=float, default=30.0,
                        help="Concrete strength in MPa")
    parser.add_argument("--walls", default="structural",
                        choices=["structural", "all"],
                        help="Which walls to model: 'structural' = predicted "
                             "shear-wall piers only (default); 'all' = every "
                             "architectural wall (legacy)")
    parser.add_argument("--no-beams", action="store_true",
                        help="Skip floor beam generation")
    parser.add_argument("--no-slabs", action="store_true",
                        help="Skip floor slab generation")
    parser.add_argument("--no-diaphragm", action="store_true",
                        help="Skip rigid diaphragm assignment")
    parser.add_argument("--beam-mode", default="perimeter_sw",
                        choices=["perimeter", "perimeter_sw", "all_walls"],
                        help="Which wall tops get a beam (default: perimeter_sw)")
    parser.add_argument("--beam-width", type=float, default=0.30,
                        help="Beam width in meters")
    parser.add_argument("--beam-depth", type=float, default=0.50,
                        help="Beam depth in meters")
    parser.add_argument("--slab-thickness", type=float, default=0.20,
                        help="Floor slab thickness in meters (default 0.20; submitted models 0.15)")
    parser.add_argument("--sdl", type=float, default=3.0,
                        help="Superimposed dead load on the slab, finishes and partitions (kPa; default 3.0, "
                             "submitted models 1.5). Written to the model for the solver check")
    parser.add_argument("--live", type=float, default=2.0,
                        help="Imposed floor load (kPa; default 2.0, EN 1991-1-1 category A)")
    parser.add_argument("--no-columns", action="store_true",
                        help="Skip column generation (wall-only model)")
    parser.add_argument("--max-pier-len", type=float, default=3.0,
                        help="Split shear-wall piers longer than this (m) into "
                             "sub-piers with columns at the joints")
    parser.add_argument("--col-max-len", type=float, default=1.2,
                        help="Shear-wall piers shorter than this (m) become columns")
    parser.add_argument("--col-size", type=float, default=0.40,
                        help="Square column size in meters")
    parser.add_argument("--no-boundary-columns", action="store_true",
                        help="Do not add boundary columns at shear-wall pier ends")
    parser.add_argument("--column-mode", default="grid",
                        choices=["grid", "corner"],
                        help="Column placement: 'grid' = structural grid + span "
                             "rules / GNN points (default); 'corner' = legacy "
                             "footprint corners")
    parser.add_argument("--max-span", type=float, default=6.0,
                        help="Max slab/beam span (m) before intermediate "
                             "columns are inserted")
    parser.add_argument("--column-grid", default="coarse", choices=["coarse", "dense"],
                        help="Structural-grid preset for column candidates: 'coarse' = axes backed by "
                             ">= 2 m of wall and >= 3 m apart (default); 'dense' = published (1.5 m / 1.8 m)")
    parser.add_argument("--column-source", default="hybrid", choices=["hybrid", "rules"],
                        help="'hybrid' = GNN column predictions choose among the grid candidates "
                             "(default); 'rules' = rule engine only, GNN columns ignored")
    parser.add_argument("--pier-columns", default="ec8", choices=["ec8", "legacy"],
                        help="'ec8' = piers with l/t <= 4 become columns, no pier-end columns (default); "
                             "'legacy' = piers < --col-max-len become columns, boundary columns at pier ends")
    parser.add_argument("--column-sizing", default="tributary", choices=["tributary", "legacy"],
                        help="'tributary' = every column sized from the area it carries in the exported "
                             "model (default); 'legacy' = axis-spacing rule for grid columns, --col-size for others")
    parser.add_argument("--column-load", type=float, default=16.0,
                        help="Floor load per storey for column sizing (kPa; default 16 = 1.35(25 t + SDL) + 1.5 live "
                             "at the default loads, plus about 2 kPa for beams and walls; submitted models 12)")
    parser.add_argument("--gnn-snap", type=float, default=1.0,
                        help="Largest distance (m) from a GNN prediction to the grid candidate it selects")
    parser.add_argument("--slab-cover", type=float, default=4.5,
                        help="Coarse grid: add columns until no slab point is farther than this (m) from a column "
                             "or shear wall (default 4.5 = the slab_span warning level; 0 = off, as submitted)")
    parser.add_argument("--slab-outline", default="footprint", choices=["footprint", "hull"],
                        help="'footprint' = building outline traced from the walls (default); "
                             "'hull' = convex hull of the wall end points (published)")
    parser.add_argument("--footprint-close", type=float, default=3.0,
                        help="Half-width (m) of the gaps and notches bridged when tracing the footprint "
                             "(default 3.0 = half the 6 m maximum slab span)")
    parser.add_argument("--facade-walls", default="infill", choices=["infill", "gravity", "drop"],
                        help="'infill' = non-shear walls on the slab outline are non-structural masonry infill, "
                             "applied as line loads on the ring beam (default); 'gravity' = kept as gravity-only "
                             "wall panels under the ring beam; 'drop' = no facade walls and no facade load (published)")
    parser.add_argument("--facade-material", default="masonry", choices=["masonry", "rc"],
                        help="Material of the panels for --facade-walls gravity: 'masonry' (default; not counted as "
                             "RC concrete) or 'rc' concrete walls")
    parser.add_argument("--masonry-E", type=float, default=3000.0,
                        help="Masonry modulus (MPa) for --facade-material masonry (EN 1996-1-1: E = 1000 fk)")
    parser.add_argument("--masonry-weight", type=float, default=12.0,
                        help="Masonry unit weight (kN/m3) of the facade (infill loads, masonry panels)")
    parser.add_argument("--published-columns", action="store_true",
                        help="Reproduce the published column system: --column-grid dense "
                             "--pier-columns legacy --column-sizing legacy (the published model also needs "
                             "--slab-outline hull --facade-walls drop)")
    parser.add_argument("--keep-overlapping-beams", action="store_true",
                        help="Keep overlapping collinear beams as exported in the submitted version "
                             "(default: merge them into one chain of non-overlapping beams)")
    parser.add_argument("--keep-overlapping-walls", action="store_true",
                        help="Keep shear-wall piers that overlap on (almost) one line as separate panels, as in "
                             "the submitted version (default: merge them into one pier)")
    parser.add_argument("--no-connect", action="store_true",
                        help="Skip the joint-connectivity step (etabs/connect.py); "
                             "reproduces the exporter used before October 2026")
    parser.add_argument("--max-beam-run", type=float, default=None,
                        help="Longest unsupported beam run (m) before a gravity post is "
                             "inserted (default: --max-span; 0 disables)")
    parser.add_argument("--no-principal-frame", action="store_true",
                        help="Build in the drawing axes and project every pier onto x or y; "
                             "reproduces the exporter used before the orientation fix")
    parser.add_argument("--push-etabs", action="store_true",
                        help="Push to live ETABS instance")
    parser.add_argument("--etabs-save", default=None,
                        help="Path to save ETABS .edb file")
    parser.add_argument("--etabs-path", default=None,
                        help=r"Full path to ETABS.exe (e.g. 'C:\Program Files\Computers and Structures\ETABS 23\ETABS.exe'). "
                             "Use this when multiple ETABS versions are installed.")
    parser.add_argument("--attach-etabs", action="store_true",
                        help="Attach to a running ETABS instance instead of starting a new one")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(message)s")

    if args.published_columns:
        args.column_grid, args.pier_columns, args.column_sizing = "dense", "legacy", "legacy"

    with open(args.input) as f:
        enriched = json.load(f)

    exporter = ETABSExporter(
        enriched,
        n_stories=args.stories,
        floor_height_m=args.floor_height,
        concrete_fc_mpa=args.fc,
        concrete_model=args.concrete,
        sw_max_thickness_m=args.sw_max_thickness,
        add_beams=not args.no_beams,
        add_slabs=not args.no_slabs,
        add_diaphragm=not args.no_diaphragm,
        beam_mode=args.beam_mode,
        beam_width_m=args.beam_width,
        beam_depth_m=args.beam_depth,
        slab_thickness_m=args.slab_thickness,
        sdl_kpa=args.sdl,
        live_kpa=args.live,
        wall_mode=args.walls,
        add_columns=not args.no_columns,
        max_pier_len_m=args.max_pier_len,
        col_max_len_m=args.col_max_len,
        col_size_m=args.col_size,
        boundary_columns=not args.no_boundary_columns,
        column_mode=args.column_mode,
        max_span_m=args.max_span,
        connect_joints=not args.no_connect,
        merge_overlapping_beams=not args.keep_overlapping_beams,
        merge_overlapping_walls=not args.keep_overlapping_walls,
        max_beam_run_m=args.max_beam_run,
        principal_frame=not args.no_principal_frame,
        column_grid=args.column_grid,
        column_source=args.column_source,
        pier_columns=args.pier_columns,
        column_sizing=args.column_sizing,
        column_load_kpa=args.column_load,
        gnn_snap_m=args.gnn_snap,
        slab_cover_m=args.slab_cover,
        slab_outline=args.slab_outline,
        footprint_close_m=args.footprint_close,
        facade_walls=args.facade_walls,
        facade_material=args.facade_material,
        masonry_e_mpa=args.masonry_E,
        masonry_unit_weight_kn_m3=args.masonry_weight,
    )
    exporter.build_model()
    exporter.print_summary()
    exporter.export_json(args.output)
    if exporter.connect_stats:
        with open(os.path.splitext(args.output)[0] + ".connect.json", "w") as f:
            json.dump(exporter.connect_stats, f, indent=1)

    if args.push_etabs:
        exporter.push_to_etabs(
            save_path=args.etabs_save,
            program_path=args.etabs_path,
            attach=args.attach_etabs,
        )


if __name__ == "__main__":
    main()
