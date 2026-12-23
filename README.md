# Plan-to-FEM

Automated generation of finite element models from architectural floor plans,
using a multi-task graph neural network with engineering-rule validation.

Code and data of the paper by C. Papapostolou and N. D. Lagaros, submitted to *Machine Learning for Computational Science
and Engineering* (Springer). The version of this repository described below is the one of the revised manuscript.

## What it does

A single raster floor-plan image is converted into a
three-dimensional finite element model through five stages, each of which
writes one inspectable artefact:

| Stage | Input | Output |
|---|---|---|
| 1. Segmentation | raster plan | binary wall mask |
| 2. Vectorisation | wall mask, drawing scale | wall rectangles in metres |
| 3. Graph construction | rectangles | typed Edge-PSW-DW graph + structural grid |
| 4. Enrichment | graph | shear-wall ratios on edges, columns on nodes |
| 5. Export | enriched layout | finite element model (JSON) |

A six-check heuristic module then scores the exported model for structural
coherence: lateral-line count, stiffness eccentricity, beam support, slab span,
column continuity (column lines grouped within 0.01 m) and orphan nodes.
The report also classifies the lateral system torsionally, without scoring it (`torsion`): the
torsional radius r of the storey-1 shear walls against the radius of gyration l_s of the slab
(EN 1998-1 4.2.3.2(6)). A layout with r < l_s is torsionally flexible (EN 1998-1 5.2.2.1(6)), which
calls for the lower behaviour factor of EN 1998-1 5.2.2.2; the pipeline does not change the layout for it.

**The pipeline automates model generation, not structural design.** A coherence
score of 1.0 means the six heuristic checks passed; it is not a statement of
structural safety or adequacy, and it does not reduce the need for engineer
review.

### Independent solver check

`tools/opensees_check.py` rebuilds an exported model in OpenSeesPy and runs
gravity, modal and equivalent-lateral-force analyses; it reports floating
members (no element path to the base), deflections, periods, wall shear shares,
torsion ratios and the equilibrium error. `tools/opensees_batch.py` runs it over
a directory of models. This is a linear plausibility check, not a code-compliant
design.

### Drawing scale

Stage 2 takes the drawing scale from the user (`--scale`, m/px; for a sheet at 1:50 rendered at 63.5 dpi,
0.020). A supplied scale is used as is; Stage 2 only warns when it gives a median wall thickness outside
0.10–0.50 m. Without it, Stage 2 assumes 10 mm/px and corrects the scale from the
length-weighted median wall thickness (0.20 m target, ±50% deadband), with a warning. That estimate suits
drawings at about 10 mm/px whose walls are close to 0.20 m. On ten real project drawings at 20 mm/px it stayed at the
10 mm/px prior, half the true scale, because the traced thickness fell inside the deadband. Always supply the scale if
you know it. `--calibrate` runs the correction even when a scale is given (the published behaviour, where `--scale` was only
the starting value). The output records `scale_calibrated`.

### Joint connectivity and orientation

- `etabs/connect.py` merges member ends onto shared joints so that every member
  has a load path; it is on by default (`--no-connect` disables it). A beam
  end snapped onto a wall divides the wall at that point, except within
  0.30 m of the wall's end, where it goes to the end, so no sliver panels
  are cut. Gravity-post requests within the 5 mm joint tolerance of each
  other are placed as one column line.
- Stages 2 and 4, the exporter and the coherence checks work in the principal
  frame of the wall layout, so plans drawn rotated on the sheet keep their wall
  directions; `--no-principal-frame` restores drawing-axis processing. For
  drawings within 5 degrees of the axes the step is inactive.

### Shear-wall selection

Stage 4 selects shear walls by engineering rules; the GNN score only admits additional candidate walls. By default
(`--sw-selection budget`):

- Walls drawn thinner than 0.125 m (`--sw-partition-max-t`) are partitions and never shear walls. The exception is the
  last resort, when one side of the plan has no other wall in a direction.
- Per direction, shear walls are added only up to a wall area of 1% of the plan area (`--sw-target-ratio`), counted at
  the structural thickness (at most 0.25 m).
- A pier no longer than four times its thickness is a column (EN 1998-1 5.1.2; the exporter models it as one) and is
  never a shear wall.
- The first two walls in each direction are one on each side of the plan centre, at least 0.5 m apart (two distinct
  lateral lines). They are the pair with the largest torsional stiffness among the pairs that keep the stiffness
  eccentricity within 10%. If no such pair exists among the long or high-scoring walls, the search widens to all walls of
  at least 1.5 m, then to partitions, then to walls of 1.0–1.5 m; failing that, it takes two lines on one side of the
  centre.
- The two first walls count against the budget. If they alone exceed it, both are shortened by the same factor (which
  keeps their stiffness ratio, and so the eccentricity they were chosen for), each to at least 1.5 m and longer than
  4 b_w, measured from the wall's end at the building corner. The rest of such a wall is an ordinary wall (facade
  infill on the outline). Stage 4 records the kept stretch as `sw_extent` on the wall rectangle, and the exporter
  splits the rectangle there. `--sw-no-anchor-cap` keeps them at full length.
- Further walls are added longest first, skipping any that would push the eccentricity above 10%.
- Balancing walls on the weak side may exceed the budget by 30%, or reach twice the budget while the eccentricity is
  above 20%.
- The selector always reports r / l_s (`sw_selection.r_over_ls`). `--sw-torsion-check` adds piers while
  r < l_s, up to `--sw-torsion-overshoot` times the budget (default 2). It is off by default: on the MSD
  plans it reached r >= l_s on few of the flexible layouts.

`--sw-selection legacy` reproduces the submitted selector: 2% of the bounding-box area, checked only before each pick,
with stability and balancing walls added on top. On the ten evaluation plans it gave 1.8–4.8% wall area per direction.

### Column system

Columns are placed on a coarse structural grid: axes come only from wall clusters backed by at least
2 m of wall and at least 3 m apart, and virtual axes keep every span at or below 6 m. The GNN's column
predictions choose which unsupported grid intersections receive a column, and a span rule fills any
remaining gap along an axis. A slab-coverage rule then adds columns, at the nearest free grid
intersection, until no slab point is farther than 4.5 m from a column or shear wall (`--slab-cover`;
0 turns it off). It closes large bays that only non-structural partitions cross. A shear-wall pier becomes a column only if its length is at most four times its
thickness (EN 1998-1 5.1.2); there are no extra columns at pier ends. After the joint-connectivity
step every column, posts included, is sized from the floor area it actually carries. Each column in
`model_fem.json` records the rule that placed it (`source`) and its tributary area (`trib_area_m2`).

`--published-columns` reproduces the column system of the submitted manuscript (dense grid, boundary
columns at pier ends, axis-spacing sizing). `--column-source rules` ignores the GNN columns.

### Slab and facade

The slab follows the building footprint traced from the walls: gaps and notches narrower than 6 m are
bridged, wider re-entrant corners and gaps between blocks are not slab, and enclosed courtyards stay
slab. The ring beam runs along this outline (`--slab-outline hull` restores the published convex hull).

Non-shear walls that lie on the slab outline are treated as the facade. By default they are
non-structural masonry infill (`--facade-walls infill`): they are not model elements, and each storey's
facade weight is a line load (load pattern `FACADE`, 12 kN/m³ × wall thickness × clear storey height) on
the ring beam of the floor it stands on, only where the wall exists. The loads are written per beam
(`frame_members[].loads`), enter the tributary column sizing, and are applied in the OpenSees check. `--facade-walls gravity` instead keeps the facade as gravity-only
wall panels under the ring beam (`--facade-material masonry|rc`), and `--facade-walls drop` ignores it.
Beams that lie on one line and overlap (a slab-outline ring edge, a wall-top tie beam and a grid beam with
different end joints) are rebuilt as one chain of non-overlapping beams that share all their joints. The
submitted models carried such duplicates (on the ten evaluation plans, 96 overlapping pairs and 208 m of
doubled beam in 8 of 10 models); `--keep-overlapping-beams` keeps them. Beams count as one line when both ends of one
lie within 3 cm of the other's line (at most 5 degrees apart); the layouts can carry one beam line twice, 1–2 cm apart.

The layouts can also carry the same wall twice: two wall rectangles a few millimetres to centimetres apart on almost
the same line (12% of the MSD plans have overlapping shear-wall rectangles). Shear-wall piers that are copies of one
wall (at most 5 degrees apart, each within half the wall thickness of the other's line, overlapping by more than 1 cm)
are merged into one pier spanning both; otherwise the overlap carried two panels (double concrete and stiffness) whose
meshes crossed without shared joints. `--keep-overlapping-walls` keeps them.

Concrete is C30/37 to EN 1992-1-1 (Ecm = 33,000 MPa from Table 3.1, α = 1.0e-5/K, 25 kN/m³). The submitted
models used the ACI expression E = 4700√fc = 25,743 MPa and α = 5.5e-6 (`--concrete aci`).

Floor loads follow Greek residential practice: a 0.20 m slab (`--slab-thickness`), 3.0 kPa of finishes and
partitions (`--sdl`) and 2.0 kPa live load (`--live`, EN 1991-1-1 category A); the seismic mass is G + 0.3Q. The
submitted models used a 0.15 m slab and 1.5 kPa. The loads are written to the model
(`metadata.floor_loads`) and the OpenSees check reads them from there. Columns are sized for 16 kPa per storey
(`--column-load`; the submitted models used 12).

Shear walls are modelled at most 0.25 m thick (`--sw-max-thickness`, default 0.25). The drawn thickness of an
external wall includes insulation and finishes (0.3–0.5 m on many drawings). It is still used to select walls,
for pier and column geometry, and for the weight of non-structural walls, but the structural section of a shear
wall is capped. `--sw-max-thickness 0` uses the drawn thickness, as the submitted models did.

The published model is Stage 4 with `--sw-selection legacy`, then the exporter with `--published-columns
--slab-outline hull --facade-walls drop --keep-overlapping-beams --keep-overlapping-walls --concrete aci
--sw-max-thickness 0 --slab-thickness 0.15 --sdl 1.5 --column-load 12`.

The folder `etabs/` keeps its historical name: it holds the exporter, the joint-connectivity step and the coherence
checks. The optional push to the commercial program ETABS (`etabs_handler.py`, `push_to_etabs`) is not used for the paper
and was not tested for this version; every result comes from the exported JSON model solved in OpenSees.

### OpenSees check

`tools/opensees_check.py` solves the exported model independently (gravity and modal analysis). In
this revision it merges joints within 5 mm across bin boundaries, gives columns with a small plan
offset the vertical-member transformation, and collapses wall panels shorter than 2 cm (and chains of
them) onto one joint line instead of meshing them. Facade infill loads act on the beams in the gravity
case and in the seismic mass; gravity facade panels, if used, are modelled as storey-high axial struts.
On the 4,572 published MSD models these corrections leave the coherence scores identical and the
deflection and period statistics (median, 95th percentile, maximum) unchanged.

Options of `analyse()` for the sensitivity studies (all off by default, which reproduces the published check):
`conform` splits members at every joint they pass through (within 3 mm), gives a wall a mesh node under every
frame end on its edge and a shared mesh line where another wall ends on it or crosses it (corners drawn with each wall
running past the other), counts the self-weight of joints at exactly mid-storey half to each floor in the seismic mass
(the published check counts them in both floors: 3–9% too much seismic weight at the 0.75 m mesh), and keeps these joint lines and split
points down to 4.9 mm from a wall or member end, just below the 5 mm joint merge; `audit_mesh` counts joints lying
inside element edges; with beam subdivision, `max_cantilever_tip_mm` reports the deflection of beam ends with no
column or wall under them, relative to the last support;
`beam_sub` subdivides beams and reads the mid-span deflection at the nodes instead of 5wL⁴/384EI; `e_mpa`
overrides the concrete modulus (EC2 Ecm = 33,000 MPa for C30/37); `crack` scales flexural and torsional
stiffness (EN 1998-1 4.3.1(7): 0.5); `acc_ecc` adds the accidental eccentricity torque (EN 1998-1 4.3.2:
0.05); `spandrel_h` deepens beams that span an opening between collinear wall piers; `target_el` is the
shell size (0.75 m).

### Training Stage 1

`stages/stage_1/train_stage1.py` trains the Stage-1 wall segmenter on the official CubiCasa5K splits
and scores any checkpoint under the protocols of the paper. See `stages/stage_1/RETRAIN.md`.

### Outputs behind the paper

`release/experiments/` holds the scripts and machine-readable outputs of the revised paper; its README maps every table
to the output file and the script. `release/submitted_version/` keeps the outputs and scripts of the first submission.

## Layout

```
stages/        the five pipeline stages
models/        GraphSAGE-Frame multi-task network
etabs/         FE export, joint connectivity, coherence checks (historical name)
train/         training scripts, grouped cross-validation, synthetic plan generator
tools/         MSD conversion and the large-scale validation sweep
finetune_stage1/  an early experiment: fine-tuning a segmenter to predict shear walls; not used by the pipeline
release/       data splits, outputs and scripts behind the paper, checksums
```

## Getting started

```bash
python -m venv venv
venv/Scripts/activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements-lock.txt
```

`requirements-lock.txt` pins the pipeline's environment. The solver check also needs `openseespy==3.8.0.0`, and the
cross-validation baselines need `scikit-learn==1.9.1`. `release/experiments/environment.txt` lists the full environment of
the experiments in the revised paper; the main packages (PyTorch, NumPy, SciPy, OpenCV, segmentation-models-pytorch,
albumentations) are the same versions. `requirements.txt` is the same list without Matplotlib, comtypes
and their dependencies.

Running one plan end to end:

```bash
python stages/stage_1/stage_1.py -i plan.png -o mask.png
python stages/stage_2/stage_2.py -i mask.png -o floor.json --scale 0.02   # drawing scale in m/px
python stages/stage_2/consolidate.py -i floor.json -o consolidated.json
python stages/stage_4/stage_4.py -i consolidated.json -o enriched.json
python etabs/export.py -i enriched.json -o model_fem.json --stories 3 --floor-height 3.0
python etabs/sanity.py -i model_fem.json -o sanity_report.json
```

The large-scale sweep, parallel across plans:

```bash
python tools/run_msd_validation.py --msd-dir <path>/struct_in --jobs 8 --no-vis
```

## Checkpoints

| File | Size | Where |
|---|---|---|
| `stages/stage_1/stage1_cc5k_mitb4_mo_s0.pth` | 257 MB | Zenodo record, CC BY-NC-SA 4.0; **the deployed Stage-1 network** |
| `train/gnn_multi1.pt` | 84 KB | this repository; **the deployed graph network** |
| `train/gnn_multi.pt`, `train/gnn_ep4.pt` | 84 and 77 KB | this repository; earlier versions |

The Stage-1 checkpoint is over GitHub's file limit. Download it from https://doi.org/10.5281/zenodo.23209324 and put it at
the path above, or point `PLAN2FEM_S1_WEIGHTS` to it. It was trained with `stages/stage_1/train_stage1.py` on CubiCasa5K
and has the licence of that dataset, CC BY-NC-SA 4.0 (non-commercial); [`stages/stage_1/RETRAIN.md`](stages/stage_1/RETRAIN.md) gives the
recipe and the test scores. `release/checkpoints/checksums.json` lists the SHA-256 of every checkpoint, the one of the first submission
included.

## Data

No third-party dataset is redistributed. CubiCasa5K and Modified Swiss Dwellings are publicly available under their own
licences; StructGAN is available from its authors. `release/splits/` gives the identifiers of every drawing used. The ten
real project drawings are not redistributed. See [`release/DATA_AVAILABILITY.md`](release/DATA_AVAILABILITY.md).

## Citation

See `CITATION.cff`. The repository is archived on Zenodo: https://doi.org/10.5281/zenodo.23209324 (all versions).

## Licence

MIT, for the code, the graph-network weights and the derived results. The Stage-1 checkpoint on Zenodo is under
CC BY-NC-SA 4.0 (non-commercial), the licence of CubiCasa5K, on which it was trained. Third-party datasets are not
covered — see `LICENSE`.
