# Experiments of the revised paper

Scripts and outputs behind the tables and numbers of the revised manuscript and its Online Resource 1 (tables S1–S15).
The first submission's outputs are in [`../submitted_version`](../submitted_version).

## Where each result is

| In the paper | Output | Script |
|---|---|---|
| Table 3 | `ws_e/cc5k_full/table3.json` | `ws_e/cc5k_full/table3.py` |
| Table 6, Section 8.1, Table S6 | `stage1_retrain/mo_s0/` (deployed checkpoint), `stage1_retrain/published_ckpt/eval_mo_label/` (checkpoint of the first submission), `stage1_retrain/s0/` (first retrain, walls drawn through openings; not deployed) | `stages/stage_1/train_stage1.py` |
| Section 8.1, openings per checkpoint | `openings_by_checkpoint.md` | `count_openings.py` |
| Table 7, Section 8.2 | `ws_d/wsd_results.md`, `wsd_results.json` | `train/wsd_data.py`, `wsd_cv.py`, `wsd_report.py` |
| Table 8, Section 8.3, Fig. 3 (row 7876) | `ws_b/msd_full_true_published_final.csv`, `msd_full_true_new_final.csv` (one row per plan), `true_scale_metrics_final.txt`, `compare_final.txt`; `ws_e/m4/m4_summary_gtmo.md`; `ws_e/torsion/TORSION_CLASSIFICATION_final.md`; `p01_p10/pipeline_summary_scaled_gtmo.csv` | `ws_b/ws_b_msd.py`, `true_metrics.py`, `compare_msd.py`; `ws_e/m4/`; `ws_e/torsion/`; `p01_p10/run_pipeline.py` |
| Table S4 | `ws_b/COLUMNS_BY_RULE.md` | `ws_b/columns_by_rule.py` |
| Table S7 | `ws_e/m4/m4_summary_gtmo.md`, `m4_corpus.csv`, `p10_gtmo.json` | `ws_e/m4/m4_corpus.py`, `m4_p10.py`, `m4_summary.py` |
| Table 9, Section 8.4.1 | `ws_c/sg_summary.md`, `sg_records.csv`, `chance_precision.json` | `ws_c/structgan_compare.py`, `sg_summary.py`, `sg_chance.py` |
| Table 10, Plan-to-FEM column | `eval10/runs/true_h33/`, `eval10/runs/true/` | `eval10/houseA_h33.py`, `run_eval10.py` |
| Table S8, Section 8.4.3, Fig. 4 | `eval10/engineer/compare.json`, `pooled_mo.txt` | `eval10/engineer/compare.py`, `pooled.py` |
| Table S9, Section 8.5 (segmentation error) | `ws_e/cc5k_full/CC5K_FULL_RESULTS.md`, `records.csv` | `ws_e/cc5k_full/masks_gpu.py`, `cc5k_full.py`, `summary.py` |
| Table S10, Section 8.5 (drawing quality) | `ws_e/degrade/degrade_summary_mo_gtmo.md`, `.csv`, `angle_eval.csv` | `ws_e/degrade/degrade_sweep.py`, `rescore_gtmo.py`, `degrade_summary.py`, `angle_eval.py` |
| Section 8.5 (layout spread) | `ws_e/degrade/stab/STABILISATION_MO.md` | `ws_e/degrade/stab/` |
| Section 8.5 (real drawings) | `eval10/table_mo.txt`, `eval10/runs/` | `eval10/run_eval10.py`, `table.py` |
| Table S1, Section 8.6 (scale estimation) | `ws_e/cc5k_mo_scale_summary_295.md`, `ws_e/msd_scale.csv`, `eval10/runs/estimated/` | `ws_e/cc5k_scale.py`, `cc5k_s1masks_gpu.py`, `cc5k_scale_summary.py`, `msd_scale.py` |
| Tables 11, S11 | `ws_e/scale_summary.md`, `ws_e/scale/` | `ws_e/scale_sens.py`, `thickness_summary.py` |
| Table S12 | `ws_e/thick_summary.md`, `ws_e/thick/` | `ws_e/thickness_sens.py`, `thickness_summary.py` |
| Tables 12, S14, Section 8.7 | `ws_f/fe_items_eval10_summary.md`, `ws_f/fe_items_eval10/` | `ws_f/export_eval10_models.py`, `fe_items.py`, `fe_items_summary.py` |
| Table S13 | `ws_f/fe_items_summary.md`, `ws_f/fe_items/` | `ws_f/fe_items.py`, `fe_items_summary.py` |
| Table S15, Section 8.8 | `ws_e/m21/summary.md`, `times.csv` | `ws_e/m21/time_pipeline.py`, `summary.py` |
| Table S2 | `ws_e/psw_thr/PSW_SWEEP.md`, `psw_sweep.csv` | `ws_e/psw_thr/psw_sweep.py` |

Tables 1, 2, 4, 5, S3 and S5 describe the method and the data and have no output file.

**Without an output here.** Tables S16–S18 are copied from the first submission and were not rerun; their original output
files are not in the repository. The engineer column of Table 10 comes from the structural report of the project, which
is not public.

## Names

- `gt` and `image`: the plan run from its annotated walls and from the drawing (Stage 1). `gtmo` and `gt_mo`: annotated
  walls with the door and window polygons removed, the label of the deployed checkpoint. `mo`: outputs with that checkpoint.
- `published` or `pub`: the system of the first submission. `new`: the revised system.
- `P01`–`P10`: ten CubiCasa5K test plans (`p01_p10/selection.csv`). `X01`–`X20`: twenty more, for the degradation sweep.
- `houseA`, `houseB`, `apartment`, `villa`: the ten real drawings (two floors, two floors, three floors, three villas).

## Code versions

Outputs record the commit they were made with where the script stores it. The others:

| Results | Commit |
|---|---|
| Cross-validation (`ws_d/`) | `d9145cf` |
| MSD corpus (`ws_b/`, `ws_e/torsion/`) and StructGAN layouts (`ws_c/`) | `6417f05` |
| Runs that start from Stage 1 (`p01_p10/`, `eval10/`, `ws_e/cc5k_full/`, `ws_e/degrade/`, `ws_e/m21/`, `ws_e/psw_thr/`, `ws_f/fe_items_eval10/`) | `6d4eb8c` or `8a127ab` with the deployed checkpoint; Stages 2–5 are the same in both |
| Scale and thickness sensitivity (`ws_e/scale/`, `ws_e/thick/`) | same Stages 2–5; the unperturbed runs reproduce the corpus rows of the 30 MSD plans and the P01–P10 rows exactly |
| Selector variants (`ws_e/degrade/stab/`) | `4109627` with `stage_4_variants.patch` applied (`git apply`) |
| FE variants on the models of the first submission (`ws_f/fe_items/`) | run on 1 December 2026, committed as `6df42e6` |

After `6417f05`, Stages 2–5 changed in two places only: Stage 2 smooths the mask before estimating the principal angle
(`4109627`), and the eccentricity check uses the shear-flexible pier stiffness (`a26663b`). The corpus runs start after
Stage 2; their eccentricity check was recomputed with the new stiffness in `ws_e/m4/`.

## Running the scripts

The scripts expect this folder layout inside the repository and write next to themselves. Set these variables:

| Variable | Meaning |
|---|---|
| `PLAN2FEM_REPO` | repository to test; default: this one |
| `CUBICASA_DIR` | CubiCasa5K folder with `train.txt`, `val.txt`, `test.txt` |
| `MSD_DIR` | `modified-swiss-dwellings-v2/train` |
| `STRUCTGAN_DIR` | `StructGAN_v1/0_datasets` |
| `PY_CPU`, `PY_GPU` | Python interpreters for `ws_e/m21/time_pipeline.py` |

`environment.txt` lists the packages used. Stage-1 training and the GPU masks ran with the same versions and the CUDA 12.8
build of PyTorch.

MSD corpus (4,572 plans per system). Stage 2 output comes from
`release/submitted_version/analysis/paper/msd_worker.py`; `ws_e/msd_rescale.py` brings it to the true scale; Stage 4 and
the exporter then run on it:

```bash
python ws_b/reselect.py <repo> msd_full/stage4in_true msd_full/enriched_true_new all 8
python ws_b/reselect.py <repo> msd_full/stage4in_true msd_full/enriched_true_pub all 8 --sw-selection legacy

export PLAN2FEM_CHECK_KW='{"conform": true, "beam_sub": 4, "acc_ecc": 0.05, "audit_mesh": true}'
export PLAN2FEM_CRACK_ALSO=1
PLAN2FEM_ENR=msd_full/enriched_true_new python ws_b/ws_b_msd.py full_true_new_final all 8
PLAN2FEM_ENR=msd_full/enriched_true_pub python ws_b/ws_b_msd.py full_true_published_final all 8 \
  --published-columns --slab-outline hull --facade-walls drop --keep-overlapping-beams --keep-overlapping-walls \
  --concrete aci --sw-max-thickness 0
python ws_b/compare_msd.py full_true_published_final full_true_new_final
```

Both systems carry the floor loads of the revision, so the comparison isolates the layout.

Runs from the drawing, with the scale supplied (the CubiCasa5K experiments need the Stage-1 checkpoint):

```bash
P10_SCALE=1 P10_GT_LABEL=wall_minus_openings python p01_p10/run_pipeline.py 2
python eval10/run_eval10.py 3                        # needs the real drawings, not redistributed
python ws_e/cc5k_full/masks_gpu.py && python ws_e/cc5k_full/cc5k_full.py && python ws_e/cc5k_full/summary.py
DEGRADE_RUNS=runs_mo python ws_e/degrade/degrade_sweep.py 3
STAB_SRC=runs_mo STAB_OUT=runs_stab_mo_ PLAN2FEM_REPO=<patched 4109627> python ws_e/degrade/stab/stab_chain.py A
FE_SET=eval10 python ws_f/fe_items.py && FE_SET=eval10 python ws_f/fe_items_summary.py
```

## Not redistributed

- Images, annotations, masks and layouts derived from CubiCasa5K, StructGAN and MSD. The identifiers are in
  [`../splits`](../splits).
- The ten real project drawings, the engineers' formwork plans and the members digitized from them. The records here hold
  model quantities only.
- Exported models and per-run folders (too large), and the figure scripts, which read those drawings.
