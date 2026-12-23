# Data behind the paper

| Folder | What it holds |
|---|---|
| [`experiments/`](experiments/README.md) | Scripts and machine-readable outputs of the revised paper; its README maps every table to its output file and script |
| `splits/` | Identifiers of every plan and drawing used |
| `checkpoints/` | SHA-256 checksums of the trained checkpoints |
| [`submitted_version/`](submitted_version/README.md) | Scripts and outputs of the first submission |

`MANIFEST.json` lists every file here with its size and SHA-256.

## Splits

| File | Content |
|---|---|
| `msd_plan_ids.txt` | the 4,572 Modified Swiss Dwellings plans of the corpus evaluation |
| `cubicasa5k_evaluation_plans.csv` | the CubiCasa5K test plans P01–P10 and X01–X20 |
| `cubicasa5k_excluded.csv` | the plans of the official CubiCasa5K splits that are not used, with the reason (155 training, 15 validation, 13 test). Everything else in the official `train.txt`, `val.txt` and `test.txt` is used |
| `structgan_buildings_folds.csv` | the 239 StructGAN drawings with their building group (99) and cross-validation fold (5) |
| `structgan_train_*.txt`, `structgan_val.txt`, `structgan_test_*.txt` | the split of the first submission, on which the deployed graph network was trained. `structgan_test_unique_24.txt` is the test list without its repeated drawings |

The synthetic plans are generated, not stored: `train/wsd_data.py --synthetic 150:1,30:2,100:3` (number of plans and seed
for training, validation and test; these are the defaults), on top of the generator `train/synthetic_dataset.py`.

## Checkpoints

| File | SHA-256 | Where |
|---|---|---|
| `stages/stage_1/stage1_cc5k_mitb4_mo_s0.pth` (deployed) | `ffecc7a34ec1c1fb…` | Zenodo, CC BY-NC-SA 4.0 |
| `train/gnn_multi1.pt` (deployed) | `4d6645885bf13790…` | this repository |
| `train/gnn_multi.pt`, `train/gnn_ep4.pt` | see `checkpoints/checksums.json` | this repository |
| `stages/stage_1/mitunet_finetune_a6_mit_b4_tversky_8864_28E.pth` (first submission) | `9c56c86723b0b509…` | not distributed; its training records could not be recovered |

Zenodo, all versions: https://doi.org/10.5281/zenodo.23209324
