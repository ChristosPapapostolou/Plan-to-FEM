# Retraining Stage 1 on CubiCasa5K

`train_stage1.py` retrains the Stage-1 wall segmenter on the official CubiCasa5K splits. It answers R1 M10: the
published checkpoint's training records could not be recovered. It also enables R1 M11: a direct comparison
with published CubiCasa5K wall results. The network, the input size, the loss and the label definition are the
same as for the deployed checkpoint, so the new `best.pth` drops into `stages/stage_1/stage_1.py` unchanged.

## What is fixed in advance

| | Setting |
|---|---|
| Network | U-Net, MiT-B4 encoder (ImageNet initialisation), scSE decoder attention, 1 output channel. This is the construction in `stage_1.py`. |
| Input | `F1_scaled.png` resized to 512 × 512 (bilinear), ImageNet normalisation |
| Labels | Every `<g class="Wall">` polygon in `model.svg`, with its full transform chain, filled (`--label wall`). This is the definition used for the published Dice 0.714 / IoU 0.556 (`release/analysis/eval_cubicasa.py`). CubiCasa5K draws a wall polygon through the doors and windows set in it, so this label has no gaps at openings. The deployed checkpoint is trained with `--label wall_minus_openings`, which clears every door and window polygon from the mask: Stage 3 detects openings as gaps of at least 0.40 m, and a model trained on `wall` bridges them. |
| Sample gate | ≥ 500 wall pixels, ≤ 2% of the vertices outside the image, wall area 0.5–45% of the image (same gate as the published evaluation). Every excluded folder is listed in `manifest_<split>.json` with its reason. |
| Splits | Official `train.txt` (4,199), `val.txt` (399), `test.txt` (399). Their SHA-256 values are recorded in every output. |
| Loss | Tversky (α 0.3, β 0.7) + 0.5 BCE |
| Optimiser | AdamW, decoder lr 2e-4, encoder lr 1e-4, weight decay 0.01, 2 warm-up epochs then cosine, gradient clipping at 1.0, mixed precision on GPU |
| Schedule | Up to 60 epochs. Early stop after 15 epochs without a val gain. |
| Augmentation | Flips, 90° rotations, a small affine transform (±10°, ±10% scale, white fill), brightness and contrast, and blur, JPEG or noise (scan-like degradation) |
| Model selection | Best **val** micro IoU at threshold 0.4, the deployment threshold. The test split is scored once, at the end. |

## Requirements

- An NVIDIA GPU. A batch of 8 at 512 px with mixed precision needs about 12 GB. With less memory, use
  `--batch-size 4 --accum 2`.
- The environment from `requirements-lock.txt`, with the CUDA build of `torch==2.10.0` and `torchvision==0.25.0`
  from pytorch.org (the lock pins version numbers, not the build). Check it with
  `python -c "import torch; print(torch.cuda.is_available())"`.
- Internet access on the first `train` run. `segmentation_models_pytorch` downloads the ImageNet MiT-B4 weights from
  the Hugging Face hub and caches them.
- CubiCasa5K: the folder that holds `train.txt`, `val.txt`, `test.txt` and `high_quality*/`, `colorful/`.
  On the revision PC this is `Documents\Plan2FEM_revision\we\cubicasa5k\cubicasa5k`.

## Steps

Run from the repository root.

1. **Cache the labels.** This step uses the CPU only, takes a few minutes and is done once:
   ```
   python stages/stage_1/train_stage1.py prepare --root <CUBICASA> --cache runs/stage1_cache_mo --label wall_minus_openings
   ```
   It prints the used and excluded counts per split.

2. **Train.** Seed 0 is the run to report:
   ```
   python stages/stage_1/train_stage1.py train --root <CUBICASA> --cache runs/stage1_cache_mo --out runs/stage1_mo_s0 --seed 0
   ```
   If it is interrupted, rerun the same command with `--resume`. It continues from `runs/stage1_s0/state.pt`
   with the optimiser, scheduler and RNG state.
   Optional, for a variance estimate: repeat with `--seed 1` and `--seed 2` into `runs/stage1_s1` and `runs/stage1_s2`.

3. **Score the published checkpoint under the same code.** This needs no GPU. It has already been done on the
   revision PC (`03_experiments/stage1_retrain/published_ckpt/`). The script reproduces the paper exactly:
   deployment protocol Dice 0.7144, IoU 0.5557 on 387 of the 400 test folders. On the paper protocol at 512 px, at
   threshold 0.4: Dice 0.7436, IoU 0.5919. The 13 excluded folders all have wall polygons outside the image.
   ```
   python stages/stage_1/train_stage1.py eval --root <CUBICASA> --weights stages/stage_1/mitunet_finetune_a6_mit_b4_tversky_8864_28E.pth --out runs/stage1_published
   ```

## Outputs (`--out`)

| File | Content |
|---|---|
| `config.json` | all arguments, sample counts, split hashes, sample gate, library and GPU versions, git commit and dirty flag |
| `train.log`, `history.csv` | per-epoch loss, val micro IoU, Dice and per-image IoU at thresholds 0.4 and 0.5, learning rate, time |
| `best.pth` | best-val weights, as a plain state_dict in the deployed format |
| `last.pth`, `state.pt` | last epoch, and the full training state for `--resume` |
| `summary.json` | best val IoU, best epoch, SHA-256 of `best.pth` |
| `eval_test.json` | test scores under two protocols (below), the excluded test folders with reasons, environment |
| `eval_test_per_image.csv` | per-plan IoU |

Evaluation protocols in `eval_test.json`:
- `paper_protocol_512`: prediction and ground truth compared at 512 × 512, at thresholds 0.4 and 0.5
  (`eval_cubicasa.py`).
- `deployment_protocol_full_res`: the prediction is thresholded at 0.4 and upsampled to the drawing size, which is
  the mask Stage 2 consumes. It is scored against the full-resolution ground truth (`eval_cubicasa_deployed.py`).

Micro scores pool the pixel counts over all plans. Per-image scores average the plans' own Dice and IoU.

## What to bring back

Copy the whole `runs/stage1_s0` folder, including `best.pth` (about 250 MB), into
`Documents\Plan2FEM_revision\03_experiments\stage1_retrain\`. Do the same with `stage1_s1` and `stage1_s2` if you
ran them. Then:
- The new checkpoint is deployed if its test scores are comparable to the published ones. In that case Stages 2–5
  are rerun on the evaluation plans with it, and it goes on Zenodo with its `config.json` and `train.log`.
- The revised §5.1 and §10.1 report the recipe above, the split, the excluded test plans (R1 m17) and the
  comparison with the published CubiCasa5K wall results (R1 M11).
- The "corpus is unseen" overlap argument is withdrawn (R1 m17). The checkpoint is now trained on CubiCasa5K
  train, and test is held out by construction.

## Deployed result, `wall_minus_openings` label (2026-12-07)

Seed 0 stopped early after 49 epochs. The best val micro IoU, 0.7804, was reached at epoch 34.
`best.pth` (sha256 `ffecc7a34ec1c1fba41d03c720e9acaae2b6508f6795af8eafdd49ebec5bd005`) is deployed as
`stages/stage_1/stage1_cc5k_mitb4_mo_s0.pth`, the default of `stage_1.py`. On the 387 test plans, scored against the
walls with the door and window polygons removed (`eval --label wall_minus_openings`):

| Protocol, threshold 0.4 | Published checkpoint | Retrained (mo_s0) |
|---|---|---|
| Paper protocol, 512 px: Dice / IoU | 0.8573 / 0.7503 | 0.8762 / 0.7796 |
| Deployment protocol, full resolution: Dice / IoU | 0.8240 / 0.7007 | 0.8465 / 0.7338 |

Against the plain `wall` label the retrained model scores 0.7748 / 0.6323 (512 px) and the published checkpoint
0.7436 / 0.5919: both leave openings as gaps, which that label counts as missed wall. On the ten CubiCasa5K plans of
the engineer study the deployed model leaves 209 openings, against 229 annotated doors and windows (published
checkpoint 176).

## First retrain, `wall` label (2026-12-06; superseded)

Seed 0 stopped early after 44 epochs. The best val micro IoU, 0.8008, was reached at epoch 29.
`best.pth` (sha256 `f62b6c68a10a6c180009e7956a0eda95d39d47b3477303afd8bcd43a767baa13`) is deployed as
`stages/stage_1/stage1_cc5k_mitb4_s0.pth`. On the 387 test plans it scores:

| Protocol, threshold 0.4 | Published checkpoint | Retrained (s0) |
|---|---|---|
| Paper protocol, 512 px: Dice / IoU | 0.7436 / 0.5919 | 0.8881 / 0.7988 |
| Deployment protocol, full resolution: Dice / IoU | 0.7144 / 0.5557 | 0.8596 / 0.7537 |

This checkpoint draws walls through doors and windows, as its label does. Stage 3 then finds 0–8 openings per plan
where the published checkpoint gave 4–27, and the facade piers merge into long walls. It is therefore replaced by a
retrain with `--label wall_minus_openings` (same recipe, seed 0; above). It is not deployed and not distributed.
