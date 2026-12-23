# Training Stage 1 on CubiCasa5K

`train_stage1.py` trains the Stage-1 wall segmenter on the official CubiCasa5K splits and scores any checkpoint on them.
The deployed checkpoint, `stage1_cc5k_mitb4_mo_s0.pth`, was trained with it. It replaces the checkpoint of the first
submission, whose training records could not be recovered. It is on Zenodo (https://doi.org/10.5281/zenodo.23209324) under
CC BY-NC-SA 4.0, the licence of CubiCasa5K.

## Recipe

| | Setting |
|---|---|
| Network | U-Net, MiT-B4 encoder (ImageNet initialisation), scSE decoder attention, one output channel; as built in `stage_1.py` |
| Input | `F1_scaled.png` resized to 512 × 512 (bilinear), ImageNet normalisation |
| Label | `--label wall_minus_openings` (deployed): every `<g class="Wall">` polygon of `model.svg`, filled, with the door and window polygons cleared, so that openings are gaps. Stage 3 finds openings as gaps of at least 0.40 m. `--label wall` keeps the CubiCasa5K convention, where a wall polygon runs through its doors and windows; a network trained on it bridges most openings. |
| Sample gate | at least 500 wall pixels, at most 2% of the polygon vertices outside the image, wall area 0.5–45% of the image |
| Splits | official `train.txt`, `val.txt`, `test.txt`: 4,200, 400 and 400 plans listed, 4,045, 385 and 387 used. The excluded plans are in `release/splits/cubicasa5k_excluded.csv`; the SHA-256 of the split files is in every output |
| Loss | Tversky (α 0.3, β 0.7) + 0.5 binary cross-entropy |
| Optimiser | AdamW, decoder learning rate 2e-4, encoder 1e-4, weight decay 0.01, 2 warm-up epochs then cosine decay, gradient clipping at 1.0, mixed precision |
| Batch | 2 images, gradients accumulated over 4 steps |
| Schedule | up to 60 epochs, early stop after 15 epochs without a gain on validation |
| Augmentation | flips, 90° rotations, small affine transform (±10°, ±10% scale, white fill), brightness and contrast, blur, JPEG or noise |
| Selection | best validation IoU (micro) at threshold 0.4, the deployment threshold; the test split is scored once, at the end |

## Requirements

- An NVIDIA GPU. The deployed run used a laptop GPU (RTX 4050) with `--batch-size 2 --accum 4`; a batch of 8 needs about
  12 GB.
- The environment of `requirements-lock.txt` with the CUDA build of `torch==2.10.0` and `torchvision==0.25.0`.
- Internet access on the first run: `segmentation_models_pytorch` downloads the ImageNet encoder weights.
- CubiCasa5K (https://zenodo.org/records/2613548): the folder with `train.txt`, `val.txt`, `test.txt`.

## Steps

From the repository root:

```
python stages/stage_1/train_stage1.py prepare --root <CUBICASA> --cache runs/stage1_cache_mo --label wall_minus_openings
python stages/stage_1/train_stage1.py train   --root <CUBICASA> --cache runs/stage1_cache_mo --out runs/stage1_mo_s0 --seed 0 --batch-size 2 --accum 4
python stages/stage_1/train_stage1.py eval    --root <CUBICASA> --weights stages/stage_1/stage1_cc5k_mitb4_mo_s0.pth --label wall_minus_openings --out runs/stage1_eval
```

`prepare` runs once, on the CPU. If training is interrupted, repeat the `train` command with `--resume`. `eval` needs no
GPU and scores any checkpoint, the one of the first submission included.

## Outputs

| File | Content |
|---|---|
| `config.json` | arguments, sample counts, split hashes, sample gate, library and GPU versions, commit |
| `train.log`, `history.csv` | per epoch: loss, validation IoU and Dice, learning rate, time |
| `best.pth`, `summary.json` | best weights as a plain state_dict; best epoch, validation IoU and SHA-256 |
| `last.pth`, `state.pt` | last epoch, and the full state for `--resume` |
| `eval_test.json`, `eval_test_per_image.csv` | test scores under both protocols, excluded plans with reasons, per-plan IoU |

- `paper_protocol_512`: prediction and ground truth compared at 512 × 512.
- `deployment_protocol_full_res`: the prediction is thresholded at 0.4 and upsampled to the drawing size, which is the mask
  Stage 2 reads, and compared at full resolution.

Micro scores pool the pixel counts over all plans. Per-image scores average the plans' own scores.

## Results

387 test plans, threshold 0.4, IoU / Dice (micro). The run files are in `release/experiments/stage1_retrain/`.

| Scored against | Protocol | First submission | `wall` label (seed 0) | `wall_minus_openings` (seed 0, **deployed**) |
|---|---|---|---|---|
| walls minus openings | 512 px | 0.750 / 0.857 | – | 0.780 / 0.876 |
| walls minus openings | full resolution | 0.701 / 0.824 | – | 0.734 / 0.847 |
| full wall polygons | 512 px | 0.592 / 0.744 | 0.799 / 0.888 | 0.632 / 0.775 |
| full wall polygons | full resolution | 0.556 / 0.714 | 0.754 / 0.860 | 0.604 / 0.753 |

The deployed run stopped after 49 epochs, with its best validation IoU (0.780) at epoch 34. Its SHA-256 is
`ffecc7a34ec1c1fba41d03c720e9acaae2b6508f6795af8eafdd49ebec5bd005`. The `wall` run stopped after 44 epochs (best 0.801 at
epoch 29). It scores higher on its own label but closes most openings: Stage 3 finds 1–8 per plan on the ten CubiCasa5K
evaluation plans, against 13–38 with the deployed checkpoint. It is neither deployed nor distributed. On those plans the
deployed checkpoint leaves 209 openings in total and the first submission's 176, against 229 annotated doors and windows.
