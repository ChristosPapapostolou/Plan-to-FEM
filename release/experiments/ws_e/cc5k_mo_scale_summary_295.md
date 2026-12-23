# CubiCasa5K scale test

**Prior from train/val** (500 random plans, annotated walls, true scale): traced median wall thickness median 0.220 m, 5–95% 0.152–0.320 m, IQR 0.180–0.244 m. Derived prior: target 0.22 m, deadband ±0.45 (the deployed prior is 0.20 m, ±0.50).

## Annotated walls, test plans, drawing resolution r × the true 1 cm/px

Estimated / true scale: median (10–90%), and share of plans within ±10% / ±20%. r < 1: coarser drawing (true m/px > 0.01); r > 1: finer.

| r | true m/px | traced t_med at 10 mm/px, median | deployed (0.20 m, ±0.50) | train/val (0.22 m, ±0.45) | train/val target, no deadband |
|---|---|---|---|---|---|
| 0.5 | 0.0200 | 0.120 | 0.83 (0.50–1.25); 22% / 58% | 0.92 (0.50–1.38); 58% / 59% | 0.92 (0.69–1.38); 58% / 59% |
| 0.67 | 0.0149 | 0.160 | 0.67 (0.67–1.12); 0% / 19% | 0.67 (0.67–1.23); 21% / 21% | 0.92 (0.70–1.23); 44% / 56% |
| 0.8 | 0.0125 | 0.180 | 0.80 (0.80–0.80); 0% / 94% | 0.80 (0.80–1.26); 0% / 79% | 0.98 (0.71–1.26); 24% / 59% |
| 1 | 0.0100 | 0.220 | 1.00 (1.00–1.00); 97% / 97% | 1.00 (1.00–1.00); 95% / 95% | 1.00 (0.69–1.38); 47% / 56% |
| 1.25 | 0.0080 | 0.280 | 1.25 (1.25–1.25); 0% / 0% | 1.25 (1.25–1.25); 0% / 0% | 0.98 (0.72–1.37); 41% / 60% |
| 1.5 | 0.0067 | 0.320 | 1.50 (0.65–1.50); 0% / 0% | 1.50 (0.72–1.50); 0% / 2% | 1.03 (0.72–1.50); 30% / 53% |
| 2 | 0.0050 | 0.440 | 0.91 (0.69–2.00); 16% / 39% | 1.00 (0.76–2.00); 35% / 46% | 1.00 (0.76–1.69); 35% / 50% |

At r = 2 the traced thickness is 0.96 × the expected 2 × t (median): the thickness filter no longer removes the thick walls before calibration.

## Stage-1 masks (image arm: the drawing resized by r = 1, then Stage 1 and Stage 2; 295 plans)

Wall IoU against the annotation median 0.62. Traced thickness on the predicted mask / on the annotated mask at the same r: median 1.00 (10–90% 0.73–1.25).

| prior | estimated / true: median (10–90%) | within ±10% / ±20% | rescaled |
|---|---|---|---|
| deployed (0.20 m, ±0.50) | 1.00 (1.00–1.00) | 100% / 100% | 0% |
| train/val (0.22 m, ±0.45) | 1.00 (1.00–1.00) | 99% / 99% | 1% |
| train/val target, no deadband | 0.99 (0.84–1.22) | 56% / 79% | 88% |

## Stage-1 masks (image arm: the drawing resized by r = 0.5, then Stage 1 and Stage 2; 295 plans)

Wall IoU against the annotation median 0.61. Traced thickness on the predicted mask / on the annotated mask at the same r: median 1.00 (10–90% 0.84–1.25).

| prior | estimated / true: median (10–90%) | within ±10% / ±20% | rescaled |
|---|---|---|---|
| deployed (0.20 m, ±0.50) | 0.83 (0.50–1.00) | 19% / 51% | 60% |
| train/val (0.22 m, ±0.45) | 0.92 (0.50–1.10) | 50% / 58% | 87% |
| train/val target, no deadband | 0.92 (0.69–1.10) | 50% / 58% | 100% |

## Stage-1 masks (image arm: the drawing resized by r = 2, then Stage 1 and Stage 2; 295 plans)

Wall IoU against the annotation median 0.62. Traced thickness on the predicted mask / on the annotated mask at the same r: median 1.06 (10–90% 0.68–1.33).

| prior | estimated / true: median (10–90%) | within ±10% / ±20% | rescaled |
|---|---|---|---|
| deployed (0.20 m, ±0.50) | 0.91 (0.72–2.00) | 9% / 37% | 57% |
| train/val (0.22 m, ±0.45) | 1.00 (0.80–2.00) | 29% / 46% | 57% |
| train/val target, no deadband | 1.00 (0.80–1.47) | 29% / 50% | 100% |
