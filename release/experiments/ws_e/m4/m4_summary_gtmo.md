# Structural measures, the shear-flexible eccentricity check, eccentricity before and after selection

`m4_corpus.py` (MSD, both systems, true scale, 4 storeys; stored final layouts, no solve), `m4_p10.py` (P01–P10 final runs, 3 storeys), `m4_summary.py`. Median (IQR) unless noted.

## Validation

- published: 4572 plans; errors 0; selector re-run reproduces the stored selection on 4572; flexural check reproduces the final verdict on 4572.
- new: 4572 plans; errors 0; selector re-run reproduces the stored selection on 4572; flexural check reproduces the final verdict on 4572.
- P01–P10: 20 runs; selection reproduced on 20; final verdict reproduced on 18.

## Eccentricity check with shear-flexible pier stiffness

Same 10% / 20% triage bands, same reference (slab bounding-box centre); only the pier stiffness changes: flexural t L³ (final runs) → cantilever over the building height with shear deformation, k = [H³/3EI + κH/GA]⁻¹ (G = 0.4E, κ = 1.2).

| | published, t L³ | published, shear-flexible | new, t L³ | new, shear-flexible |
|---|---|---|---|---|
| pass / warn / fail | 1320 / 947 / 2305 | 1658 / 1196 / 1718 | 3151 / 910 / 511 | 3238 / 878 / 456 |
| worst-direction eccentricity, median (IQR) | 0.202 (0.093–0.326) | 0.148 (0.074–0.253) | 0.076 (0.042–0.114) | 0.073 (0.040–0.109) |

- **published**: verdict changes on 963 (21%): fail→warn 549, warn→pass 338, fail→pass 38, pass→warn 38. Mean coherence score 0.862 → 0.879.

- **new**: verdict changes on 292 (6%): warn→pass 162, pass→warn 75, fail→warn 55. Mean coherence score 0.962 → 0.965.
- New vs published, t L³ (final runs): mean score 0.962 vs 0.862; new higher on 3227, lower on 175 of 4572.
- New vs published, shear-flexible: mean score 0.965 vs 0.879; new higher on 3129, lower on 409 of 4572.

Does the check point at torsionally sensitive layouts? Solved torsion ratio with accidental eccentricity (final runs) > 1.5 as the label:

| | published, t L³ | published, shear-flexible | new, t L³ | new, shear-flexible |
|---|---|---|---|---|
| AUC of the eccentricity value | 0.753 | 0.794 | 0.634 | 0.648 |
| warn or fail: share of plans > 1.5 / ≤ 1.5 | 89% / 66% | 90% / 56% | 41% / 26% | 41% / 23% |
| plans > 1.5 among warned or failed / among passed | 29% / 8% | 32% / 7% | 43% / 28% | 46% / 27% |
| (r / l_s classification, for reference: AUC) | 0.841 | | 0.911 | |

- P01–P10 (20 runs): verdict changes on 2: P05 gt fail→warn, P08 gt fail→warn.

## Eccentricity before and after selection

Stiffness eccentricity of the selector (worst direction, fraction of the plan dimension, about the wall bounding-box centre), at three points: **all candidates** (every non-partition pier that is a wall, l > 4 b_w), **after the budget** (selection before balancing) and **after balancing** (final). Structural thickness as exported.

**flexural t L³ (what the selector balances)**

| | all candidates | after the budget | after balancing |
|---|---|---|---|
| published (MSD) | 0.208 (0.099–0.324); > 10%: 75%, > 20%: 52% | 0.268 (0.147–0.376); > 10%: 83%, > 20%: 65% | 0.204 (0.094–0.327); > 10%: 72%, > 20%: 51% |
| new (MSD) | 0.201 (0.089–0.313); > 10%: 73%, > 20%: 50% | 0.074 (0.041–0.111); > 10%: 29%, > 20%: 15% | 0.073 (0.040–0.104); > 10%: 27%, > 20%: 10% |
| P01–P10, annotated walls | 0.218 (0.142–0.283); > 10%: 80%, > 20%: 50% | 0.090 (0.074–0.174); > 10%: 40%, > 20%: 20% | 0.090 (0.074–0.142); > 10%: 40%, > 20%: 0% |
| P01–P10, from the image | 0.106 (0.079–0.184); > 10%: 50%, > 20%: 20% | 0.072 (0.065–0.122); > 10%: 30%, > 20%: 0% | 0.072 (0.065–0.122); > 10%: 30%, > 20%: 0% |

**shear-flexible (the revision check)**

| | all candidates | after the budget | after balancing |
|---|---|---|---|
| published (MSD) | 0.154 (0.077–0.251); > 10%: 68%, > 20%: 38% | 0.233 (0.127–0.330); > 10%: 80%, > 20%: 58% | 0.149 (0.074–0.253); > 10%: 64%, > 20%: 38% |
| new (MSD) | 0.147 (0.070–0.240); > 10%: 64%, > 20%: 36% | 0.071 (0.040–0.107); > 10%: 28%, > 20%: 14% | 0.070 (0.039–0.101); > 10%: 25%, > 20%: 9% |
| P01–P10, annotated walls | 0.189 (0.139–0.229); > 10%: 80%, > 20%: 50% | 0.087 (0.077–0.163); > 10%: 40%, > 20%: 10% | 0.087 (0.077–0.142); > 10%: 40%, > 20%: 0% |
| P01–P10, from the image | 0.090 (0.070–0.148); > 10%: 40%, > 20%: 20% | 0.073 (0.067–0.117); > 10%: 30%, > 20%: 0% | 0.073 (0.067–0.117); > 10%: 30%, > 20%: 0% |

- published: balancing adds piers on 3658 (80%) plans (median 4 when it does); candidates per plan 23 (17–30), selected 9 (6–11).
- new: balancing adds piers on 448 (10%) plans (median 1 when it does); candidates per plan 19 (14–25), selected 5 (5–7).

## Structural evaluation

MSD: full corpus, true scale, 4 storeys × 3.0 m, final runs. P01–P10: final runs, 3 storeys × 3.0 m. Shear-wall area ratio = Σ t L of the storey-1 shear-wall panels per direction over the actual slab area. Gravity share = share of the base vertical reaction carried by walls (the rest by columns). Drift under the ELF load case of the check, cracked 0.5.

| Median (IQR) | MSD published | MSD new | P01–P10 annotated walls | P01–P10 from the image |
|---|---|---|---|---|
| Storey-1 columns per 100 m² | 17.8 (14.5–21.5) | 8.4 (7.4–9.5) | 12.9 (11.0–14.2) | 11.9 (10.6–15.3) |
| Nearest-neighbour column spacing (m) | 1.01 (0.80–1.31) | 2.45 (1.81–3.16) | 2.17 (1.92–3.24) | 2.21 (1.95–3.16) |
| Floor area per column (m²) | 5.6 (4.7–6.9) | 11.9 (10.5–13.6) | 7.7 (7.1–9.1) | 8.4 (6.6–9.4) |
| Gravity share, walls (solver) | 0.77 (0.71–0.83) | 0.43 (0.37–0.49) | 0.50 (0.47–0.55) | 0.52 (0.48–0.55) |
| Gravity share, columns (solver) | 0.23 (0.17–0.29) | 0.57 (0.51–0.63) | 0.50 (0.45–0.53) | 0.48 (0.45–0.52) |
| Shear-wall area ratio X (%) | 3.95 (2.91–5.52) | 1.22 (1.06–1.51) | 1.22 (1.10–1.32) | 1.21 (1.10–1.52) |
| Shear-wall area ratio Y (%) | 4.10 (3.03–5.71) | 1.21 (1.06–1.52) | 1.27 (1.11–1.36) | 1.31 (1.17–1.45) |
| Concrete (m³/m²) | 0.629 (0.554–0.711) | 0.371 (0.356–0.387) | 0.405 (0.399–0.431) | 0.409 (0.398–0.433) |
| T1 gross (s) | 0.105 (0.091–0.125) | 0.225 (0.181–0.273) | 0.246 (0.223–0.255) | 0.239 (0.208–0.271) |
| T1 cracked 0.5 (s) | 0.141 (0.124–0.166) | 0.316 (0.254–0.381) | 0.345 (0.305–0.354) | 0.331 (0.294–0.378) |
| EC8 Ct estimate (s) | 0.322 (0.322–0.322) | 0.322 (0.322–0.322) | 0.260 (0.260–0.260) | 0.260 (0.260–0.260) |
| Cracked roof drift, max X/Y (‰) | 0.06 (0.05–0.08) | 0.31 (0.20–0.45) | 0.39 (0.34–0.48) | 0.46 (0.32–0.50) |
| Torsion ratio, ±0.05 L (max X/Y) | 1.30 (1.21–1.48) | 1.36 (1.21–1.59) | 1.55 (1.40–1.63) | 1.52 (1.36–1.71) |
| Torsional radius / radius of gyration, r / l_s | 1.13 (0.91–1.36) | 1.15 (0.82–1.48) | 0.72 (0.55–1.02) | 0.66 (0.65–0.93) |
| Plans with torsion ratio > 1.5 | 1051 (23%) | 1502 (33%) | 6 (60%) | 5 (50%) |
| Torsionally flexible, r < l_s | 1564 (34%) | 1757 (38%) | 7 (70%) | 8 (80%) |
| Cracked T1 above the EC8 Ct estimate | 55 (1%) | 2161 (47%) | 10 (100%) | 10 (100%) |
