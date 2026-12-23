# Full CubiCasa5K test experiment

`cc5k_full.py`: Stages 2–5 on the 387 test plans from the annotated walls (doors and windows removed, `gt`) and from the deployed Stage-1 mask (`img`), scale supplied (0.01 m/px), 3 storeys × 3.0 m. Medians (10–90%).

## Completion

| | gt | img |
|---|---|---|
| runs | 387 | 387 |
| complete | 387 | 387 |
| solved (gross and cracked), no floating member | 387 | 387 |
| hanging joints (plans) | 0 | 0 |
| a failed check (plans) | 116 | 95 |

## Per arm and paired (387 plans with both arms complete)

| Quantity | gt | img | paired img − gt, median [95% CI] |
|---|---|---|---|
| Stage-1 wall IoU | – | 0.779 (0.645–0.861) | – |
| segment precision | 0.744 (0.626–0.861) | 0.628 (0.529–0.747) | -0.113 [-0.126, -0.098] |
| segment recall | 0.849 (0.692–0.972) | 0.821 (0.667–0.948) | +0.000 [+0.000, +0.000] |
| segment F1 | 0.788 (0.687–0.873) | 0.709 (0.604–0.803) | -0.074 [-0.087, -0.066] |
| junction precision | 1.000 (0.889–1.000) | 0.875 (0.714–1.000) | -0.083 [-0.100, -0.071] |
| junction recall | 0.727 (0.524–0.876) | 0.700 (0.475–0.864) | +0.000 [-0.017, +0.000] |
| centreline F1 (0.15 m, openings removed) | 0.991 (0.948–0.999) | 0.968 (0.872–0.994) | -0.016 [-0.019, -0.014] |
| wall length / annotated | 0.90 (0.81–0.96) | 0.94 (0.80–1.02) | +0.028 [+0.019, +0.034] |
| consolidated rects (graph size) | 37 (20–84) | 43 (21–103) | +6.000 [+5.000, +7.000] |
| coherence score | 0.917 (0.833–1.000) | 0.917 (0.833–1.000) | +0.000 [+0.000, +0.000] |
| story-1 columns | 12 (6–23) | 12 (6–25) | +1.000 [+0.000, +1.000] |
| columns per 100 m² | 12.2 (9.0–17.5) | 12.7 (9.4–17.7) | +0.300 [+0.100, +0.800] |
| shear-wall ratio, mean of X and Y (%) | 1.33 (1.08–1.74) | 1.35 (1.10–1.86) | +0.040 [+0.026, +0.058] |
| concrete (m³/m²) | 0.411 (0.380–0.470) | 0.419 (0.389–0.480) | +0.008 [+0.005, +0.010] |
| gross T1 (s) | 0.267 (0.193–0.362) | 0.271 (0.197–0.364) | -0.001 [-0.005, +0.003] |
| cracked T1 (s) | 0.376 (0.271–0.509) | 0.380 (0.274–0.514) | -0.001 [-0.005, +0.004] |
| torsion ratio, ±0.05 L, max of X and Y | 1.49 (1.21–1.95) | 1.51 (1.23–2.01) | -0.011 [-0.027, +0.011] |

## Cracked T1 and torsion, image against annotated walls, by stratum

| Stratum | plans | median T1 img / gt | median / p90 of abs(T1 ratio − 1) | within ±10% / ±20% | abs Δ torsion ratio, median / p90 | median Stage-1 IoU |
|---|---|---|---|---|---|---|
| all | 387 | 0.996 | 9% / 25% | 55% / 84% | 0.14 / 0.50 | 0.779 |
| high_quality_architectural | 261 | 0.997 | 8% / 28% | 57% / 83% | 0.15 / 0.48 | 0.756 |
| high_quality | 60 | 1.006 | 10% / 21% | 47% / 87% | 0.13 / 0.35 | 0.817 |
| colorful | 66 | 0.992 | 9% / 23% | 53% / 86% | 0.11 / 0.72 | 0.826 |
| scale confirmed (1 px = 1 cm) | 295 | 0.998 | 8% / 26% | 57% / 84% | 0.14 / 0.46 | 0.767 |
| scale not confirmed | 92 | 0.994 | 11% / 24% | 47% / 85% | 0.12 / 0.70 | 0.806 |
| IoU lowest quarter (0.00–0.72) | 97 | 1.006 | 11% / 32% | 46% / 75% | 0.19 / 0.59 | 0.665 |
| IoU second quarter (0.72–0.78) | 96 | 0.990 | 8% / 21% | 62% / 86% | 0.13 / 0.43 | 0.748 |
| IoU third quarter (0.78–0.82) | 97 | 0.994 | 9% / 19% | 54% / 92% | 0.13 / 0.45 | 0.804 |
| IoU highest quarter (0.82–1.00) | 97 | 0.993 | 8% / 29% | 56% / 82% | 0.11 / 0.45 | 0.856 |

Check outcomes, plans with each check failed (gt / img):

- beam_support: 0 / 0
- column_continuity: 0 / 0
- eccentricity: 114 / 94
- lateral_lines: 3 / 6
- orphan_nodes: 0 / 0
- slab_span: 0 / 0
