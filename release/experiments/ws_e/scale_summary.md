# Scale-error sensitivity

40 plans. Change against the unperturbed pipeline run of the same plan: median (10–90%) over plans. Torsion: max over X/Y of the ratio with accidental eccentricity. Drift: cracked roof drift, max X/Y. Eccentricity verdict: share of plans whose sanity `eccentricity` status differs from the base. Shear-wall ratio: mean of X and Y, storey 1.

Runs with errors: 0.

## P01–P10 (CubiCasa5K, image arm, 3 storeys) — 10 plans

| arm | err (%) | T1 cracked (%) | cracked drift (%) | torsion ratio (abs.) | ecc. verdict changed | shear-wall ratio (pp) | storey-1 columns (abs.) | score (abs.) | shear-wall layout F1 vs base | calibration would trigger |
|---|---|---|---|---|---|---|---|---|---|---|
| pipeline | -20 | +14.2 (+1.7 to +37.5) | +47.4 (+14.9 to +115.1) | -0.07 (-0.34 to +0.02) | 60% | -0.03 (-0.18 to +0.36) | -4 (-5 to +1) | +0.000 (-0.083 to +0.083) | 0.80 (0.58 to 0.90) | 0% |
| pipeline | -10 | +7.3 (-2.1 to +18.5) | +15.6 (-4.7 to +62.6) | -0.06 (-0.13 to +0.01) | 30% | -0.01 (-0.10 to +0.06) | +0 (-3 to +2) | +0.000 (-0.083 to +0.008) | 0.92 (0.71 to 1.00) | 0% |
| pipeline | +10 | -3.7 (-7.8 to +5.3) | -10.0 (-23.5 to +6.8) | -0.01 (-0.12 to +0.14) | 20% | -0.02 (-0.07 to +0.05) | +1 (-2 to +4) | +0.000 (-0.008 to +0.008) | 0.95 (0.71 to 1.00) | 0% |
| pipeline | +20 | -8.3 (-15.0 to -2.1) | -16.1 (-29.9 to -7.9) | +0.03 (-0.30 to +0.16) | 20% | -0.00 (-0.18 to +0.19) | +4 (+1 to +10) | +0.000 (-0.008 to +0.008) | 0.91 (0.80 to 1.00) | 0% |
| model | -20 | -1.4 (-7.2 to +3.6) | +4.1 (-11.6 to +10.7) | -0.04 (-0.20 to -0.00) | 0% | +0.34 (+0.28 to +0.37) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |
| model | -10 | -0.5 (-3.6 to +2.0) | +2.4 (-5.0 to +5.1) | -0.02 (-0.10 to -0.00) | 0% | +0.15 (+0.12 to +0.16) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |
| model | +10 | +0.1 (-2.0 to +2.7) | -2.9 (-4.8 to +4.3) | +0.02 (-0.00 to +0.09) | 0% | -0.12 (-0.13 to -0.10) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |
| model | +20 | +0.2 (-4.0 to +5.1) | -5.3 (-9.2 to +6.6) | +0.04 (-0.01 to +0.18) | 0% | -0.22 (-0.24 to -0.19) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |

## MSD at the true scale (4 storeys) — 30 plans

| arm | err (%) | T1 cracked (%) | cracked drift (%) | torsion ratio (abs.) | ecc. verdict changed | shear-wall ratio (pp) | storey-1 columns (abs.) | score (abs.) | shear-wall layout F1 vs base | calibration would trigger |
|---|---|---|---|---|---|---|---|---|---|---|
| pipeline | -20 | +20.9 (+5.2 to +37.9) | +46.6 (+12.9 to +116.8) | +0.05 (-0.08 to +0.18) | 27% | +0.02 (-0.17 to +0.16) | -5 (-12 to -2) | +0.000 (-0.083 to +0.000) | 0.91 (0.65 to 0.97) | 0% |
| pipeline | -10 | +7.5 (+0.3 to +20.0) | +15.2 (+1.9 to +50.7) | +0.01 (-0.12 to +0.10) | 10% | +0.05 (-0.40 to +0.35) | -2 (-7 to +2) | +0.000 (-0.083 to +0.000) | 0.96 (0.74 to 0.99) | 27% |
| pipeline | +10 | -8.2 (-14.0 to +0.0) | -13.3 (-28.6 to -2.8) | -0.01 (-0.12 to +0.14) | 17% | -0.04 (-0.40 to +0.27) | +4 (-0 to +11) | +0.000 (-0.008 to +0.000) | 0.92 (0.78 to 0.99) | 53% |
| pipeline | +20 | -13.3 (-22.8 to -4.4) | -27.8 (-42.9 to -10.0) | -0.00 (-0.14 to +0.22) | 30% | -0.00 (-0.38 to +0.24) | +10 (+3 to +18) | +0.000 (-0.083 to +0.083) | 0.90 (0.69 to 0.98) | 70% |
| model | -20 | +5.1 (+2.5 to +7.4) | +13.1 (+6.1 to +17.1) | +0.01 (-0.01 to +0.04) | 7% | +0.34 (+0.27 to +0.46) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |
| model | -10 | +2.5 (+0.9 to +3.7) | +5.9 (+2.4 to +8.1) | +0.00 (-0.01 to +0.02) | 3% | +0.15 (+0.12 to +0.21) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) | 1 (fixed) | nan% |
| model | +10 | -2.1 (-3.1 to -0.6) | -5.0 (-7.1 to -1.2) | -0.00 (-0.02 to +0.01) | 3% | -0.12 (-0.17 to -0.10) | +0 (+0 to +0) | +0.000 (-0.083 to +0.000) | 1 (fixed) | nan% |
| model | +20 | -4.0 (-5.7 to -0.8) | -9.1 (-13.3 to -2.8) | -0.00 (-0.03 to +0.01) | 3% | -0.22 (-0.31 to -0.18) | +0 (+0 to +0) | -0.041 (-0.083 to +0.000) | 1 (fixed) | nan% |

