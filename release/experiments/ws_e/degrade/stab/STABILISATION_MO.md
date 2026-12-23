# Selector stabilisation on the deployed Stage-1 masks (2026-12-07)

Masks of the deployed checkpoint (`../runs_mo`). Variants: A = no GNN in shear-wall eligibility + length-weighted run thickness + grouping gap 0.30 m / align 0.20 m; B = A + selection by consensus over 32 jittered copies. `stab_mo_analysis.py`.

## End-to-end spread (30 plans × 8 mild conditions, paired with the clean drawing)

| Selector | pairs | median abs. change of cracked T1 [95% CI] | p90 | pairs within ±10% |
|---|---|---|---|---|
| deployed | 240 | 7.7% [6.1, 8.7] | 20.7% | 62% |
| A | 240 | 6.3% [5.1, 7.2] | 19.5% | 70% |
| B | 240 | 6.6% [5.6, 7.6] | 21.2% | 66% |

## A against the deployed selector, paired

- Pairs: 240; A better on 110, worse on 79, equal on 51.
- Wilcoxon signed-rank p = 0.008.
- Difference of the medians (A − deployed) -1.4 pp, plan-cluster bootstrap 95% CI [-3.1, +0.6].
- Median of the paired differences +0.0 pp, plan-cluster bootstrap 95% CI [-0.9, +0.0].

## B against the deployed selector, paired

- Pairs: 240; B better on 137, worse on 103, equal on 0.
- Wilcoxon signed-rank p = 0.230.
- Difference of the medians (B − deployed) -1.0 pp, plan-cluster bootstrap 95% CI [-3.1, +1.3].
- Median of the paired differences -1.0 pp, plan-cluster bootstrap 95% CI [-1.9, +0.5].

## Clean drawings: variants against the deployed selector

- Clean drawings, A against deployed, cracked T1 per plan: median +0.0% (IQR -8.4 to +1.0).
- Clean drawings, B against deployed, cracked T1 per plan: median -0.2% (IQR -13.0 to +3.5).

## Where the spread comes from

Changed candidate piers per pair (≥ 1.5 m, not partitions; appear, vanish or change length by > 0.30 m): median 2 (IQR 1–4); 33 of 240 pairs have none.

| Changed piers | pairs | deployed: median abs. change of cracked T1 | B: median abs. change |
|---|---|---|---|
| 0 | 33 | 5.1% | 7.2% |
| 1 | 50 | 7.8% | 6.1% |
| ≥ 2 | 157 | 8.0% | 6.6% |
