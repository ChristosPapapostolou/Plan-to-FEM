# Torsional classification, MSD true scale (EN 1998-1 4.2.3.2(6), 5.2.2.1(6))

r = min(r_x, r_y), torsional radius of the storey-1 shear walls at pier level about the stiffness centre, pier stiffness shear-flexible over the building height (cantilever, G = 0.4E, kappa = 1.2); l_s = polar radius of gyration of the slab (uniform mass). Flexible: r < l_s. Torsionally regular: r >= l_s and e_0 <= 0.30 r in both directions. Torsion ratio: max/mean storey-1 edge displacement, revision check with accidental eccentricity ±0.05 L (`etabs/sanity.torsion_classification`, `ws_e/torsion/tors_corpus.py`).

| system | plans | r / l_s median (10–90%) | torsionally flexible | torsionally regular | torsion > 1.5 (acc. ecc.) |
|---|---|---|---|---|---|
| new system | 4566 | 1.15 (0.58–1.71) | 1757 (38%) | 2596 (57%) | 1501 (33%) |
| published system | 4567 | 1.13 (0.70–1.50) | 1564 (34%) | 2038 (45%) | 1050 (23%) |

**new system: torsion ratio by r / l_s**

| r / l_s | plans | torsion > 1.5 (acc. ecc.) | median torsion ratio |
|---|---|---|---|
| < 0.6 | 511 | 97% | 2.07 |
| 0.6–0.8 | 562 | 78% | 1.69 |
| 0.8–1.0 | 684 | 47% | 1.49 |
| 1.0–1.2 | 723 | 21% | 1.34 |
| ≥ 1.2 | 2086 | 5% | 1.21 |

- AUC of r / l_s for torsion > 1.5: 0.911 (flexural t L^3 stiffness: 0.904; flexible by it 43%, of plans at or below 1.5 21%).

- Of the 1501 plans with torsion > 1.5, 1253 (83%) are flagged flexible; 504 of 3065 plans at or below 1.5 are flagged (16%).
- Torsionally regular plans with torsion > 1.5: 163 of 2596 (6%).
- For comparison, the heuristic eccentricity check (warn or fail) catches 41% of the plans with torsion > 1.5 and flags 26% of those at or below 1.5.
- Plans that pass the eccentricity check but exceed 1.5: 887; flagged flexible: 756 (85%).
- footprint slab: 4259 plans, flexible 38%, torsion > 1.5 33%.
- hull fallback: 307 plans, flexible 43%, torsion > 1.5 37%.

**published system: torsion ratio by r / l_s**

| r / l_s | plans | torsion > 1.5 (acc. ecc.) | median torsion ratio |
|---|---|---|---|
| < 0.6 | 244 | 81% | 1.81 |
| 0.6–0.8 | 515 | 52% | 1.52 |
| 0.8–1.0 | 805 | 37% | 1.41 |
| 1.0–1.2 | 1032 | 21% | 1.32 |
| ≥ 1.2 | 1971 | 4% | 1.24 |

- AUC of r / l_s for torsion > 1.5: 0.841 (flexural t L^3 stiffness: 0.804; flexible by it 50%, of plans at or below 1.5 39%).

- Of the 1050 plans with torsion > 1.5, 759 (72%) are flagged flexible; 805 of 3517 plans at or below 1.5 are flagged (23%).
- Torsionally regular plans with torsion > 1.5: 28 of 2038 (1%).
- For comparison, the heuristic eccentricity check (warn or fail) catches 89% of the plans with torsion > 1.5 and flags 66% of those at or below 1.5.
- Plans that pass the eccentricity check but exceed 1.5: 112; flagged flexible: 98 (88%).

Paired (4566 plans): flexible in both 781, new only 976, published only 782, neither 2027.
