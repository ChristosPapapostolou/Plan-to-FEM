# FE items on the ten real drawings (eval10, true scale, final code)

Median (min–max) over the ten plans. Storeys per project as in eval10 (house A 2, house B 2, apartment building 3, villas 1; 3.0 m each). `new` = the eval10 true-scale models re-exported with the ACI modulus (export_eval10_models.py), so that variant C isolates EC2. No published system. Variants: see fe_items.py.

## new

| Variant | solved | T1 (s) | T_X | T_Y | max node defl. (mm) | beam mid-span abs. (mm) | beam rel. to chord (mm) | min span/defl | roof drift X (‰) | roof drift Y (‰) | torsion X | torsion Y | wall shear X | coupling beams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_published_check | 10/10 | 0.189 (0.066–0.265) | 0.129 (0.066–0.249) | 0.162 (0.063–0.215) | 0.69 (0.10–1.72) | 3.47 (0.81–7.89) |  | 1406 (287–5665) | 0.107 (0.036–0.367) | 0.131 (0.033–0.184) | 1.20 (1.04–1.81) | 1.19 (1.02–1.56) | 0.965 (0.883–0.990) | 0 |
| B_revision_check | 10/10 | 0.186 (0.065–0.259) | 0.130 (0.065–0.245) | 0.159 (0.061–0.212) | 2.27 (0.57–5.28) | 2.27 (0.57–5.28) | 1.81 (0.44–3.78) | 3009 (1557–9172) | 0.103 (0.034–0.356) | 0.125 (0.031–0.177) | 1.24 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.884–0.990) | 0 |
| C_ec2 | 10/10 | 0.164 (0.057–0.229) | 0.115 (0.057–0.216) | 0.141 (0.054–0.187) | 1.77 (0.45–4.12) | 1.77 (0.45–4.12) | 1.41 (0.34–2.95) | 3857 (1997–11757) | 0.080 (0.027–0.278) | 0.098 (0.024–0.138) | 1.24 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.884–0.990) | 0 |
| D_cracked | 10/10 | 0.260 (0.092–0.365) | 0.183 (0.092–0.345) | 0.223 (0.086–0.230) | 3.96 (0.97–8.80) | 3.96 (0.97–8.80) | 3.50 (0.83–7.12) | 1545 (825–4845) | 0.204 (0.069–0.705) | 0.248 (0.061–0.347) | 1.23 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.882–0.990) | 0 |
| E_ec2_cracked | 10/10 | 0.230 (0.081–0.322) | 0.161 (0.081–0.305) | 0.197 (0.076–0.203) | 3.09 (0.75–6.86) | 3.09 (0.75–6.86) | 2.73 (0.64–5.56) | 1981 (1058–6211) | 0.159 (0.053–0.550) | 0.194 (0.048–0.270) | 1.23 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.882–0.990) | 0 |
| F_acc_ecc | 10/10 | 0.186 (0.065–0.259) | 0.130 (0.065–0.245) | 0.159 (0.061–0.212) | 2.27 (0.57–5.28) | 2.27 (0.57–5.28) | 1.81 (0.44–3.78) | 3009 (1557–9172) | 0.103 (0.034–0.356) | 0.125 (0.031–0.177) | 1.24 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.884–0.990) | 0 |
| G_spandrel_0.9 | 10/10 | 0.186 (0.065–0.259) | 0.130 (0.065–0.245) | 0.159 (0.061–0.212) | 2.27 (0.57–5.28) | 2.27 (0.57–5.28) | 1.81 (0.44–3.78) | 3009 (1557–9172) | 0.103 (0.034–0.356) | 0.125 (0.031–0.177) | 1.24 (1.04–1.81) | 1.32 (1.03–1.55) | 0.965 (0.884–0.990) | 0 |

Accidental eccentricity ±0.05 L (EN 1998-1 4.3.2), torsion ratio d_max / d_centre at roof:

| | X | Y |
|---|---|---|
| without | 1.24 (1.04–1.81) | 1.32 (1.03–1.55) |
| with ±0.05 L (worse sign) | 1.29 (1.07–2.02) | 1.51 (1.08–1.76) |
| edge drift with ±0.05 L (‰) | 0.154 (0.043–0.382) | 0.199 (0.033–0.310) |

Connectivity:

- Interchange file: coordinates carrying more than one node id: 0; adjacent wall-panel pairs 97, of which sharing all common corner nodes 97.
- OpenSees mesh, published check: joints inside an element edge 403 (edges by kind: beam 165).
- OpenSees mesh, revision check (conform): 0 (edges: ); members split at joints 1652, wall nodes added under frame ends 0.
- Ground-storey wall area ratio (structural walls / floor area): X 0.0157 (0.0036–0.0214), Y 0.0135 (0.0109–0.0206); EC8 T1 = 0.05 H^0.75 = 0.192 (0.114–0.260) s.

## published

| Variant | solved | T1 (s) | T_X | T_Y | max node defl. (mm) | beam mid-span abs. (mm) | beam rel. to chord (mm) | min span/defl | roof drift X (‰) | roof drift Y (‰) | torsion X | torsion Y | wall shear X | coupling beams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
## Mesh and beam-subdivision convergence (new models, revision check)

| Shell size | solved | shells | T1 (s) | T1 / T1(0.1875) | roof drift Y (‰) | wall shear X | beam mid-span (mm) | time (s) |
|---|---|---|---|---|---|---|---|---|
| 1.5 m | 10/10 | 38 (10–192) | 0.175 (0.056–0.253) | 0.911 (0.807–0.970) | 0.120 (0.023–0.155) | 0.969 (0.898–0.991) | 2.26 (0.57–5.27) | 0 (0–2) |
| 0.75 m (deployed) | 10/10 | 132 (36–636) | 0.186 (0.065–0.259) | 0.972 (0.934–0.989) | 0.125 (0.031–0.177) | 0.965 (0.884–0.990) | 2.27 (0.57–5.28) | 1 (0–4) |
| 0.375 m | 10/10 | 464 (136–2400) | 0.190 (0.069–0.261) | 0.992 (0.985–0.997) | 0.128 (0.034–0.184) | 0.964 (0.879–0.990) | 2.28 (0.57–5.28) | 1 (0–10) |
| 0.1875 m | 10/10 | 1712 (528–9072) | 0.191 (0.070–0.262) | 1.000 (1.000–1.000) | 0.128 (0.035–0.187) | 0.963 (0.877–0.990) | 2.28 (0.57–5.29) | 4 (1–35) |

Beam elements: 4 per beam → beam mid-span 2.27 (0.57–5.28) mm; 8 per beam → 2.34 (0.58–5.35) mm.
