# Outputs and scripts of the first submission

Kept for the record. The revised paper does not use these outputs; its own are in [`../experiments`](../experiments/README.md).
Table and section numbers in these files follow the first submission.

`outputs/`

| File | Content |
|---|---|
| `numbers.json` | the numbers and tables of the text |
| `figdata.json` | figure data |
| `msd_per_plan.csv`, `msd_onmask.csv`, `msd_gallery_selection.json` | the MSD sweep: per-plan scores, checks and solver results |
| `solve_ten_plans.jsonl`, `solve_msd150_without_connectivity.jsonl` | OpenSees results |

The MSD models of that version were built at about half the true scale, because the drawing scale was estimated from the wall
thickness. The revised corpus runs use the true scale.

`analysis/` holds the scripts as they were run. Only the local folders were replaced by `C:\path\to\…`; set `ROOT` and `SCR`
at the top of a script before running it. `analysis/paper/msd_worker.py` ran the MSD sweep, whose vectorized plans the
revised corpus runs also start from; `analysis/paper/aggregate.py` wrote `numbers.json`. The other scripts wrote JSON files
that are not in the repository (among them the outputs behind Tables S16–S18 of the revised Online Resource 1).

`splits/eval_plans_10.txt` names the ten evaluation drawings of that version. They are not redistributed.
