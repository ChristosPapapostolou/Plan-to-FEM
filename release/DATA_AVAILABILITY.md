# Data availability

## In this repository

The code, the configuration files, the data splits, the synthetic plan generator with its seeds, the identifiers of the
evaluation plans, the machine-readable outputs of the paper and the graph-network checkpoints. The Stage-1 checkpoint is on
Zenodo (https://doi.org/10.5281/zenodo.23209324) under CC BY-NC-SA 4.0, the licence of CubiCasa5K, on which it was trained.
`checkpoints/checksums.json` lists the SHA-256 of all of them.

## Not redistributed

- **CubiCasa5K** is available at https://zenodo.org/records/2613548 (CC BY-NC-SA 4.0). It is used with its official splits;
  the plans left out are in `splits/cubicasa5k_excluded.csv`. The deployed Stage-1 checkpoint was trained on it.
- **StructGAN** pairs must be obtained from their authors. The drawings used, their building groups and folds are in
  `splits/`.
- **Modified Swiss Dwellings (MSD)** is available from its authors under its own licence. The 4,572 plans used are in
  `splits/msd_plan_ids.txt`.
- **Real project drawings and engineer designs** (ten drawings, five sets of formwork members, one structural report) are
  used with the agreement of their owners or designers. Only model quantities are published here.
