# Pipeline timing

`time_pipeline.py`: 20 plans × 3 repeats, one plan at a time, each stage its own process (interpreter start and imports included). Seconds.

## all (60 runs)

| Stage | median | p25 | p75 | max |
|---|---|---|---|---|
| Stage 1, wall segmentation (CPU) | 21.69 | 21.09 | 22.89 | 26.38 |
|   of which start-up: imports, model, weights | 16.84 | 16.55 | 18.29 | 21.92 |
|   of which segmentation (two forward passes, post-processing) | 3.32 | 3.00 | 3.55 | 3.87 |
| Stage 1 on the GPU (RTX 4050 Laptop), whole process | 21.44 | 20.75 | 22.31 | 26.83 |
|   of which segmentation | 1.18 | 1.01 | 1.38 | 2.21 |
| Stage 2, vectorization | 3.47 | 2.60 | 4.51 | 6.98 |
| Stage 2, consolidation | 1.74 | 1.69 | 1.89 | 2.19 |
| Stages 3–4, graph, grid, GNN, shear-wall selection | 11.97 | 10.99 | 13.72 | 17.49 |
| Stage 5, model assembly and export | 2.15 | 2.04 | 2.26 | 2.68 |
|   of which joint connectivity | 0.06 | 0.03 | 0.14 | 0.20 |
| Model rendering | 2.21 | 2.12 | 2.36 | 2.95 |
| Coherence checks and torsional classification | 0.82 | 0.79 | 0.90 | 1.12 |
| Complete pipeline (CPU) | 44.79 | 42.33 | 47.11 | 54.58 |
| Complete pipeline without rendering | 42.53 | 39.96 | 44.89 | 52.27 |
| OpenSees solve (modal and static), whole process | 2.61 | 2.02 | 4.20 | 5.73 |
|   of which analysis | 2.05 | 1.42 | 3.60 | 5.11 |
| Complete pipeline with the OpenSees solve | 48.05 | 44.88 | 50.96 | 59.30 |
| Python interpreter start (empty process) | 0.08 | 0.07 | 0.08 | 0.19 |

## P01-P10 (30 runs)

| Stage | median | p25 | p75 | max |
|---|---|---|---|---|
| Stage 1, wall segmentation (CPU) | 21.84 | 21.15 | 22.88 | 24.57 |
|   of which start-up: imports, model, weights | 16.92 | 16.54 | 18.21 | 19.77 |
|   of which segmentation (two forward passes, post-processing) | 3.56 | 3.09 | 3.67 | 3.87 |
| Stage 1 on the GPU (RTX 4050 Laptop), whole process | 21.46 | 20.87 | 21.98 | 26.40 |
|   of which segmentation | 1.31 | 1.16 | 1.44 | 2.21 |
| Stage 2, vectorization | 4.56 | 3.54 | 5.00 | 6.98 |
| Stage 2, consolidation | 1.82 | 1.70 | 1.91 | 2.10 |
| Stages 3–4, graph, grid, GNN, shear-wall selection | 12.04 | 11.29 | 13.11 | 15.71 |
| Stage 5, model assembly and export | 2.12 | 2.07 | 2.23 | 2.45 |
|   of which joint connectivity | 0.09 | 0.06 | 0.14 | 0.18 |
| Model rendering | 2.20 | 2.12 | 2.28 | 2.95 |
| Coherence checks and torsional classification | 0.82 | 0.79 | 0.90 | 0.96 |
| Complete pipeline (CPU) | 45.88 | 44.20 | 46.93 | 54.08 |
| Complete pipeline without rendering | 43.56 | 41.71 | 44.75 | 51.87 |
| OpenSees solve (modal and static), whole process | 3.15 | 2.54 | 4.18 | 5.13 |
|   of which analysis | 2.60 | 1.96 | 3.59 | 4.54 |
| Complete pipeline with the OpenSees solve | 48.86 | 47.66 | 50.69 | 58.67 |
| Python interpreter start (empty process) | 0.08 | 0.07 | 0.08 | 0.19 |

## real (30 runs)

| Stage | median | p25 | p75 | max |
|---|---|---|---|---|
| Stage 1, wall segmentation (CPU) | 21.37 | 21.10 | 23.17 | 26.38 |
|   of which start-up: imports, model, weights | 16.78 | 16.57 | 18.50 | 21.92 |
|   of which segmentation (two forward passes, post-processing) | 3.19 | 2.89 | 3.33 | 3.49 |
| Stage 1 on the GPU (RTX 4050 Laptop), whole process | 21.33 | 20.48 | 22.87 | 26.83 |
|   of which segmentation | 1.07 | 0.94 | 1.24 | 2.05 |
| Stage 2, vectorization | 2.57 | 2.18 | 3.33 | 4.16 |
| Stage 2, consolidation | 1.72 | 1.66 | 1.87 | 2.19 |
| Stages 3–4, graph, grid, GNN, shear-wall selection | 11.59 | 10.43 | 13.96 | 17.49 |
| Stage 5, model assembly and export | 2.17 | 1.91 | 2.30 | 2.68 |
|   of which joint connectivity | 0.03 | 0.02 | 0.15 | 0.20 |
| Model rendering | 2.23 | 2.11 | 2.37 | 2.94 |
| Coherence checks and torsional classification | 0.83 | 0.80 | 0.89 | 1.12 |
| Complete pipeline (CPU) | 43.18 | 40.60 | 47.39 | 54.58 |
| Complete pipeline without rendering | 40.55 | 38.50 | 45.09 | 52.27 |
| OpenSees solve (modal and static), whole process | 1.99 | 1.59 | 4.13 | 5.73 |
|   of which analysis | 1.41 | 1.01 | 3.59 | 5.11 |
| Complete pipeline with the OpenSees solve | 45.38 | 42.06 | 52.43 | 59.30 |
| Python interpreter start (empty process) | 0.07 | 0.07 | 0.08 | 0.10 |

Connectivity step as a share of the pipeline: median 0.14%, max 0.46%.
Model size (rep 1): nodes 24–184, frame members 15–198, wall panels 4–51.
