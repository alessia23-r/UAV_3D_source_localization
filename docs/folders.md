# Folders

| Folder | Content | In git |
|---|---|---|
| `src/` | the code: `scene`, `dataset` (ray tracing), `receiver`, `music`, `charting`, `metrics`, `common` | yes |
| `configs/` | defaults: the scenes and flights (`scenarios.json`), the two pipelines (`csi.json`, `feat.json`) | yes |
| `experiments/` | what to try on top of the defaults: the tuning (`tuning.json`) and the calibration grid (`calibration.json`) | yes |
| `slurm/` | the long jobs, for CARA and the spark ([cara.md](cara.md)) | yes |
| `notebooks/` | the notebooks and, in `make/`, the scripts that write them | yes |
| `tests/` | the tests ([tests.md](tests.md)) and their reference files | yes |
| `docs/` | these notes | yes |
| `scenes/` | the built scenes (meshes, `scene.xml`, terrain grid), the sources and the layouts of every flight | yes |
| `data/` | raw files, ray tracing, received files, input matrices | no |
| `results/` | MUSIC4, tuning, final models, figures of the notebooks, logs | no |
| `old/` | the preliminary data, the synthetic city of the first datasets, the experiment files of the screening (`old/experiments/`) | no |
