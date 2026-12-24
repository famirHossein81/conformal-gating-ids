# Reproducibility & Empirical Audit Archive

This self-contained archive accompanies *"Dissecting Weighting, Topology, and Conformal Gating in Imbalanced Network Intrusion Detection"*.

## Contents
- `paper.pdf` & `supplement.pdf`: Compiled **17-page** *Scientific Reports*-compliant main manuscript (8 display items, <200-word abstract) and **12-page** Supplementary Information (`paper/paper.tex`, `paper/supplement.tex`, `paper/references.bib`, Tables S1–S10).
- `paper/tables/` & `paper/figures/`: Machine-generated LaTeX tables and vector PDF/SVG figures (`fig1`–`fig5`, including Iris-generated editable `fig1_pipeline_schematic.svg`).
- `src/`: Frozen training, preprocessing, HPO, and deterministic sampling pipeline (`data_ciciot.py` and `data_botiot.py` use sorted class iteration).
- `dataset_reports/` & `hpo/`: Dataset statistics and frozen Optuna TPE configurations.
- `results/`: Canonical 10-fold experiment logs (`config_variant`-tagged `gate.csv`, `routing_trace.csv`, complete `confusion/*.npz` including `7__run7__lgbm__flat__cb__cic_iat.npz`), plus **17 Kaggle revision & audit bundles** under `results/revision_klogs/` (including `rev2-core-controls`, `rev2-hygiene-conformal`, `rev2-ablation-alloc-cost`, `rev3-cost-isolated`, `rev3-fair-and-clean`, and `rev4-drift-purged`). Note: raw `results/*/metrics_long.csv` logs (`420.06 MiB` uncompressed) are excluded from Git via `.gitignore` (>100 MB GitHub limit) and archived in Zenodo at https://doi.org/10.5281/zenodo.25597969 (`metrics_long_results.zip`, `27.00 MiB`) for end-to-end `verify_against_data.py` execution.
- `stats/`: Planned comparison outputs (`planned_comparisons_table.csv`), `posthoc_audits.json`, and `code_version_manifest.csv`.
- `scripts/`: Relocatable table/figure generators (`generate_revised_tables.py`, `generate_rev2_tables.py`, `generate_rev3_tables.py`, `generate_rev3_cost_table.py`, `regenerate_revised_figures.py`, `draw_fig1_iris.py`, `compute_posthoc_audits.py`).
- `requirements.txt` & `env.txt`: Pinned environment matching `env.txt` (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==3.4.1`, `torch`, `imbalanced-learn==0.14.2`, `optuna==5.0.0`).
- `verify_against_data.py` & `tests/test_conformal_validity.py`: Automated numerical auditor (Tables 1–3, Table S3 routing, Table S5 isolated cost, Table S8 rev2 controls, Table S10 rev3 controls, bidirectional `gate.csv` parity, citations) and conformal unit tests.

## Version Provenance
- Canonical `results/*/metrics_long.csv` logs combine `b853dba4` and `v4-1793705203` (see `stats/code_version_manifest.csv` and Supplementary Note S3; all within-run H1/H2 pairs share one code version).
- `rev3-cost-isolated` and `rev4-drift-purged` executed against `b853dba4` (archived under `results/revision_klogs/*/src/`); `rev3-fair-and-clean` executed against `v4-1793705203` (archived under `results/revision_klogs/rev3-fair-and-clean/src/`).

## Verification & Build
*(Prerequisite: download and unzip `metrics_long_results.zip` from Zenodo at https://doi.org/10.5281/zenodo.25597969 into the repository root so `results/*/metrics_long.csv` exist locally, since they exceed GitHub's 100 MB limit and are excluded by `.gitignore`.)*
```bash
python scripts/generate_rev3_cost_table.py
python scripts/generate_rev3_tables.py
python verify_against_data.py
python tests/test_conformal_validity.py
cd paper && bash compile_paper.sh
```
