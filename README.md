# Reproducibility & Ground-Truth Audit Archive

This self-contained archive accompanies *"Dissecting Weighting, Topology, and Conformal Gating in Imbalanced Network Intrusion Detection"*.

## Contents
- `paper.pdf` & `supplement.pdf`: Compiled **14-page** *Scientific Reports*-compliant main manuscript (8 display items, 186-word abstract) and **11-page** Supplementary Information (`paper/paper.tex`, `paper/supplement.tex`, `paper/references.bib`).
- `paper/tables/` & `paper/figures/`: Machine-generated LaTeX tables and vector PDF figures (`fig1`–`fig5`).
- `src/`: Frozen training, preprocessing, HPO, and deterministic sampling pipeline (`data_ciciot.py` and `data_botiot.py` use sorted class iteration).
- `dataset_reports/` & `hpo/`: Dataset statistics and frozen Optuna TPE configurations.
- `results/`: Canonical 10-fold experiment logs (`metrics_long.csv`, `config_variant`-tagged `gate.csv`, `routing_trace.csv`, complete `confusion/*.npz` including `7__run7__lgbm__flat__cb__cic_iat.npz`), plus all **14 Kaggle revision & audit bundles** under `results/revision_klogs/` (including `rev2-core-controls`, `rev2-hygiene-conformal`, `rev2-ablation-alloc-cost`).
- `stats/`: Planned comparison outputs (`planned_comparisons_table.csv` with family-wise Holm, global 52-test Holm, and Dietterich 5x2 p-values).
- `scripts/`: Reproducible methods of record (`generate_revised_tables.py`, `generate_rev2_tables.py`, `regenerate_revised_figures.py`, `build_rev2_kernels.py`, `compute_posthoc_audits.py`).
- `requirements.txt` & `env.txt`: Pinned environment matching `env.txt` (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `lightgbm==4.6.0`, `xgboost==2.1.4`, `torch`, `imbalanced-learn`, `optuna`).
- `verify_against_data.py` & `tests/test_conformal_validity.py`: Automated data/statistics auditor and unit test suite.

## Verification & Build
```bash
python verify_against_data.py
python tests/test_conformal_validity.py
cd paper && bash compile_paper.sh
```
