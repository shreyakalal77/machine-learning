# Diabetes classification

Run from this folder with Python 3.12.

```sh
python3 -m pip install -r requirements.txt
python3 main.py
```

The script reads the `Data` sheet in
`../data/MLNN_assignment_data_2026A.xlsx`. It normalises cell values,
audits recovery and removes duplicate records. It then creates stratified
80/20 and 70/30 splits using seed 42. Fixed rules mask biological zeros
and impossible ages after splitting. The median imputer and its
missingness indicators are fitted separately within each training fold.

Each split compares default Random Forest and XGBoost models with
versions tuned using five-fold stratified grid search on F1. Predictions
use the estimators' default decision threshold. PR-AUC is reported as
average precision. Tuned CV scores use the same folds that select the
hyperparameters, so use the held-out metrics to assess performance.

The run produces:

- `results_summary.json` with the cleaning audit, split dimensions,
  model settings, train/CV/test metrics, confusion matrices, feature
  importances and observed test-feature means by prediction outcome.
- `figures/` with four descriptive plots and four each of the confusion
  matrices, convergence plots and feature-importance plots. All are 300
  DPI PNGs. Convergence diagnostics use a validation subset of training
  data. The descriptive plots use the full deduplicated sample without
  imputation.
- Console tables with per-column cleaning counts, best parameters and
  the tuned test metrics.
