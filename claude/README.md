# Diabetes prediction: Random Forest vs XGBoost (Claude lane)

One script, `main.py`, cleans `MLNN_assignment_data_2026A.xlsx`, explores it,
trains baseline and tuned Random Forest and XGBoost models on an 80/20 and a
70/30 stratified split, and writes every figure and metric to disk.

## How to reproduce

```bash
cd repo/claude
python3 -m pip install -r requirements.txt
python3 main.py
```

The script reads `../data/MLNN_assignment_data_2026A.xlsx` and takes about
30 seconds on a laptop (grid searches run in parallel). Seed 42 is fixed
everywhere, so repeated runs give identical numbers. Tested with Python 3.12.

## What the script does

1. **Parsing.** Reads the `Data` sheet with header on row 2 and
   `keep_default_na=False`, so tokens such as `N/A` and `None` are counted
   rather than silently dropped. Quoted numbers, `mg/dL`, `mmHg` and `kg/m2`
   suffixes, comma decimals and the word `zero` are converted to numbers
   (722 text values rescued, including 326 outcome labels written as text).
   Only `?`, `N/A`, `n/a`, `null`, `None`, `missing` and `-999` count as
   missing.
2. **Deduplication & EDA.** Removes 8 exact duplicates (776 to 768 rows) and creates a separate descriptive EDA copy where impossible ages (500, -25) and biological zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are recoded to NaN on the shared 768-row population. Nothing is imputed on the modelling frame.
3. **EDA.** Four figures (see below).
4. **Modelling.** For each split, `train_test_split(stratify=y, random_state=42)` runs first, and fixed impossible-age and biological-zero masks are applied separately to `X_train` and `X_test`. Every model is a `Pipeline` of
   `SimpleImputer(strategy="median", add_indicator=True)` followed by the
   classifier, so medians and missing flags are learnt from training rows
   (or CV training folds) only. Baselines use library defaults; tuned models
   come from `GridSearchCV` with 5-fold `StratifiedKFold` and F1 scoring
   (48 combinations per model).
5. **Evaluation.** Accuracy, precision, recall, F1, F2, ROC-AUC, PR-AUC,
   balanced accuracy and MCC on the test set, confusion matrices,
   convergence curves, feature importances and an FN/FP error analysis.
   Convergence curves use a validation set carved from the training split,
   so the test set is never used for anything except final scoring.

## Outputs

| File | Content |
| --- | --- |
| `figures/eda_1_class_balance.png` | Class counts with percentages |
| `figures/eda_2_kde_by_outcome.png` | KDE of each feature by outcome |
| `figures/eda_3_pearson_heatmap.png` | Annotated Pearson correlation heatmap |
| `figures/eda_4_missing_vs_zero_audit.png` | Missing tokens vs zeros recoded as NaN |
| `figures/confusion_matrices_baseline.png` | Baseline RF and XGBoost, both splits |
| `figures/confusion_matrices_tuned.png` | Tuned RF and XGBoost, both splits |
| `figures/convergence_xgboost_logloss.png` | XGBoost train vs validation log-loss per round |
| `figures/convergence_random_forest.png` | RF OOB error and validation F1 vs number of trees |
| `figures/feature_importance_randomforest.png` | Tuned RF impurity importances |
| `figures/feature_importance_xgboost.png` | Tuned XGBoost gain importances |
| `results_summary.json` | Cleaning counts, split shapes, grids, best parameters, CV scores, train and test metrics, confusion matrices, convergence values, importances, error analysis |

All figures use the `viridis` palette and are saved at 300 DPI.
