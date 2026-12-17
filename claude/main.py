"""Diabetes outcome prediction with Random Forest and XGBoost.

Pipeline overview
-----------------
1. Load the raw ``Data`` sheet and rescue every valid number that was stored
   as text (quoted values, unit suffixes, comma decimals, the word "zero")
   and every spelling of the outcome label.
2. Remove exact duplicate records. A separate descriptive EDA copy has
   impossible ages and biologically impossible zeros recoded as NaN.
3. Produce four exploratory figures from that EDA copy.
4. For an 80/20 and a 70/30 stratified split, apply the same fixed
   age/zero masks to each partition after splitting, then fit baseline and
   GridSearchCV-tuned Random Forest and XGBoost models inside a scikit-learn
   Pipeline whose first step is a median SimpleImputer with missingness
   indicators, so all imputation statistics come from training rows only.
5. Evaluate every model on the held-out test set, draw confusion matrices,
   convergence curves and feature importances, run a short error analysis
   and save everything to ``figures/`` and ``results_summary.json``.

Run from this folder with ``python3 main.py``.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend so the script runs anywhere

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
DATA_PATH = Path("../data/MLNN_assignment_data_2026A.xlsx")
FIG_DIR = Path("figures")
RESULTS_PATH = Path("results_summary.json")
DPI = 300
PALETTE = "viridis"
TEST_FRACTIONS = {"80_20": 0.20, "70_30": 0.30}
CV_FOLDS = 5

# Raw header (as typed in the workbook) -> tidy name
COLUMN_MAP = {
    "Pregnancies ": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigree",
    " Age ": "Age",
    "Outcome / Target": "Outcome",
}
FEATURES = [name for name in COLUMN_MAP.values() if name != "Outcome"]
TARGET = "Outcome"

# Tokens that mean "no measurement" (compared after strip + lower-case)
MISSING_TOKENS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
# Unit suffixes that wrap otherwise valid numbers
UNIT_PATTERN = re.compile(r"(mg/dl|mmhg|kg/m2)$", flags=re.IGNORECASE)
# Columns where a value of 0 is physiologically impossible
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]
AGE_LIMITS = (0, 120)

POSITIVE_LABELS = {"1", "yes", "pos", "positive", "true"}
NEGATIVE_LABELS = {"0", "no", "neg", "negative", "false"}

# Columns compared in the error analysis
ERROR_FEATURES = ["Glucose", "BMI", "Age", "DiabetesPedigree"]


# ---------------------------------------------------------------------------
# Data loading and cleaning
# ---------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    """Read the ``Data`` sheet exactly as typed.

    Row 1 of the sheet is blank, so the header sits on row 2 (``header=1``).
    ``keep_default_na=False`` stops pandas silently turning tokens such as
    "N/A" or "None" into NaN, so we can count them ourselves.
    """
    raw = pd.read_excel(
        path, sheet_name="Data", header=1, dtype=object, keep_default_na=False
    )
    return raw.rename(columns=COLUMN_MAP)


def parse_number(value: object) -> tuple[float, str]:
    """Convert one raw cell to a float and say how it was handled.

    Returns ``(number, status)`` where status is ``"numeric"`` (already a
    number), ``"rescued"`` (text turned into a number) or ``"missing"``
    (a genuine missing token). Anything else raises, so no value can be
    lost silently.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == -999:
            return np.nan, "missing"
        return float(value), "numeric"

    text = str(value).strip()
    if text.lower() in MISSING_TOKENS:
        return np.nan, "missing"

    cleaned = text.strip('"').strip("'").strip()
    cleaned = UNIT_PATTERN.sub("", cleaned).strip()
    cleaned = cleaned.replace(",", ".")
    if cleaned.lower() == "zero":
        return 0.0, "rescued"
    try:
        return float(cleaned), "rescued"
    except ValueError as err:
        raise ValueError(f"Unrecognised cell value: {value!r}") from err


def parse_label(value: object) -> tuple[int, bool]:
    """Map any of the ten outcome spellings to 0/1.

    Returns ``(label, was_text)``; ``was_text`` is True when the cell was a
    string that had to be interpreted.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value), False
    text = str(value).strip().lower()
    if text in POSITIVE_LABELS:
        return 1, True
    if text in NEGATIVE_LABELS:
        return 0, True
    raise ValueError(f"Unrecognised outcome label: {value!r}")


def parse_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Parse every feature column and the label, counting what happened.

    Also returns a boolean frame marking which cells held a genuine missing
    token, so the same counts can be repeated on the de-duplicated rows.
    """
    parsed = pd.DataFrame(index=raw.index)
    token_mask = pd.DataFrame(index=raw.index)
    report: dict[str, dict] = {}

    for col in FEATURES:
        results = raw[col].map(parse_number)
        parsed[col] = results.map(lambda pair: pair[0]).astype(float)
        status = results.map(lambda pair: pair[1])
        token_mask[col] = status == "missing"
        report[col] = {
            "text_values_rescued": int((status == "rescued").sum()),
            "true_missing_tokens": int((status == "missing").sum()),
        }

    labels = raw[TARGET].map(parse_label)
    parsed[TARGET] = labels.map(lambda pair: pair[0]).astype(int)
    report[TARGET] = {
        "text_values_rescued": int(labels.map(lambda pair: pair[1]).sum()),
        "true_missing_tokens": 0,
    }
    return parsed, report, token_mask


def fixed_value_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Row-local masks for values that cannot be real measurements.

    Zeros in ``ZERO_AS_MISSING`` columns and ages outside ``AGE_LIMITS``.
    Only fixed rules are used, nothing is estimated from the data.
    """
    masks = {col: frame[col] == 0 for col in ZERO_AS_MISSING if col in frame}
    if "Age" in frame:
        low, high = AGE_LIMITS
        masks["Age"] = (frame["Age"] < low) | (frame["Age"] > high)
    return masks


def apply_fixed_masks(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with impossible values set to NaN."""
    masked = frame.copy()
    for col, mask in fixed_value_masks(frame).items():
        masked.loc[mask, col] = np.nan
    return masked


def clean_data(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse and de-duplicate; build a separate masked copy for EDA.

    Returns ``(deduped, df_eda, summary)``. ``deduped`` keeps impossible
    zeros and ages untouched: the modelling path masks them only after
    ``train_test_split``, inside each partition. ``df_eda`` is a
    descriptive copy with the same fixed masks applied, used for plots and
    counts only. No imputation happens here.
    """
    parsed, report, token_mask = parse_frame(raw)
    rows_raw = len(parsed)

    keep = ~parsed.duplicated()
    deduped = parsed[keep].reset_index(drop=True)
    tokens_dedup = token_mask[keep].reset_index(drop=True)
    duplicates_removed = rows_raw - len(deduped)

    df_eda = apply_fixed_masks(deduped)
    masks = fixed_value_masks(deduped)
    for col in FEATURES:
        mask = masks.get(col, pd.Series(False, index=deduped.index))
        # Zeros before de-duplication, kept for traceability to the raw file
        report[col]["zeros_in_raw_rows"] = int((parsed[col] == 0).sum())
        # Every count below uses the same 768 de-duplicated rows
        report[col]["true_missing_tokens_dedup"] = int(tokens_dedup[col].sum())
        report[col]["zeros_recoded_nan"] = (
            int(mask.sum()) if col in ZERO_AS_MISSING else 0
        )
        report[col]["impossible_values_recoded_nan"] = (
            int(mask.sum()) if col == "Age" else 0
        )
    report["Age"]["impossible_values_found"] = (
        deduped.loc[masks["Age"], "Age"].astype(int).tolist()
    )

    for col in FEATURES + [TARGET]:
        report[col]["final_non_null"] = int(df_eda[col].notna().sum())
    report[TARGET]["true_missing_tokens_dedup"] = 0
    report[TARGET]["zeros_recoded_nan"] = 0
    report[TARGET]["impossible_values_recoded_nan"] = 0

    total_rescued = sum(v["text_values_rescued"] for v in report.values())
    summary = {
        "rows_raw": rows_raw,
        "duplicates_removed": duplicates_removed,
        "rows_after_dedup": len(deduped),
        "masking_note": (
            "Fixed zero/age masks are counted here on the de-duplicated "
            "rows for description; the modelling path applies them after "
            "train_test_split, separately to each partition."
        ),
        "total_text_values_rescued": total_rescued,
        "per_column": report,
        "class_counts": {
            str(k): int(v) for k, v in deduped[TARGET].value_counts().items()
        },
    }
    return deduped, df_eda, summary


def print_cleaning_summary(summary: dict) -> None:
    """Print the per-column cleaning table to the console."""
    columns = [
        "text_values_rescued",
        "true_missing_tokens",
        "true_missing_tokens_dedup",
        "zeros_recoded_nan",
        "impossible_values_recoded_nan",
        "final_non_null",
    ]
    table = pd.DataFrame(
        {
            col: {k: stats[k] for k in columns}
            for col, stats in summary["per_column"].items()
        }
    ).T.astype(int)
    print("\n=== Cleaning summary ===")
    print(table.to_string())
    print(
        f"Rows: {summary['rows_raw']} raw -> "
        f"{summary['rows_after_dedup']} after removing "
        f"{summary['duplicates_removed']} exact duplicates"
    )
    print(f"Total text values rescued: {summary['total_text_values_rescued']}")
    print(f"Class counts: {summary['class_counts']}")


# ---------------------------------------------------------------------------
# Exploratory figures
# ---------------------------------------------------------------------------
def save_figure(fig: plt.Figure, name: str) -> str:
    """Save a figure at 300 DPI into ``figures/`` and close it."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_class_balance(df: pd.DataFrame) -> str:
    """Bar chart of class counts labelled with percentages."""
    counts = df[TARGET].value_counts().sort_index()
    colours = sns.color_palette(PALETTE, 2)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(
        ["Non-diabetic (0)", "Diabetic (1)"], counts.values, color=colours
    )
    for bar, count in zip(bars, counts.values):
        ax.annotate(
            f"{count} ({count / counts.sum():.1%})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_ylabel("Number of patients")
    ax.set_title(f"Outcome class balance (n = {counts.sum()})")
    ax.set_ylim(0, counts.max() * 1.15)
    return save_figure(fig, "eda_1_class_balance.png")


def plot_kde_grid(df: pd.DataFrame) -> str:
    """KDE of each feature with the two outcome classes overlaid."""
    colours = sns.color_palette(PALETTE, 2)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), FEATURES):
        for label, colour in zip([0, 1], colours):
            values = df.loc[df[TARGET] == label, col].dropna()
            sns.kdeplot(
                values,
                ax=ax,
                fill=True,
                alpha=0.35,
                color=colour,
                label="Diabetic" if label else "Non-diabetic",
            )
        ax.set_title(col)
        ax.set_xlabel(col)
    axes[0, 0].legend(title="Outcome")
    fig.suptitle(
        "Feature distributions by outcome (NaNs excluded)", fontsize=14
    )
    fig.tight_layout()
    return save_figure(fig, "eda_2_kde_by_outcome.png")


def plot_correlation(df: pd.DataFrame) -> str:
    """Annotated Pearson correlation heatmap (pairwise complete rows)."""
    corr = df[FEATURES + [TARGET]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=PALETTE,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Pearson correlation matrix (cleaned data)")
    return save_figure(fig, "eda_3_pearson_heatmap.png")


def plot_missing_audit(summary: dict) -> str:
    """Per-feature bars: missing tokens vs zeros/impossible values -> NaN.

    Both bar series are counted on the same de-duplicated rows, so the
    bars are directly comparable.
    """
    per_col = summary["per_column"]
    n_rows = summary["rows_after_dedup"]
    tokens = [per_col[c]["true_missing_tokens_dedup"] for c in FEATURES]
    recoded = [
        per_col[c]["zeros_recoded_nan"]
        + per_col[c]["impossible_values_recoded_nan"]
        for c in FEATURES
    ]
    colours = sns.color_palette(PALETTE, 2)
    x = np.arange(len(FEATURES))
    width = 0.4
    fig, ax = plt.subplots(figsize=(11, 5))
    for offset, values, colour, label in [
        (-width / 2, tokens, colours[0], "Missing tokens"),
        (
            width / 2,
            recoded,
            colours[1],
            "Zeros / impossible values recoded as NaN",
        ),
    ]:
        bars = ax.bar(x + offset, values, width, color=colour, label=label)
        ax.bar_label(bars, fontsize=9)
    ax.set_xticks(x, FEATURES, rotation=20)
    ax.set_ylabel("Number of cells")
    ax.set_title(
        "Source of missing values per feature "
        f"(both series on the same n = {n_rows} de-duplicated rows)"
    )
    ax.legend()
    return save_figure(fig, "eda_4_missing_vs_zero_audit.png")


# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
def make_pipeline(model) -> Pipeline:
    """Median imputer with missing indicators followed by the classifier."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", model),
        ]
    )


def base_models() -> dict:
    """Untuned (library default) Random Forest and XGBoost."""
    return {
        "RandomForest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "XGBoost": XGBClassifier(
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=1,
            tree_method="hist",
        ),
    }


PARAM_GRIDS = {
    "RandomForest": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2, 3, 5],
        "model__n_estimators": [100, 300],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.7, 1.0],
    },
}


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """Full metric suite used throughout the project."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=2),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def evaluate(pipe: Pipeline, X, y) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return metrics, predictions and confusion matrix for one data set."""
    y_pred = pipe.predict(X)
    y_prob = pipe.predict_proba(X)[:, 1]
    metrics = {
        k: round(float(v), 4)
        for k, v in compute_metrics(y, y_pred, y_prob).items()
    }
    return metrics, y_pred, confusion_matrix(y, y_pred, labels=[0, 1])


def tidy_params(params: dict) -> dict:
    """Strip the ``model__`` prefix and make values JSON friendly."""
    return {k.replace("model__", ""): v for k, v in params.items()}


def run_split(df: pd.DataFrame, split_name: str, test_size: float) -> dict:
    """Split, fit baseline + tuned models and evaluate on the test set.

    The split happens first. The fixed zero/age masks are then applied to
    each partition separately, and the imputer is only ever fitted inside
    the Pipeline on training rows (or CV training folds).
    """
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED
    )
    X_train = apply_fixed_masks(X_train)
    X_test = apply_fixed_masks(X_test)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    out = {
        "shapes": {
            "X_train": list(X_train.shape),
            "X_test": list(X_test.shape),
            "train_class_counts": {
                str(k): int(v)
                for k, v in y_train.value_counts().sort_index().items()
            },
            "test_class_counts": {
                str(k): int(v)
                for k, v in y_test.value_counts().sort_index().items()
            },
        },
        "models": {},
        "_data": (X_train, X_test, y_train, y_test),
        "_fitted": {},
    }
    print(
        f"\n=== Split {split_name.replace('_', '/')} : "
        f"train {X_train.shape}, test {X_test.shape} ==="
    )

    for name, estimator in base_models().items():
        # Baseline: library defaults
        baseline = make_pipeline(clone(estimator)).fit(X_train, y_train)
        base_test, _, base_cm = evaluate(baseline, X_test, y_test)
        base_train, _, _ = evaluate(baseline, X_train, y_train)

        # Tuned: exhaustive grid, 5-fold stratified CV, F1 scoring
        search = GridSearchCV(
            make_pipeline(clone(estimator)),
            PARAM_GRIDS[name],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        search.fit(X_train, y_train)
        tuned = search.best_estimator_
        tuned_test, tuned_pred, tuned_cm = evaluate(tuned, X_test, y_test)
        tuned_train, _, _ = evaluate(tuned, X_train, y_train)
        best_idx = search.best_index_

        out["models"][name] = {
            "baseline": {
                "hyperparameters": "library defaults",
                "train_metrics": base_train,
                "test_metrics": base_test,
                "confusion_matrix": base_cm.tolist(),
            },
            "tuned": {
                "best_hyperparameters": tidy_params(search.best_params_),
                "grid_size": len(search.cv_results_["params"]),
                "cv_mean_f1": round(float(search.best_score_), 4),
                "cv_std_f1": round(
                    float(search.cv_results_["std_test_score"][best_idx]), 4
                ),
                "cv_mean_train_f1": round(
                    float(search.cv_results_["mean_train_score"][best_idx]), 4
                ),
                "train_metrics": tuned_train,
                "test_metrics": tuned_test,
                "confusion_matrix": tuned_cm.tolist(),
            },
        }
        out["_fitted"][name] = {
            "baseline": baseline,
            "tuned": tuned,
            "tuned_pred": tuned_pred,
        }

        print(f"{name}: best {tidy_params(search.best_params_)}")
        print(
            f"  CV F1 {search.best_score_:.4f} | train F1 "
            f"{tuned_train['f1']:.4f} | test F1 {tuned_test['f1']:.4f} | "
            f"test recall {tuned_test['recall']:.4f} "
            f"(baseline test F1 {base_test['f1']:.4f}, "
            f"train F1 {base_train['f1']:.4f})"
        )
    return out


# ---------------------------------------------------------------------------
# Evaluation figures
# ---------------------------------------------------------------------------
def plot_confusion_matrices(split_results: dict, stage: str) -> str:
    """2 x 2 grid: (RF, XGB) x (80/20, 70/30) confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, (split_name, res) in enumerate(split_results.items()):
        for col, model in enumerate(["RandomForest", "XGBoost"]):
            cm = np.array(res["models"][model][stage]["confusion_matrix"])
            ax = axes[row, col]
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=PALETTE,
                cbar=False,
                ax=ax,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                annot_kws={"size": 14},
            )
            ax.set_title(
                f"{stage.title()} {model} | split "
                f"{split_name.replace('_', '/')}"
            )
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
    fig.tight_layout()
    return save_figure(fig, f"confusion_matrices_{stage}.png")


def inner_validation_split(X_train, y_train):
    """Carve a stratified validation set out of the training rows only.

    Used for the convergence curves so the test set is never looked at.
    The imputer is fitted on the inner-training rows.
    """
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED
    )
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    return (
        imputer.fit_transform(X_fit),
        imputer.transform(X_val),
        y_fit,
        y_val,
    )


def xgb_convergence(split_results: dict) -> tuple[str, dict]:
    """XGBoost train vs validation log-loss per boosting round."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    colours = sns.color_palette(PALETTE, 2)
    curves = {}
    for ax, (split_name, res) in zip(axes, split_results.items()):
        X_train, _, y_train, _ = res["_data"]
        X_fit, X_val, y_fit, y_val = inner_validation_split(X_train, y_train)
        params = res["models"]["XGBoost"]["tuned"]["best_hyperparameters"]
        model = XGBClassifier(
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=1,
            tree_method="hist",
            **params,
        )
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_fit, y_fit), (X_val, y_val)],
            verbose=False,
        )
        history = model.evals_result()
        train_loss = history["validation_0"]["logloss"]
        val_loss = history["validation_1"]["logloss"]
        rounds = np.arange(1, len(train_loss) + 1)
        ax.plot(rounds, train_loss, color=colours[0], label="Train log-loss")
        ax.plot(
            rounds, val_loss, color=colours[1], label="Validation log-loss"
        )
        best_round = int(np.argmin(val_loss)) + 1
        ax.axvline(
            best_round,
            ls="--",
            color="grey",
            label=f"Min val loss @ round {best_round}",
        )
        ax.set_title(f"XGBoost (tuned) | split {split_name.replace('_', '/')}")
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("Log-loss")
        ax.legend()
        curves[split_name] = {
            "final_train_logloss": round(float(train_loss[-1]), 4),
            "final_val_logloss": round(float(val_loss[-1]), 4),
            "min_val_logloss": round(float(min(val_loss)), 4),
            "round_of_min_val_logloss": best_round,
            "n_rounds": len(train_loss),
        }
    fig.suptitle("XGBoost convergence (validation = 20% of training split)")
    fig.tight_layout()
    return save_figure(fig, "convergence_xgboost_logloss.png"), curves


def rf_convergence(split_results: dict) -> tuple[str, dict]:
    """Random Forest OOB error and validation F1 as trees are added."""
    tree_counts = [25, 50, 75, 100, 150, 200, 300, 400, 500]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colours = sns.color_palette(PALETTE, 2)
    curves = {}
    for ax, (split_name, res) in zip(axes, split_results.items()):
        X_train, _, y_train, _ = res["_data"]
        X_fit, X_val, y_fit, y_val = inner_validation_split(X_train, y_train)
        params = dict(
            res["models"]["RandomForest"]["tuned"]["best_hyperparameters"]
        )
        params.pop("n_estimators")
        forest = RandomForestClassifier(
            random_state=SEED,
            oob_score=True,
            warm_start=True,
            n_jobs=1,
            **params,
        )
        oob_error, val_f1 = [], []
        for n_trees in tree_counts:
            forest.set_params(n_estimators=n_trees)
            with warnings.catch_warnings():
                # Tiny forests can leave a few rows without OOB votes
                warnings.filterwarnings("ignore", message="Some inputs do not")
                forest.fit(X_fit, y_fit)  # warm_start adds trees incrementally
            oob_error.append(1 - forest.oob_score_)
            val_f1.append(f1_score(y_val, forest.predict(X_val)))
        ax.plot(
            tree_counts,
            oob_error,
            "o-",
            color=colours[0],
            label="OOB error (inner train)",
        )
        ax.set_xlabel("Number of trees (n_estimators)")
        ax.set_ylabel("OOB error")
        twin = ax.twinx()
        twin.plot(
            tree_counts, val_f1, "s--", color=colours[1], label="Validation F1"
        )
        twin.set_ylabel("Validation F1")
        twin.grid(False)  # avoid a second, misaligned grid
        handles = ax.get_legend_handles_labels()
        twin_handles = twin.get_legend_handles_labels()
        ax.legend(
            handles[0] + twin_handles[0],
            handles[1] + twin_handles[1],
            loc="center right",
        )
        ax.set_title(
            f"Random Forest (tuned) | split {split_name.replace('_', '/')}"
        )
        curves[split_name] = {
            "n_estimators": tree_counts,
            "oob_error": [round(float(v), 4) for v in oob_error],
            "validation_f1": [round(float(v), 4) for v in val_f1],
        }
    fig.suptitle(
        "Random Forest convergence (validation = 20% of training split)"
    )
    fig.tight_layout()
    return save_figure(fig, "convergence_random_forest.png"), curves


def feature_importances(split_results: dict) -> tuple[list, dict]:
    """Bar charts of tuned-model importances, one figure per model."""
    paths, importances = [], {}
    for model in ["RandomForest", "XGBoost"]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        importances[model] = {}
        for ax, (split_name, res) in zip(axes, split_results.items()):
            pipe = res["_fitted"][model]["tuned"]
            names = pipe.named_steps["impute"].get_feature_names_out(FEATURES)
            names = [n.replace("missingindicator_", "Missing_") for n in names]
            values = pipe.named_steps["model"].feature_importances_
            series = pd.Series(values, index=names).sort_values()
            colours = sns.color_palette(PALETTE, len(series))
            ax.barh(series.index, series.values, color=colours)
            ax.set_xlabel(
                "Impurity importance"
                if model == "RandomForest"
                else "Gain importance (normalised)"
            )
            ax.set_title(
                f"Tuned {model} | split {split_name.replace('_', '/')}"
            )
            importances[model][split_name] = {
                k: round(float(v), 4)
                for k, v in series.sort_values(ascending=False).items()
            }
        fig.tight_layout()
        paths.append(
            save_figure(fig, f"feature_importance_{model.lower()}.png")
        )
    return paths, importances


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def group_feature_stats(rows: pd.DataFrame) -> dict:
    """Row count, observed values and NaN-safe means for one error group.

    A mean is reported only when the feature has at least one observed
    value in the group; otherwise it is ``None`` (``null`` in JSON).
    """
    observed = {f: int(rows[f].notna().sum()) for f in ERROR_FEATURES}
    return {
        "count": len(rows),
        "feature_observed_counts": observed,
        "feature_means": {
            f: round(float(rows[f].mean()), 3) if observed[f] > 0 else None
            for f in ERROR_FEATURES
        },
    }


def error_analysis(split_results: dict) -> dict:
    """Compare FN/FP patients with correct predictions on key features.

    Means use the cleaned (pre-imputation) test values, NaNs ignored.
    """
    analysis = {}
    for split_name, res in split_results.items():
        _, X_test, _, y_test = res["_data"]
        analysis[split_name] = {}
        for model in ["RandomForest", "XGBoost"]:
            pred = res["_fitted"][model]["tuned_pred"]
            truth = y_test.to_numpy()
            groups = {
                "TP": (truth == 1) & (pred == 1),
                "FN": (truth == 1) & (pred == 0),
                "TN": (truth == 0) & (pred == 0),
                "FP": (truth == 0) & (pred == 1),
            }
            analysis[split_name][model] = {
                group: group_feature_stats(X_test.loc[mask])
                for group, mask in groups.items()
            }
    return analysis


def print_error_analysis(analysis: dict) -> None:
    """Console table of the error analysis."""
    print("\n=== Error analysis (tuned models, test set, feature means) ===")
    for split_name, models in analysis.items():
        for model, groups in models.items():
            table = pd.DataFrame(
                {
                    g: {"count": v["count"], **v["feature_means"]}
                    for g, v in groups.items()
                }
            ).T.astype({"count": int})
            print(f"\n{model} | split {split_name.replace('_', '/')}")
            print(table.to_string())


def print_metric_table(split_results: dict) -> pd.DataFrame:
    """One combined test-set metric table for every model and split."""
    rows = []
    for split_name, res in split_results.items():
        for model, stages in res["models"].items():
            for stage in ["baseline", "tuned"]:
                rows.append(
                    {
                        "split": split_name.replace("_", "/"),
                        "model": model,
                        "stage": stage,
                        **stages[stage]["test_metrics"],
                    }
                )
    table = pd.DataFrame(rows)
    print("\n=== Test-set metrics ===")
    print(table.to_string(index=False))
    return table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full workflow end to end."""
    FIG_DIR.mkdir(exist_ok=True)
    np.random.seed(SEED)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    raw = load_raw(DATA_PATH)
    deduped, df_eda, cleaning = clean_data(raw)
    print_cleaning_summary(cleaning)

    # EDA uses the descriptive masked copy; modelling masks after splitting
    figures = [
        plot_class_balance(df_eda),
        plot_kde_grid(df_eda),
        plot_correlation(df_eda),
        plot_missing_audit(cleaning),
    ]

    split_results = {
        name: run_split(deduped, name, size)
        for name, size in TEST_FRACTIONS.items()
    }
    print_metric_table(split_results)

    figures.append(plot_confusion_matrices(split_results, "baseline"))
    figures.append(plot_confusion_matrices(split_results, "tuned"))
    xgb_path, xgb_curves = xgb_convergence(split_results)
    rf_path, rf_curves = rf_convergence(split_results)
    figures += [xgb_path, rf_path]
    fi_paths, importances = feature_importances(split_results)
    figures += fi_paths

    errors = error_analysis(split_results)
    print_error_analysis(errors)

    results = {
        "config": {
            "seed": SEED,
            "splits": {
                k.replace("_", "/"): v for k, v in TEST_FRACTIONS.items()
            },
            "imputation": (
                "SimpleImputer(strategy='median', add_indicator=True) "
                "inside Pipeline, fitted after train_test_split"
            ),
            "tuning": (
                f"GridSearchCV, StratifiedKFold({CV_FOLDS}, shuffle=True, "
                f"random_state={SEED}), scoring='f1'"
            ),
            "param_grids": {m: tidy_params(g) for m, g in PARAM_GRIDS.items()},
            "headline_metrics": ["f1", "recall"],
            "decision_threshold": 0.5,
        },
        "data_cleaning": cleaning,
        "splits": {
            name: {k: v for k, v in res.items() if not k.startswith("_")}
            for name, res in split_results.items()
        },
        "convergence": {"xgboost": xgb_curves, "random_forest": rf_curves},
        "feature_importances": importances,
        "error_analysis": errors,
        "figures": figures,
    }
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, default=str, allow_nan=False)
    )
    print(
        f"\nSaved {len(figures)} figures to {FIG_DIR}/ and results to "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()
