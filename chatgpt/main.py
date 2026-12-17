"""Reproduce the diabetes experiments from the source workbook."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "../data/MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SEED = 42
HEADERS = {
    "Pregnancies": "pregnancies",
    "glucose_level (mg/dL)": "glucose",
    "Blood Pressure": "blood_pressure",
    "SKIN_THICKNESS": "skin_thickness",
    "Insulin (mu U/ml)": "insulin",
    "BMI": "bmi",
    "Diabetes_Pedigree_Func": "diabetes_pedigree",
    "Age": "age",
    "Outcome / Target": "outcome",
}
LABELS = {
    "pregnancies": "Pregnancies (count)",
    "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)",
    "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (µU/mL)",
    "bmi": "BMI (kg/m²)",
    "diabetes_pedigree": "Diabetes pedigree function",
    "age": "Age (years)",
}
ZERO_COLUMNS = [
    "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi",
]
MISSING = {"", "?", "n/a", "missing", "null", "none"}
TARGETS = dict.fromkeys(("1", "positive", "pos", "yes", "true"), 1)
TARGETS.update(dict.fromkeys(("0", "negative", "neg", "no", "false"), 0))
COLORS = [plt.get_cmap("viridis")(value) for value in (0.20, 0.72)]
GRIDS = {
    "random_forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 4, 8],
    },
    "xgboost": {
        "model__n_estimators": [75, 150],
        "model__max_depth": [2, 4, 6],
        "model__learning_rate": [0.03, 0.10],
        "model__subsample": [0.80, 1.00],
    },
}


def load_workbook():
    """Read the real header and keep the original cell types and tokens."""
    frame = pd.read_excel(
        WORKBOOK, sheet_name="Data", header=1, keep_default_na=False
    )
    frame.columns = frame.columns.str.strip()
    return frame.rename(columns=HEADERS).loc[:, list(HEADERS.values())]


def parse_cell(value, column):
    """Normalise known encodings and reject unexpected values."""
    if column == "outcome":
        return TARGETS[str(value).strip().lower()]
    if not isinstance(value, str):
        return float(value)
    token = value.strip().lower()
    if token in MISSING or (column == "blood_pressure" and token == "-999"):
        return np.nan
    if token == "zero":
        return 0.0
    for suffix in (" mg/dl", " mmhg", " kg/m2"):
        token = token.removesuffix(suffix)
    return float(token.strip('"').replace(",", "."))


def class_counts(series):
    """Return JSON-ready counts keyed by the class labels."""
    counts = series.value_counts()
    return {str(key): int(value) for key, value in counts.items()}


def clean(frame):
    """Audit text recovery before removing duplicate normalised records."""
    parsed = pd.DataFrame(index=frame.index)
    audit = {}
    for column in frame:
        parsed[column] = frame[column].map(
            lambda value: parse_cell(value, column)
        )
        text = frame[column].map(lambda value: isinstance(value, str))
        audit[column] = {
            "recovered": int((text & parsed[column].notna()).sum()),
            "true_missing_raw": int(parsed[column].isna().sum()),
        }
    unique = parsed.drop_duplicates().reset_index(drop=True)
    for column in unique:
        audit[column]["true_missing_unique"] = int(unique[column].isna().sum())
        audit[column]["biological_zeros_raw"] = (
            int(parsed[column].eq(0).sum()) if column in ZERO_COLUMNS else 0
        )
        audit[column]["biological_zeros_unique"] = (
            int(unique[column].eq(0).sum()) if column in ZERO_COLUMNS else 0
        )
    return unique, {
        "raw_rows": len(frame),
        "rows_after_deduplication": len(unique),
        "duplicates_removed": len(frame) - len(unique),
        "recovered_total": sum(item["recovered"] for item in audit.values()),
        "audit_by_column": audit,
        "class_counts_raw": class_counts(parsed["outcome"]),
        "class_counts_unique": class_counts(unique["outcome"]),
        "impossible_ages_unique": int(unique["age"].isin([-25, 500]).sum()),
    }


def mask_invalid(frame):
    """Apply fixed biological and age rules to a copy of observed values."""
    masked = frame.copy()
    masked[ZERO_COLUMNS] = masked[ZERO_COLUMNS].replace(0, np.nan)
    masked["age"] = masked["age"].replace([-25, 500], np.nan)
    return masked


def save_figure(figure, name):
    """Save a 300 DPI PNG and close its figure."""
    figure.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_eda(frame, data_summary):
    """Plot descriptive, non-imputed values independently of model fitting."""
    observed = mask_invalid(frame)
    counts = observed["outcome"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bars = ax.bar(["Negative", "Positive"], counts, color=COLORS)
    ax.bar_label(bars, [f"{count / len(frame):.1%}" for count in counts])
    ax.set(title="Class balance after deduplication", ylabel="Records",
           xlabel="Observed outcome", ylim=(0, counts.max() * 1.15))
    save_figure(fig, "eda_class_balance")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for column, ax in zip(LABELS, axes.flat):
        for outcome, label in enumerate(("Negative", "Positive")):
            values = observed.loc[observed["outcome"].eq(outcome), column]
            sns.kdeplot(x=values.dropna(), color=COLORS[outcome], cut=0,
                        label=label, ax=ax)
        ax.set(xlabel=LABELS[column], ylabel="Density")
    axes[0, 0].legend(title="Outcome")
    fig.suptitle("Observed feature distributions by outcome")
    save_figure(fig, "eda_feature_kde")

    names = {**LABELS, "outcome": "Outcome (0/1)"}
    correlation = observed.rename(columns=names).corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    sns.heatmap(correlation, cmap="viridis", vmin=-1, vmax=1, annot=True,
                fmt=".2f", square=True, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Pearson correlations using available pairs")
    save_figure(fig, "eda_pearson_correlation")

    counts = pd.DataFrame(data_summary["audit_by_column"]).T.loc[list(LABELS)]
    counts = counts[["true_missing_unique", "biological_zeros_unique"]]
    counts.columns = ["True missing", "Biological zeros"]
    counts.index = counts.index.map(LABELS)
    ax = counts.plot.barh(color=COLORS, figsize=(9, 5))
    ax.set(title="Missing values and masked biological zeros", xlabel="Cells",
           ylabel="Feature")
    save_figure(ax.figure, "eda_missing_and_zeros")


def make_pipeline(model):
    """Create a fresh trainable preprocessing and classification pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", model),
    ])


def f2_score(y_true, predicted):
    """Compute the positive-class F2 score."""
    return fbeta_score(y_true, predicted, beta=2, zero_division=0)


SCORERS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "f2": make_scorer(f2_score),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "mcc": "matthews_corrcoef",
}
METRICS = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score,
    "f2": f2_score,
    "balanced_accuracy": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
}


def evaluate(pipe, features, target):
    """Score labels at the default threshold and probabilities by rank."""
    predicted = pipe.predict(features)
    probability = pipe.predict_proba(features)[:, 1]
    metrics = {}
    for name, score in METRICS.items():
        threshold_scores = {"precision", "recall", "f1"}
        options = {"zero_division": 0} if name in threshold_scores else {}
        metrics[name] = float(score(target, predicted, **options))
    metrics["roc_auc"] = float(roc_auc_score(target, probability))
    metrics["pr_auc"] = float(average_precision_score(target, probability))
    return metrics


def describe_fit(pipe, folds, train_x, train_y, test_x, test_y):
    """Record fit settings, fold summaries, and train/test metrics."""
    scores = cross_validate(
        pipe, train_x, train_y, cv=folds, scoring=SCORERS, error_score="raise"
    )
    model = pipe.named_steps["model"]
    parameters = model.get_params()
    if isinstance(model, XGBClassifier) and np.isnan(parameters["missing"]):
        parameters["missing"] = "NaN"
    return {
        "hyperparameters": parameters,
        "cv_metrics": {
            name: {
                "mean": float(scores[f"test_{name}"].mean()),
                "std": float(scores[f"test_{name}"].std()),
            }
            for name in SCORERS
        },
        "train_metrics": evaluate(pipe, train_x, train_y),
        "test_metrics": evaluate(pipe, test_x, test_y),
        "confusion_matrix": confusion_matrix(
            test_y, pipe.predict(test_x), labels=[0, 1]
        ).tolist(),
    }


def error_profiles(pipe, test_x, test_y):
    """Compare observed feature means within the four confusion groups."""
    predicted = pipe.predict(test_x)
    profiles = {}
    for name, actual, label in (("TN", 0, 0), ("FP", 0, 1),
                                ("FN", 1, 0), ("TP", 1, 1)):
        rows = test_x.loc[test_y.eq(actual) & (predicted == label)]
        values = rows[["glucose", "bmi", "age"]]
        profiles[name] = {
            "count": len(rows),
            "feature_means": {
                key: float(mean) if pd.notna(mean) else None
                for key, mean in values.mean().items()
            },
            "observed_counts": {
                key: int(n) for key, n in values.count().items()
            },
        }
    return profiles


def plot_evaluation(pipe, result, name, split):
    """Save the held-out confusion matrix and fitted feature importances."""
    title = f"{name.replace('_', ' ').title()} ({split})"
    stem = f"{name}_{split.replace('/', '_')}"
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    sns.heatmap(result["confusion_matrix"], annot=True, fmt="d",
                cmap="viridis",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax, cbar=False)
    ax.set(title=f"{title} test confusion matrix", xlabel="Predicted outcome",
           ylabel="Observed outcome")
    save_figure(fig, f"confusion_{stem}")

    imputer = pipe.named_steps["imputer"]
    model = pipe.named_steps["model"]
    values = pd.Series(model.feature_importances_,
                       index=imputer.get_feature_names_out()).sort_values()
    result["feature_importances"] = {
        feature: float(value) for feature, value in values.items()
    }
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    labels = [LABELS[key] if key in LABELS
              else f"{LABELS[key.removeprefix('missingindicator_')]} missing"
              for key in values.index]
    ax.barh(labels, values, color=COLORS[0])
    kind = "mean decrease in impurity" if name == "random_forest" else "gain"
    ax.set(title=f"{title} feature importance",
           xlabel=f"Relative importance ({kind})")
    save_figure(fig, f"importance_{stem}")


def plot_convergence(pipe, name, split, train_x, train_y):
    """Trace fitted settings on an inner split drawn from training only."""
    fit_x, val_x, fit_y, val_y = train_test_split(
        train_x, train_y, test_size=0.20, stratify=train_y, random_state=SEED
    )
    model = clone(pipe.named_steps["model"])
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    if name == "xgboost":
        imputer = clone(pipe.named_steps["imputer"])
        fit_values = imputer.fit_transform(fit_x)
        val_values = imputer.transform(val_x)
        model.set_params(eval_metric="logloss")
        model.fit(fit_values, fit_y,
                  eval_set=[(fit_values, fit_y), (val_values, val_y)],
                  verbose=False)
        history = model.evals_result()
        for index, label in enumerate(("Inner training", "Inner validation")):
            scores = history[f"validation_{index}"]["logloss"]
            ax.plot(range(1, len(scores) + 1), scores, label=label,
                    color=COLORS[index])
        ax.set(xlabel="Boosting rounds", ylabel="Log loss")
        ax.legend()
    else:
        tree_counts = {10, 25, 50, 75, 100, 150, 200, model.n_estimators}
        diagnostic = clone(pipe).set_params(model__warm_start=True)
        scores = []
        for count in sorted(tree_counts):
            diagnostic.set_params(model__n_estimators=count).fit(fit_x, fit_y)
            scores.append(f1_score(val_y, diagnostic.predict(val_x)))
        ax.plot(sorted(tree_counts), scores, marker="o", color=COLORS[0])
        ax.set(xlabel="Number of trees", ylabel="Inner validation F1")
    ax.set_title(f"{name.replace('_', ' ').title()} convergence ({split})")
    save_figure(fig, f"convergence_{name}_{split.replace('/', '_')}")


def run_split(frame, test_size, split):
    """Split the parsed records before feature masking and model fitting."""
    train_x, test_x, train_y, test_y = train_test_split(
        frame.drop(columns="outcome"), frame["outcome"],
        test_size=test_size, random_state=SEED, stratify=frame["outcome"],
    )
    train_x, test_x = mask_invalid(train_x), mask_invalid(test_x)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    result = {
        "train_shape": list(train_x.shape),
        "test_shape": list(test_x.shape),
        "train_class_counts": class_counts(train_y),
        "test_class_counts": class_counts(test_y),
        "models": {},
    }
    models = {
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "xgboost": XGBClassifier(random_state=SEED, n_jobs=1),
    }
    for name, model in models.items():
        baseline = make_pipeline(model).fit(train_x, train_y)
        search = GridSearchCV(
            make_pipeline(clone(model)), GRIDS[name], scoring="f1", cv=folds,
            error_score="raise",
        )
        search.fit(train_x, train_y)
        args = (folds, train_x, train_y, test_x, test_y)
        tuned = describe_fit(search.best_estimator_, *args)
        tuned["best_params"] = search.best_params_
        tuned["grid_best_cv_f1"] = float(search.best_score_)
        tuned["test_error_profiles"] = error_profiles(
            search.best_estimator_, test_x, test_y
        )
        plot_evaluation(search.best_estimator_, tuned, name, split)
        plot_convergence(search.best_estimator_, name, split, train_x, train_y)
        result["models"][name] = {
            "baseline": describe_fit(baseline, *args),
            "tuned": tuned,
        }
        print(f"{split} {name} best parameters: {search.best_params_}")
    return result


def main():
    """Run both experiments, save outputs, and print audit and test tables."""
    sns.set_theme(style="whitegrid")
    FIGURES.mkdir(exist_ok=True)
    frame, data_summary = clean(load_workbook())
    print(f"Recovered {data_summary['recovered_total']} text cells")
    print(f"Removed {data_summary['duplicates_removed']} duplicates")
    print(f"Remaining rows: {len(frame)}")
    print(pd.DataFrame(data_summary["audit_by_column"]).T.to_string())
    splits = {
        split: run_split(frame, test_size, split)
        for split, test_size in (("80/20", 0.20), ("70/30", 0.30))
    }
    plot_eda(frame, data_summary)
    summary = {
        "seed": SEED,
        "cv_folds": 5,
        "selection_metric": "f1",
        "pr_auc_definition": "average precision",
        "data": data_summary,
        "splits": splits,
    }
    (ROOT / "results_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = []
    for split, result in splits.items():
        for name, variants in result["models"].items():
            tuned = variants["tuned"]
            rows.append({"split": split, "model": name,
                         "cv_f1": tuned["grid_best_cv_f1"],
                         **tuned["test_metrics"]})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="{:.4f}".format))
    print("Saved results_summary.json and 16 PNG figures in figures/")


if __name__ == "__main__":
    main()
