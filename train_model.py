
import os
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DATA_PATH   = Path("Crop_recommendation.csv")
MODELS_DIR  = Path("models")
REPORTS_DIR = Path("reports")
TARGET_COL  = "label"

RANDOM_STATE = 42
TEST_SIZE    = 0.2
CV_FOLDS     = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("AgriSmart.train")


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the crop recommendation dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    log.info("Loaded dataset: %d rows × %d cols from '%s'", *df.shape, path)

    # Basic validation
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from dataset.")
    if df.isnull().any().any():
        null_counts = df.isnull().sum()[df.isnull().sum() > 0]
        log.warning("Null values detected:\n%s\nDropping affected rows.", null_counts)
        df = df.dropna()

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    log.info("Features: %s", list(X.columns))
    log.info("Classes (%d): %s", y.nunique(), sorted(y.unique()))
    return X, y


def build_models() -> dict[str, Pipeline]:
    """Return a dict of named sklearn Pipelines (scaler + estimator)."""
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=RANDOM_STATE,
            )),
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000,
                C=1.0,
                solver="lbfgs",
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def evaluate(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Fit, score, and return evaluation metrics for one model."""
    log.info("─── Training: %s", name)
    pipeline.fit(X_train, y_train)

    # Hold-out accuracy
    y_pred   = pipeline.predict(X_test)
    holdout  = accuracy_score(y_test, y_pred)

    # Cross-validation on full data
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])
    cv_scores = cross_val_score(pipeline, X_full, y_full, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1)

    log.info("  Hold-out accuracy : %.4f", holdout)
    log.info("  CV accuracy       : %.4f ± %.4f", cv_scores.mean(), cv_scores.std())
    log.info("\n%s", classification_report(y_test, y_pred, zero_division=0))

    return {
        "name":       name,
        "pipeline":   pipeline,
        "y_pred":     y_pred,
        "holdout":    holdout,
        "cv_mean":    cv_scores.mean(),
        "cv_std":     cv_scores.std(),
    }


def plot_confusion_matrix(result: dict, y_test: pd.Series, output_dir: Path) -> None:
    """Save a confusion-matrix PNG for the given result."""
    cm   = confusion_matrix(y_test, result["y_pred"])
    disp = ConfusionMatrixDisplay(cm)
    fig, ax = plt.subplots(figsize=(14, 12))
    disp.plot(ax=ax, colorbar=True, xticks_rotation="vertical")
    ax.set_title(f"AgriSmart – {result['name']} Confusion Matrix\n"
                 f"Accuracy: {result['holdout']:.4f}", fontsize=13)
    fig.tight_layout()
    out = output_dir / f"confusion_matrix_{result['name'].lower()}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Saved confusion matrix → %s", out)


def plot_feature_importance(result: dict, feature_names: list, output_dir: Path) -> None:
    """Save a feature-importance bar chart (tree-based models only)."""
    clf = result["pipeline"].named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return

    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color="seagreen")
    ax.set_title(f"AgriSmart – {result['name']} Feature Importance", fontsize=12)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    out = output_dir / f"feature_importance_{result['name'].lower()}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Saved feature importance → %s", out)


def save_model(pipeline: Pipeline, name: str, output_dir: Path) -> Path:
    """Persist a trained pipeline with joblib."""
    path = output_dir / f"{name.lower()}_model.pkl"
    joblib.dump(pipeline, path)
    log.info("Model saved → %s", path)
    return path


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    ensure_dirs(MODELS_DIR, REPORTS_DIR)

    # 1. Load data
    X, y = load_data(DATA_PATH)

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    log.info("Train: %d  |  Test: %d", len(X_train), len(X_test))

    # 3. Train & evaluate all models
    results = []
    for name, pipeline in build_models().items():
        res = evaluate(name, pipeline, X_train, X_test, y_train, y_test)
        results.append(res)
        plot_confusion_matrix(res, y_test, REPORTS_DIR)
        plot_feature_importance(res, list(X.columns), REPORTS_DIR)

    # 4. Pick best model by CV mean accuracy
    best = max(results, key=lambda r: r["cv_mean"])
    log.info("══ Best model: %s (CV %.4f ± %.4f) ══",
             best["name"], best["cv_mean"], best["cv_std"])

    # 5. Save all models; mark the best
    for res in results:
        save_model(res["pipeline"], res["name"], MODELS_DIR)

    best_path = MODELS_DIR / "crop_model_best.pkl"
    joblib.dump(best["pipeline"], best_path)
    log.info("Best model also saved as → %s", best_path)

    # 6. Summary table
    summary = pd.DataFrame([
        {
            "Model":       r["name"],
            "Hold-out Acc": f"{r['holdout']:.4f}",
            "CV Mean Acc":  f"{r['cv_mean']:.4f}",
            "CV Std":       f"{r['cv_std']:.4f}",
        }
        for r in results
    ])
    log.info("\n%s", summary.to_string(index=False))
    summary.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    log.info("Model comparison report saved → %s", REPORTS_DIR / "model_comparison.csv")


if __name__ == "__main__":
    main()