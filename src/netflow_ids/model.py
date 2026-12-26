"""Baseline and gradient-boosted IDS models with leak-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from netflow_ids.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from netflow_ids.metrics import calibrate_threshold_at_fpr
from netflow_ids.splits import temporal_validation_split


@dataclass
class TrainedBundle:
    """Persisted model pipeline and validation-calibrated FPR thresholds."""

    model_name: str
    pipeline: Pipeline
    threshold_1pct: float
    threshold_01pct: float
    feature_names: list[str]
    seed: int


def build_preprocessor() -> ColumnTransformer:
    """Build deterministic numeric + categorical preprocessor (dense output for SHAP)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_baseline_pipeline(seed: int = 42) -> Pipeline:
    """Logistic Regression baseline with balanced class weights."""
    return Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(seed: int = 42, scale_pos_weight: float = 1.0) -> Pipeline:
    """Gradient-boosted decision tree classifier for tabular NetFlow features."""
    return Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=160,
                    max_depth=5,
                    learning_rate=0.07,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    min_child_weight=3,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _fit_and_calibrate(
    model_name: str,
    pipeline_factory,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_df: pd.DataFrame,
    seed: int,
) -> TrainedBundle:
    """Calibrate FPR thresholds on a chronological inner split, then refit on all train data."""
    fit_idx, val_idx = temporal_validation_split(train_df, val_size=0.2)
    X_fit, y_fit = X_train.iloc[fit_idx], y_train[fit_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]

    cal_pipe = pipeline_factory()
    cal_pipe.fit(X_fit, y_fit)
    val_scores = cal_pipe.predict_proba(X_val)[:, 1]

    thr_1pct = calibrate_threshold_at_fpr(y_val, val_scores, max_fpr=0.01)
    thr_01pct = calibrate_threshold_at_fpr(y_val, val_scores, max_fpr=0.001)

    final_pipe = pipeline_factory()
    final_pipe.fit(X_train, y_train)
    feature_names = list(final_pipe.named_steps["prep"].get_feature_names_out())

    return TrainedBundle(
        model_name=model_name,
        pipeline=final_pipe,
        threshold_1pct=thr_1pct,
        threshold_01pct=thr_01pct,
        feature_names=feature_names,
        seed=seed,
    )


def train_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_df: pd.DataFrame,
    *,
    seed: int = 42,
) -> tuple[TrainedBundle, TrainedBundle]:
    """Train Logistic Regression baseline and XGBoost on the training split."""
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    pos_weight = min(n_neg / n_pos, 10.0)

    baseline = _fit_and_calibrate(
        "LogisticRegression",
        lambda: build_baseline_pipeline(seed=seed),
        X_train,
        y_train,
        train_df,
        seed,
    )
    xgb = _fit_and_calibrate(
        "XGBoost",
        lambda: build_xgboost_pipeline(seed=seed, scale_pos_weight=pos_weight),
        X_train,
        y_train,
        train_df,
        seed,
    )
    return baseline, xgb


def predict_risk_scores(bundle: TrainedBundle, X: pd.DataFrame) -> np.ndarray:
    """Return attack probability scores in [0, 1]."""
    return np.asarray(bundle.pipeline.predict_proba(X)[:, 1], dtype=float)


def save_bundle(bundle: TrainedBundle, path: str | Path) -> Path:
    """Persist a trained model bundle to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_bundle(path: str | Path) -> TrainedBundle:
    """Load a persisted TrainedBundle from disk."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {in_path}")
    bundle = joblib.load(in_path)
    if not isinstance(bundle, TrainedBundle):
        raise TypeError(f"Expected TrainedBundle in {in_path}, got {type(bundle).__name__}")
    return bundle
