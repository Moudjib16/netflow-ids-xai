"""Tests for FPR threshold calibration, SOC metrics, and model persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from netflow_ids.data import load_flows
from netflow_ids.metrics import (
    calibrate_threshold_at_fpr,
    evaluate_at_operating_point,
    evaluate_soc_metrics,
)
from netflow_ids.model import load_bundle, predict_risk_scores, save_bundle, train_models
from netflow_ids.splits import temporal_host_split


@pytest.mark.parametrize("target_fpr", [0.001, 0.01, 0.05])
def test_fpr_threshold_calibration_respects_budget(target_fpr: float) -> None:
    rng = np.random.default_rng(123)
    y_true = np.array([0] * 2000 + [1] * 200)
    y_score = np.concatenate([rng.beta(1.5, 8.0, size=2000), rng.beta(6.0, 2.0, size=200)])

    tau = calibrate_threshold_at_fpr(y_true, y_score, max_fpr=target_fpr)
    op = evaluate_at_operating_point(y_true, y_score, target_fpr=target_fpr, threshold=tau)

    assert op.actual_fpr <= target_fpr + 1e-12
    assert op.recall > 0.0


def test_model_training_soc_metrics_and_bundle_roundtrip(tmp_path: Path) -> None:
    ds = load_flows(n_sample_flows=2500, seed=42)
    split = temporal_host_split(ds.df, test_size=0.25, seed=42)

    lr_bundle, xgb_bundle = train_models(
        ds.X.iloc[split.train_idx],
        ds.y[split.train_idx],
        ds.df.iloc[split.train_idx],
        seed=42,
    )

    X_test = ds.X.iloc[split.test_idx]
    y_test = ds.y[split.test_idx]
    cat_test = ds.attack_cat[split.test_idx]

    xgb_scores = predict_risk_scores(xgb_bundle, X_test)
    ev = evaluate_soc_metrics(xgb_bundle.model_name, y_test, xgb_scores, cat_test)

    assert 0.5 < ev.pr_auc <= 1.0
    assert ev.op_1pct.actual_fpr <= 0.01 + 1e-12
    assert ev.op_01pct.actual_fpr <= 0.001 + 1e-12
    assert set(ev.per_family_recall_1pct.keys()) == {"DoS", "Recon", "BruteForce", "Exfiltration"}

    bundle_path = save_bundle(xgb_bundle, tmp_path / "model.joblib")
    reloaded = load_bundle(bundle_path)
    np.testing.assert_allclose(predict_risk_scores(reloaded, X_test), xgb_scores)
    assert reloaded.threshold_1pct == xgb_bundle.threshold_1pct
    assert lr_bundle.model_name == "LogisticRegression"
