"""Tests for SHAP explanations, deterministic JSON output, and XSS-safe HTML."""

from __future__ import annotations

import math
from pathlib import Path

from netflow_ids.data import load_flows
from netflow_ids.explain import (
    build_report_payload,
    explain_top_alerts,
    render_html_report,
    write_json_report,
)
from netflow_ids.model import predict_risk_scores, train_models
from netflow_ids.splits import temporal_host_split


def test_shap_explanations_are_valid_and_deterministic(tmp_path: Path) -> None:
    ds = load_flows(n_sample_flows=1800, seed=42)
    split = temporal_host_split(ds.df, test_size=0.25, seed=42)
    _, xgb = train_models(
        ds.X.iloc[split.train_idx],
        ds.y[split.train_idx],
        ds.df.iloc[split.train_idx],
        seed=42,
    )

    X_test = ds.X.iloc[split.test_idx]
    df_test = ds.df.iloc[split.test_idx]
    scores = predict_risk_scores(xgb, X_test)

    alerts_a = explain_top_alerts(xgb, X_test, df_test, scores, top_k=5)
    alerts_b = explain_top_alerts(xgb, X_test, df_test, scores, top_k=5)

    assert len(alerts_a) == 5
    for al in alerts_a:
        assert len(al.top_drivers) == 5
        assert all(math.isfinite(d.shap_value) for d in al.top_drivers)
        assert all(d.direction in {"increases risk", "reduces risk"} for d in al.top_drivers)

    p1 = build_report_payload(
        source=ds.source,
        n_raw=ds.n_raw,
        n_duplicates_removed=ds.n_duplicates_removed,
        n_clean=len(ds.df),
        audit_rows=None,
        evaluations=None,
        alerts=alerts_a,
    )
    p2 = build_report_payload(
        source=ds.source,
        n_raw=ds.n_raw,
        n_duplicates_removed=ds.n_duplicates_removed,
        n_clean=len(ds.df),
        audit_rows=None,
        evaluations=None,
        alerts=alerts_b,
    )

    f1 = write_json_report(p1, tmp_path / "r1.json")
    f2 = write_json_report(p2, tmp_path / "r2.json")
    assert f1.read_text(encoding="utf-8") == f2.read_text(encoding="utf-8")


def test_html_report_escapes_xss_and_has_no_external_cdn() -> None:
    payload = {
        "dataset": {
            "source": '<script>alert("src")</script>',
            "n_raw": 10,
            "n_duplicates_removed": 1,
            "n_clean": 9,
        },
        "leakage_audit": [],
        "model_evaluations": [],
        "alerts": [
            {
                "rank": 1,
                "row_index": 0,
                "risk_score": 0.99,
                "flagged_1pct": True,
                "timestamp_iso": "2026-12-20 12:00:00 UTC",
                "src_ip": '<img src=x onerror="alert(1)">',
                "dst_ip": "172.16.0.1",
                "dst_port": 443,
                "attack_cat": "<script>xss()</script>",
                "true_label": 1,
                "base_value": 0.0,
                "top_drivers": [
                    {
                        "feature": "byte_asymmetry",
                        "label": "Byte asymmetry",
                        "description": "Outbound vs inbound",
                        "value": "<b>0.95</b>",
                        "shap_value": 1.23,
                        "direction": "increases risk",
                    }
                ],
            }
        ],
    }

    html_doc = render_html_report(payload)
    assert "<script>" not in html_doc
    assert '<img src=x onerror="alert(1)">' not in html_doc
    assert "&lt;script&gt;xss()&lt;/script&gt;" in html_doc
    assert "http://" not in html_doc
    assert "https://" not in html_doc
