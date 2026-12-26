"""CLI smoke tests for demo, audit, train, and score subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from netflow_ids.cli import main


def test_cli_demo_smoke(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "demo_out"
    rc = main(["demo", "--output-dir", str(out_dir), "--top-k", "5"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "Leakage Audit" in captured.out
    assert "XGBoost" in captured.out
    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.html").exists()

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert len(report["alerts"]) == 5
    assert any(r["strategy"] == "temporal_host" and r["is_leak_free"] for r in report["leakage_audit"])


def test_cli_audit_json(capsys) -> None:
    rc = main(["audit", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2
    assert {r["strategy"] for r in rows} == {"naive_random", "temporal_host"}


def test_cli_train_and_score_roundtrip(tmp_path: Path) -> None:
    model_path = tmp_path / "ids.joblib"
    score_dir = tmp_path / "score_out"

    assert main(["train", "--model-out", str(model_path)]) == 0
    assert model_path.exists()

    assert main(["score", "--model", str(model_path), "--output-dir", str(score_dir), "--top-k", "4"]) == 0
    assert (score_dir / "alerts.json").exists()
    assert (score_dir / "report.html").exists()


def test_cli_missing_file_returns_nonzero(capsys) -> None:
    rc = main(["audit", "--data", "nonexistent_flows.csv"])
    assert rc == 1
    assert "error:" in capsys.readouterr().err
