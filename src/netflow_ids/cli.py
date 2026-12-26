"""Command-line interface for netflow-ids-xai."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from netflow_ids import __version__
from netflow_ids.data import load_flows
from netflow_ids.explain import (
    build_report_payload,
    explain_top_alerts,
    write_html_report,
    write_json_report,
)
from netflow_ids.metrics import (
    evaluate_soc_metrics,
    format_family_recall_table,
    format_soc_metrics_table,
)
from netflow_ids.model import (
    build_xgboost_pipeline,
    load_bundle,
    predict_risk_scores,
    save_bundle,
    train_models,
)
from netflow_ids.splits import (
    SplitIndices,
    compare_splits,
    format_leakage_audit_table,
    temporal_host_split,
)


def _run_audit_rows(data_path: str | None, *, test_size: float, seed: int):
    ds = load_flows(data_path, seed=seed)

    def _eval_split(split: SplitIndices) -> tuple[float, float, float]:
        pipe = build_xgboost_pipeline(seed=seed)
        pipe.fit(ds.X.iloc[split.train_idx], ds.y[split.train_idx])
        scores = pipe.predict_proba(ds.X.iloc[split.test_idx])[:, 1]
        ev = evaluate_soc_metrics(
            "XGBoost",
            ds.y[split.test_idx],
            scores,
            ds.attack_cat[split.test_idx],
        )
        return ev.pr_auc, ev.op_1pct.recall, ev.op_01pct.recall

    rows = compare_splits(ds.df, _eval_split, test_size=test_size, seed=seed)
    return ds, rows


def _cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ds, audit_rows = _run_audit_rows(None, test_size=0.25, seed=args.seed)
    split = temporal_host_split(ds.df, test_size=0.25, seed=args.seed)

    lr_bundle, xgb_bundle = train_models(
        ds.X.iloc[split.train_idx],
        ds.y[split.train_idx],
        ds.df.iloc[split.train_idx],
        seed=args.seed,
    )

    X_test = ds.X.iloc[split.test_idx]
    y_test = ds.y[split.test_idx]
    cat_test = ds.attack_cat[split.test_idx]
    df_test = ds.df.iloc[split.test_idx]

    lr_scores = predict_risk_scores(lr_bundle, X_test)
    xgb_scores = predict_risk_scores(xgb_bundle, X_test)

    evaluations = [
        evaluate_soc_metrics(lr_bundle.model_name, y_test, lr_scores, cat_test),
        evaluate_soc_metrics(xgb_bundle.model_name, y_test, xgb_scores, cat_test),
    ]

    alerts = explain_top_alerts(
        xgb_bundle,
        X_test,
        df_test,
        xgb_scores,
        top_k=args.top_k,
    )

    payload = build_report_payload(
        source=ds.source,
        n_raw=ds.n_raw,
        n_duplicates_removed=ds.n_duplicates_removed,
        n_clean=len(ds.df),
        audit_rows=audit_rows,
        evaluations=evaluations,
        alerts=alerts,
    )

    out_dir = Path(args.output_dir)
    json_path = write_json_report(payload, out_dir / "report.json")
    html_path = write_html_report(payload, out_dir / "report.html")
    elapsed = time.perf_counter() - t0

    print(
        f"Dataset: {ds.source} | Raw: {ds.n_raw:,} | "
        f"Duplicates removed: {ds.n_duplicates_removed:,} | Clean: {len(ds.df):,}"
    )
    print("\n[1] Leakage Audit")
    print(format_leakage_audit_table(audit_rows))
    print("\n[2] SOC Model Evaluation (Temporal + Host-Grouped Test Set)")
    print(format_soc_metrics_table(evaluations))
    print("\n[3] Per-Attack-Family Recall @ 1% FPR")
    print(format_family_recall_table(evaluations))

    print(
        f"\nWrote {json_path} and {html_path} ({len(alerts)} alerts explained) in {elapsed:.2f}s.",
        file=sys.stderr,
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    ds, audit_rows = _run_audit_rows(args.data, test_size=args.test_size, seed=args.seed)
    if args.json:
        payload = build_report_payload(
            source=ds.source,
            n_raw=ds.n_raw,
            n_duplicates_removed=ds.n_duplicates_removed,
            n_clean=len(ds.df),
            audit_rows=audit_rows,
            evaluations=None,
            alerts=[],
        )
        print(json.dumps(payload["leakage_audit"], indent=2, sort_keys=True))
    else:
        print(
            f"Dataset: {ds.source} | Raw: {ds.n_raw:,} | "
            f"Duplicates removed: {ds.n_duplicates_removed:,} | Clean: {len(ds.df):,}\n"
        )
        print(format_leakage_audit_table(audit_rows))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    ds = load_flows(args.data, seed=args.seed)
    split = temporal_host_split(ds.df, test_size=args.test_size, seed=args.seed)

    lr_bundle, xgb_bundle = train_models(
        ds.X.iloc[split.train_idx],
        ds.y[split.train_idx],
        ds.df.iloc[split.train_idx],
        seed=args.seed,
    )

    X_test = ds.X.iloc[split.test_idx]
    y_test = ds.y[split.test_idx]
    cat_test = ds.attack_cat[split.test_idx]

    evaluations = [
        evaluate_soc_metrics(
            lr_bundle.model_name, y_test, predict_risk_scores(lr_bundle, X_test), cat_test
        ),
        evaluate_soc_metrics(
            xgb_bundle.model_name, y_test, predict_risk_scores(xgb_bundle, X_test), cat_test
        ),
    ]

    model_path = save_bundle(xgb_bundle, args.model_out)

    print(
        f"Trained on {len(split.train_idx):,} flows, evaluated on {len(split.test_idx):,} "
        f"unseen-host future flows."
    )
    print("\n" + format_soc_metrics_table(evaluations))
    print("\n" + format_family_recall_table(evaluations))
    print(
        f"\nSaved {xgb_bundle.model_name} bundle to {model_path} "
        f"(calibrated 1% FPR threshold={xgb_bundle.threshold_1pct:.4f}).",
        file=sys.stderr,
    )
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.model)
    ds = load_flows(args.data, seed=args.seed)
    scores = predict_risk_scores(bundle, ds.X)
    flagged = int((scores >= bundle.threshold_1pct).sum())

    alerts = explain_top_alerts(
        bundle,
        ds.X,
        ds.df,
        scores,
        top_k=args.top_k,
        include_true_labels="label" in ds.df.columns,
    )

    payload = build_report_payload(
        source=ds.source,
        n_raw=ds.n_raw,
        n_duplicates_removed=ds.n_duplicates_removed,
        n_clean=len(ds.df),
        audit_rows=None,
        evaluations=None,
        alerts=alerts,
    )

    out_dir = Path(args.output_dir)
    json_path = write_json_report(payload, out_dir / "alerts.json")
    html_path = write_html_report(payload, out_dir / "report.html")

    print(
        f"Scored {len(ds.df):,} flows with {bundle.model_name}: "
        f"{flagged:,} flagged at 1% FPR threshold ({bundle.threshold_1pct:.4f})."
    )
    print(f"Wrote {json_path} and {html_path}.", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="netflow-ids",
        description="Leakage-free NetFlow IDS pipeline with SHAP alert explanations.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline end-to-end demo on sample NetFlow data.")
    p_demo.add_argument("--output-dir", default="out", help="Directory for report.json and report.html")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_demo.add_argument("--top-k", type=int, default=12, help="Number of top alerts to explain")
    p_demo.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser("audit", help="Compare naive random vs temporal + host-grouped splits.")
    p_audit.add_argument("--data", default=None, help="Optional UNSW-NB15 CSV path (default: sample)")
    p_audit.add_argument("--test-size", type=float, default=0.25, help="Test fraction (0.05-0.5)")
    p_audit.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_audit.add_argument("--json", action="store_true", help="Emit audit summary as JSON")
    p_audit.set_defaults(func=_cmd_audit)

    p_train = sub.add_parser("train", help="Train models on temporal + host-grouped split.")
    p_train.add_argument("--data", default=None, help="Optional UNSW-NB15 CSV path (default: sample)")
    p_train.add_argument("--model-out", default="out/xgb-ids.joblib", help="Output path for model bundle")
    p_train.add_argument("--test-size", type=float, default=0.25, help="Test fraction (0.05-0.5)")
    p_train.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_train.set_defaults(func=_cmd_train)

    p_score = sub.add_parser("score", help="Score NetFlow records and write SHAP triage report.")
    p_score.add_argument("--model", required=True, help="Path to trained .joblib model bundle")
    p_score.add_argument("--data", default=None, help="Optional UNSW-NB15 CSV path (default: sample)")
    p_score.add_argument("--output-dir", default="out", help="Directory for alerts.json and report.html")
    p_score.add_argument("--top-k", type=int, default=12, help="Number of top alerts to explain")
    p_score.add_argument("--seed", type=int, default=42, help="Seed if using sample data")
    p_score.set_defaults(func=_cmd_score)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
