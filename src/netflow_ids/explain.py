"""Per-alert SHAP explanations mapped to network semantics and HTML/JSON reporting."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from netflow_ids.data import CATEGORICAL_FEATURES
from netflow_ids.metrics import SOCEvaluation
from netflow_ids.model import TrainedBundle
from netflow_ids.splits import AuditComparisonRow

FEATURE_SEMANTICS: dict[str, tuple[str, str]] = {
    "dur": ("Flow duration (s)", "Elapsed time between first and last packet"),
    "spkts": ("Source packets", "Packets sent from source to destination"),
    "dpkts": ("Destination packets", "Packets returned from destination to source"),
    "sbytes": ("Source bytes", "Outbound payload volume from source"),
    "dbytes": ("Destination bytes", "Inbound payload volume from destination"),
    "rate": ("Flow rate (pkt/s)", "Observed packet rate reported by exporter"),
    "sttl": ("Source TTL", "Source IP time-to-live value"),
    "dttl": ("Destination TTL", "Destination IP time-to-live value"),
    "synack": ("SYN-ACK delay (s)", "TCP handshake time between SYN and SYN-ACK"),
    "ackdat": ("ACK-DATA delay (s)", "TCP setup time between SYN-ACK and ACK"),
    "ct_srv_src": ("Same-service burst", "Recent connections from source to same service"),
    "ct_dst_ltm": ("Destination fan-in", "Recent connections targeting same destination"),
    "byte_asymmetry": ("Byte asymmetry", "(sbytes - dbytes) / total; +1 is outbound-heavy"),
    "pkt_rate": ("Packet rate (pkt/s)", "Total packets divided by flow duration"),
    "syn_ack_ratio": ("SYN/ACK ratio", "Handshake synack/ackdat ratio (half-open indicator)"),
    "bytes_per_pkt": ("Bytes per packet", "Average payload size per packet"),
    "proto": ("Protocol", "Transport protocol (tcp, udp, icmp)"),
    "service": ("Service", "Application-layer service inferred from flow"),
    "state": ("TCP/flow state", "Connection state (FIN, CON, INT, REQ, RST)"),
}


@dataclass(frozen=True)
class FeatureContribution:
    """Single semantic feature contribution to an alert's risk score."""

    feature: str
    label: str
    description: str
    value: str
    shap_value: float
    direction: str


@dataclass(frozen=True)
class AlertExplanation:
    """Per-alert triage record with top SHAP drivers."""

    rank: int
    row_index: int
    risk_score: float
    flagged_1pct: bool
    timestamp_iso: str
    src_ip: str
    dst_ip: str
    dst_port: int
    attack_cat: str
    true_label: int | None
    base_value: float
    top_drivers: list[FeatureContribution]


def _format_value(val: Any) -> str:
    if isinstance(val, (float, np.floating)):
        if abs(float(val)) >= 100:
            return f"{float(val):.1f}"
        if abs(float(val)) >= 1:
            return f"{float(val):.3f}"
        return f"{float(val):.4f}"
    return str(val)


def _format_ts(ts: float) -> str:
    try:
        if ts > 1_000_000_000:
            return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, OverflowError, ValueError):
        pass
    return f"t={ts:.1f}"


def _extract_2d_shap(raw_values: Any) -> np.ndarray:
    arr = np.asarray(raw_values, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _extract_base_value(expected_value: Any) -> float:
    arr = np.asarray(expected_value, dtype=float).ravel()
    if len(arr) >= 2:
        return float(arr[1])
    return float(arr[0])


def explain_top_alerts(
    bundle: TrainedBundle,
    X: pd.DataFrame,
    df_meta: pd.DataFrame,
    scores: np.ndarray,
    *,
    top_k: int = 12,
    top_drivers: int = 5,
    include_true_labels: bool = True,
) -> list[AlertExplanation]:
    """Compute per-alert SHAP attributions for the highest-risk flows."""
    if len(X) == 0:
        return []

    k = min(top_k, len(X))
    # Stable descending sort by score (tie-break by row index for determinism)
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, dtype=float)))[:k]

    X_top = X.iloc[order]
    meta_top = df_meta.iloc[order]
    scores_top = np.asarray(scores, dtype=float)[order]

    prep = bundle.pipeline.named_steps["prep"]
    clf = bundle.pipeline.named_steps["clf"]
    X_trans = np.asarray(prep.transform(X_top), dtype=float)
    trans_names = list(prep.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    shap_matrix = _extract_2d_shap(explainer.shap_values(X_trans))
    base_val = round(_extract_base_value(explainer.expected_value), 6)

    alerts: list[AlertExplanation] = []
    for pos in range(k):
        row_shap = shap_matrix[pos]
        # Aggregate one-hot categorical columns back to their parent semantic feature
        grouped: dict[str, float] = {}
        for col_name, sval in zip(trans_names, row_shap, strict=True):
            if col_name.startswith("num__"):
                base_feat = col_name.removeprefix("num__")
            elif col_name.startswith("cat__"):
                remainder = col_name.removeprefix("cat__")
                base_feat = next(
                    (c for c in CATEGORICAL_FEATURES if remainder.startswith(f"{c}_")),
                    remainder,
                )
            else:
                base_feat = col_name
            grouped[base_feat] = grouped.get(base_feat, 0.0) + float(sval)

        ranked_feats = sorted(grouped.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_drivers]
        drivers: list[FeatureContribution] = []
        raw_row = X_top.iloc[pos]
        for feat, sval in ranked_feats:
            label, desc = FEATURE_SEMANTICS.get(feat, (feat, "NetFlow feature"))
            raw_val = raw_row[feat] if feat in raw_row.index else "n/a"
            drivers.append(
                FeatureContribution(
                    feature=feat,
                    label=label,
                    description=desc,
                    value=_format_value(raw_val),
                    shap_value=round(float(sval), 6),
                    direction="increases risk" if sval >= 0 else "reduces risk",
                )
            )

        mrow = meta_top.iloc[pos]
        true_lbl = int(mrow["label"]) if (include_true_labels and "label" in mrow.index) else None
        attack_cat = str(mrow["attack_cat"]) if "attack_cat" in mrow.index else "Unknown"

        alerts.append(
            AlertExplanation(
                rank=pos + 1,
                row_index=int(order[pos]),
                risk_score=round(float(scores_top[pos]), 6),
                flagged_1pct=bool(scores_top[pos] >= bundle.threshold_1pct),
                timestamp_iso=_format_ts(float(mrow.get("timestamp", 0.0))),
                src_ip=str(mrow.get("src_ip", "0.0.0.0")),
                dst_ip=str(mrow.get("dst_ip", "0.0.0.0")),
                dst_port=int(mrow.get("dst_port", 0)),
                attack_cat=attack_cat,
                true_label=true_lbl,
                base_value=base_val,
                top_drivers=drivers,
            )
        )

    return alerts


def build_report_payload(
    *,
    source: str,
    n_raw: int,
    n_duplicates_removed: int,
    n_clean: int,
    audit_rows: list[AuditComparisonRow] | None,
    evaluations: list[SOCEvaluation] | None,
    alerts: list[AlertExplanation],
) -> dict[str, Any]:
    """Assemble a deterministic JSON-serializable report dictionary."""
    payload: dict[str, Any] = {
        "dataset": {
            "source": source,
            "n_raw": n_raw,
            "n_duplicates_removed": n_duplicates_removed,
            "n_clean": n_clean,
        },
        "leakage_audit": [],
        "model_evaluations": [],
        "alerts": [asdict(a) for a in alerts],
    }

    if audit_rows:
        payload["leakage_audit"] = [
            {
                "strategy": r.leakage.strategy,
                "n_train": r.leakage.n_train,
                "n_test": r.leakage.n_test,
                "n_dropped": r.leakage.n_dropped,
                "host_overlap_count": r.leakage.host_overlap_count,
                "host_overlap_pct": round(r.leakage.host_overlap_pct, 2),
                "time_ordering_valid": r.leakage.time_ordering_valid,
                "is_leak_free": r.leakage.is_leak_free,
                "pr_auc": round(r.pr_auc, 6),
                "recall_at_1pct_fpr": round(r.recall_at_1pct_fpr, 6),
                "recall_at_01pct_fpr": round(r.recall_at_01pct_fpr, 6),
            }
            for r in audit_rows
        ]

    if evaluations:
        payload["model_evaluations"] = [
            {
                "model_name": ev.model_name,
                "pr_auc": round(ev.pr_auc, 6),
                "roc_auc": round(ev.roc_auc, 6),
                "op_1pct": {
                    k: round(v, 6) if isinstance(v, float) else v
                    for k, v in asdict(ev.op_1pct).items()
                },
                "op_01pct": {
                    k: round(v, 6) if isinstance(v, float) else v
                    for k, v in asdict(ev.op_01pct).items()
                },
                "per_family_recall_1pct": {
                    k: round(v, 6) for k, v in sorted(ev.per_family_recall_1pct.items())
                },
                "per_family_counts": dict(sorted(ev.per_family_counts.items())),
            }
            for ev in evaluations
        ]

    return payload


def write_json_report(payload: dict[str, Any], path: str | Path) -> Path:
    """Write deterministic formatted JSON report."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def render_html_report(payload: dict[str, Any]) -> str:
    """Render a self-contained, XSS-safe single-file HTML SOC report (inline CSS, no CDN)."""
    ds = payload["dataset"]
    audit = payload.get("leakage_audit", [])
    evals = payload.get("model_evaluations", [])
    alerts = payload.get("alerts", [])

    best_eval = max(evals, key=lambda e: e["pr_auc"]) if evals else None
    temporal_audit = next((r for r in audit if r["strategy"] == "temporal_host"), None)
    leak_badge = (
        '<span class="badge badge-pass">LEAK-FREE VERIFIED</span>'
        if (temporal_audit and temporal_audit["is_leak_free"])
        else '<span class="badge badge-info">SCORING REPORT</span>'
    )

    # KPI cards
    kpi_cards = [
        ("Clean Flows", f"{ds['n_clean']:,}", f"{ds['n_duplicates_removed']:,} duplicates removed"),
        (
            "Best PR-AUC",
            f"{best_eval['pr_auc']:.4f}" if best_eval else "N/A",
            _esc(best_eval["model_name"]) if best_eval else "Inference only",
        ),
        (
            "Recall @ 1% FPR",
            f"{best_eval['op_1pct']['recall']:.1%}" if best_eval else "N/A",
            f"{best_eval['op_1pct']['alerts_per_10k_benign']:.1f} FP / 10k benign"
            if best_eval
            else "Calibrated threshold",
        ),
        (
            "Recall @ 0.1% FPR",
            f"{best_eval['op_01pct']['recall']:.1%}" if best_eval else "N/A",
            f"Alerts explained: {len(alerts)}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="card"><div class="kpi-label">{_esc(lbl)}</div>'
        f'<div class="kpi-val">{_esc(val)}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    # Leakage audit table
    audit_section = ""
    if audit:
        audit_rows_html = []
        for r in audit:
            time_cls = "badge-pass" if r["time_ordering_valid"] else "badge-fail"
            time_txt = "PASS" if r["time_ordering_valid"] else "FAIL"
            audit_rows_html.append(
                "<tr>"
                f"<td><code>{_esc(r['strategy'])}</code></td>"
                f"<td>{r['n_train']:,} / {r['n_test']:,}</td>"
                f"<td>{r['host_overlap_count']} ({r['host_overlap_pct']:.1f}%)</td>"
                f'<td><span class="badge {time_cls}">{time_txt}</span></td>'
                f"<td>{r['pr_auc']:.4f}</td>"
                f"<td>{r['recall_at_1pct_fpr']:.2%}</td>"
                f"<td>{r['recall_at_01pct_fpr']:.2%}</td>"
                "</tr>"
            )
        audit_section = (
            "<section><h2>1. Leakage Audit (Naive Random vs Temporal + Host-Grouped)</h2>"
            "<p class='note'>Random splits leak host fingerprints and burst clusters across train and test, "
            "inflating apparent performance. The temporal + host-grouped split enforces zero host overlap "
            "and strict chronological ordering.</p>"
            "<table><thead><tr>"
            "<th>Strategy</th><th>Train / Test</th><th>Host Overlap</th><th>Time Order</th>"
            "<th>PR-AUC</th><th>Recall @ 1% FPR</th><th>Recall @ 0.1% FPR</th>"
            "</tr></thead><tbody>"
            + "".join(audit_rows_html)
            + "</tbody></table></section>"
        )

    # SOC model comparison + per-family recall
    eval_section = ""
    if evals:
        eval_rows_html = []
        for ev in evals:
            op1 = ev["op_1pct"]
            op01 = ev["op_01pct"]
            eval_rows_html.append(
                "<tr>"
                f"<td><strong>{_esc(ev['model_name'])}</strong></td>"
                f"<td>{ev['pr_auc']:.4f}</td>"
                f"<td>{ev['roc_auc']:.4f}</td>"
                f"<td>{op1['recall']:.2%}</td>"
                f"<td>{op01['recall']:.2%}</td>"
                f"<td>{op1['alerts_per_10k_benign']:.1f}</td>"
                f"<td>${op1['expected_cost_per_10k']:,.0f}</td>"
                "</tr>"
            )

        fam_html = ""
        if best_eval and best_eval["per_family_recall_1pct"]:
            bars = []
            for fam, rec in best_eval["per_family_recall_1pct"].items():
                cnt = best_eval["per_family_counts"].get(fam, 0)
                pct = max(0.0, min(100.0, rec * 100.0))
                bars.append(
                    '<div class="fam-row">'
                    f'<div class="fam-name">{_esc(fam)} <span class="muted">(n={cnt})</span></div>'
                    f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                    f'<div class="fam-val">{rec:.1%}</div>'
                    "</div>"
                )
            fam_html = (
                f"<h3>Per-Attack-Family Recall @ 1% FPR ({_esc(best_eval['model_name'])})</h3>"
                '<div class="fam-grid">' + "".join(bars) + "</div>"
            )

        eval_section = (
            "<section><h2>2. Model Comparison &amp; SOC False-Positive Cost Analysis</h2>"
            "<p class='note'>Assumes $15 analyst triage cost per false positive and $500 expected incident "
            "cost per missed attack, normalized per 10,000 flows.</p>"
            "<table><thead><tr>"
            "<th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Recall @ 1% FPR</th>"
            "<th>Recall @ 0.1% FPR</th><th>FP / 10k Benign</th><th>Expected Cost / 10k</th>"
            "</tr></thead><tbody>"
            + "".join(eval_rows_html)
            + "</tbody></table>"
            + fam_html
            + "</section>"
        )

    # Per-alert SHAP cards
    alert_cards_html = []
    for al in alerts:
        drivers = al["top_drivers"]
        max_abs = max((abs(d["shap_value"]) for d in drivers), default=1.0) or 1.0
        driver_rows = []
        for d in drivers:
            width = min(100.0, (abs(d["shap_value"]) / max_abs) * 100.0)
            cls = "shap-pos" if d["shap_value"] >= 0 else "shap-neg"
            sign = "+" if d["shap_value"] >= 0 else ""
            driver_rows.append(
                "<tr>"
                f"<td><strong>{_esc(d['label'])}</strong><br>"
                f"<span class='muted'>{_esc(d['description'])}</span></td>"
                f"<td><code>{_esc(d['value'])}</code></td>"
                f'<td><div class="shap-bar-wrap"><div class="shap-bar {cls}" style="width:{width:.1f}%"></div></div></td>'
                f"<td class='{cls}-txt'>{sign}{d['shap_value']:.4f}</td>"
                "</tr>"
            )

        cat_badge = (
            f'<span class="badge badge-alert">{_esc(al["attack_cat"])}</span>'
            if al["attack_cat"] != "Normal"
            else '<span class="badge badge-pass">Normal</span>'
        )
        alert_cards_html.append(
            '<div class="alert-card">'
            '<div class="alert-head">'
            f'<div><strong>Alert #{al["rank"]}</strong> &middot; '
            f'<code>{_esc(al["src_ip"])}</code> &rarr; '
            f'<code>{_esc(al["dst_ip"])}:{al["dst_port"]}</code> '
            f'<span class="muted">({_esc(al["timestamp_iso"])})</span></div>'
            f'<div>{cat_badge} <span class="score-pill">Risk {al["risk_score"]:.4f}</span></div>'
            "</div>"
            '<table class="driver-table"><thead><tr>'
            "<th>Network Semantic Driver</th><th>Observed Value</th><th>Impact</th><th>SHAP</th>"
            "</tr></thead><tbody>"
            + "".join(driver_rows)
            + "</tbody></table></div>"
        )

    alerts_section = (
        "<section><h2>3. Top Alert SHAP Explanations</h2>"
        "<p class='note'>IP addresses, ports, and timestamps are shown strictly for SOC triage and were "
        "excluded from model features. Positive SHAP values (red) push the risk score up; negative values "
        "(blue) reduce risk.</p>"
        + ("".join(alert_cards_html) if alert_cards_html else "<p class='muted'>No alerts generated.</p>")
        + "</section>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>netflow-ids-xai — SOC Evaluation &amp; SHAP Report</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --pos: #f87171; --neg: #60a5fa; --pass: #34d399; --fail: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px 60px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: flex-start;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.55rem; }}
  h2 {{ margin: 28px 0 10px; font-size: 1.2rem; color: var(--accent); }}
  h3 {{ margin: 20px 0 10px; font-size: 1rem; }}
  .muted {{ color: var(--muted); font-size: 0.86rem; }}
  .note {{ color: var(--muted); font-size: 0.9rem; margin: 0 0 14px; }}
  code {{
    background: #0b1220; padding: 2px 6px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.86rem;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 12px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.5rem; font-weight: 700; margin: 4px 0; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.82rem; }}
  table {{
    width: 100%; border-collapse: collapse; background: var(--panel);
    border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-bottom: 14px;
  }}
  th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); font-size: 0.9rem; }}
  th {{ background: #162033; color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
  tr:last-child td {{ border-bottom: none; }}
  .badge {{
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 600; letter-spacing: 0.03em;
  }}
  .badge-pass {{ background: rgba(52, 211, 153, 0.16); color: var(--pass); border: 1px solid rgba(52, 211, 153, 0.4); }}
  .badge-fail {{ background: rgba(251, 113, 133, 0.16); color: var(--fail); border: 1px solid rgba(251, 113, 133, 0.4); }}
  .badge-alert {{ background: rgba(248, 113, 113, 0.18); color: var(--pos); border: 1px solid rgba(248, 113, 113, 0.4); }}
  .badge-info {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.4); }}
  .score-pill {{
    display: inline-block; padding: 3px 9px; border-radius: 6px;
    background: #0b1220; border: 1px solid var(--border); font-size: 0.82rem; font-weight: 600;
  }}
  .fam-grid {{ display: flex; flex-direction: column; gap: 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }}
  .fam-row {{ display: grid; grid-template-columns: 180px 1fr 64px; align-items: center; gap: 12px; }}
  .bar-track {{ background: #0b1220; height: 10px; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ background: var(--accent); height: 100%; border-radius: 999px; }}
  .fam-val {{ text-align: right; font-weight: 600; font-size: 0.9rem; }}
  .alert-card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; margin-bottom: 16px; overflow: hidden;
  }}
  .alert-head {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 10px; padding: 12px 14px; background: #162033; border-bottom: 1px solid var(--border);
  }}
  .driver-table {{ border: none; border-radius: 0; margin: 0; }}
  .shap-bar-wrap {{ width: 140px; height: 9px; background: #0b1220; border-radius: 999px; overflow: hidden; }}
  .shap-bar {{ height: 100%; border-radius: 999px; }}
  .shap-pos {{ background: var(--pos); }}
  .shap-neg {{ background: var(--neg); }}
  .shap-pos-txt {{ color: var(--pos); font-weight: 600; font-variant-numeric: tabular-nums; }}
  .shap-neg-txt {{ color: var(--neg); font-weight: 600; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>netflow-ids-xai — SOC Evaluation &amp; Alert Triage Report</h1>
      <div class="muted">Source: <code>{_esc(ds["source"])}</code> &middot; Raw flows: {ds["n_raw"]:,} &middot; Clean flows: {ds["n_clean"]:,}</div>
    </div>
    <div>{leak_badge}</div>
  </header>
  <div class="kpi-grid">{kpi_html}</div>
  {audit_section}
  {eval_section}
  {alerts_section}
</div>
</body>
</html>
"""


def write_html_report(payload: dict[str, Any], path: str | Path) -> Path:
    """Write the self-contained single-file HTML report to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(payload), encoding="utf-8")
    return out_path
