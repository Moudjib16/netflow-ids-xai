"""SOC-realistic evaluation metrics, FPR threshold calibration, and cost analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class OperatingPoint:
    """Detection performance and SOC triage cost at a fixed FPR operating point."""

    target_fpr: float
    threshold: float
    actual_fpr: float
    recall: float
    precision: float
    tp_count: int
    fp_count: int
    fn_count: int
    tn_count: int
    alerts_per_10k_benign: float
    expected_cost_per_10k: float


@dataclass(frozen=True)
class SOCEvaluation:
    """Full SOC evaluation summary for one intrusion detection model."""

    model_name: str
    pr_auc: float
    roc_auc: float
    op_1pct: OperatingPoint
    op_01pct: OperatingPoint
    per_family_recall_1pct: dict[str, float]
    per_family_counts: dict[str, int]


def calibrate_threshold_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_fpr: float,
) -> float:
    """Return the lowest score threshold achieving FPR <= max_fpr on (y_true, y_score)."""
    if not 0.0 <= max_fpr <= 1.0:
        raise ValueError(f"max_fpr must be in [0, 1], got {max_fpr}")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    neg_scores = np.sort(y_score_arr[y_true_arr == 0])

    if len(neg_scores) == 0:
        return 0.5

    n_neg = len(neg_scores)
    max_fp = int(np.floor(max_fpr * n_neg))

    if max_fp <= 0:
        return float(np.nextafter(neg_scores[-1], np.inf))
    if max_fp >= n_neg:
        return float(neg_scores[0])

    # Threshold strictly above the (n_neg - max_fp - 1)-th negative score
    # ensures at most max_fp negatives have score >= threshold.
    cutoff_score = neg_scores[n_neg - max_fp - 1]
    return float(np.nextafter(cutoff_score, np.inf))


def evaluate_at_operating_point(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    target_fpr: float,
    threshold: float | None = None,
    fp_cost: float = 15.0,
    fn_cost: float = 500.0,
) -> OperatingPoint:
    """Evaluate recall, precision, actual FPR, and SOC cost at a target FPR."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    tau = (
        calibrate_threshold_at_fpr(y_true_arr, y_score_arr, target_fpr)
        if threshold is None
        else float(threshold)
    )
    preds = (y_score_arr >= tau).astype(int)

    tp = int(np.sum((preds == 1) & (y_true_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_true_arr == 0)))
    fn = int(np.sum((preds == 0) & (y_true_arr == 1)))
    tn = int(np.sum((preds == 0) & (y_true_arr == 0)))

    n_pos = tp + fn
    n_neg = fp + tn
    n_total = max(len(y_true_arr), 1)

    actual_fpr = fp / n_neg if n_neg > 0 else 0.0
    recall = tp / n_pos if n_pos > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    alerts_per_10k_benign = actual_fpr * 10_000.0
    expected_cost_per_10k = (fp * fp_cost + fn * fn_cost) * (10_000.0 / n_total)

    return OperatingPoint(
        target_fpr=target_fpr,
        threshold=tau,
        actual_fpr=actual_fpr,
        recall=recall,
        precision=precision,
        tp_count=tp,
        fp_count=fp,
        fn_count=fn,
        tn_count=tn,
        alerts_per_10k_benign=alerts_per_10k_benign,
        expected_cost_per_10k=expected_cost_per_10k,
    )


def evaluate_soc_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    attack_cat: np.ndarray,
    *,
    fp_cost: float = 15.0,
    fn_cost: float = 500.0,
) -> SOCEvaluation:
    """Compute PR-AUC, ROC-AUC, fixed-FPR recall, cost, and per-family recall."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    cats = np.asarray(attack_cat, dtype=str)

    pr_auc = float(average_precision_score(y_true_arr, y_score_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))

    op_1pct = evaluate_at_operating_point(
        y_true_arr, y_score_arr, target_fpr=0.01, fp_cost=fp_cost, fn_cost=fn_cost
    )
    op_01pct = evaluate_at_operating_point(
        y_true_arr, y_score_arr, target_fpr=0.001, fp_cost=fp_cost, fn_cost=fn_cost
    )

    preds_1pct = (y_score_arr >= op_1pct.threshold).astype(int)
    per_family_recall: dict[str, float] = {}
    per_family_counts: dict[str, int] = {}

    attack_families = sorted({c for c in cats if c != "Normal"})
    for fam in attack_families:
        mask = (cats == fam) & (y_true_arr == 1)
        count = int(np.sum(mask))
        if count > 0:
            per_family_counts[fam] = count
            per_family_recall[fam] = float(np.mean(preds_1pct[mask]))

    return SOCEvaluation(
        model_name=model_name,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        op_1pct=op_1pct,
        op_01pct=op_01pct,
        per_family_recall_1pct=per_family_recall,
        per_family_counts=per_family_counts,
    )


def format_soc_metrics_table(evaluations: list[SOCEvaluation]) -> str:
    """Format model comparison table with PR-AUC, fixed-FPR recall, and SOC cost."""
    header = (
        f"{'Model':<20} | {'PR-AUC':>7} | {'ROC-AUC':>7} | {'Rec@1%FPR':>9} | "
        f"{'Rec@0.1%FPR':>11} | {'FP/10k@1%':>9} | {'Cost/10k@1%':>11}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for ev in evaluations:
        lines.append(
            f"{ev.model_name:<20} | {ev.pr_auc:>7.4f} | {ev.roc_auc:>7.4f} | "
            f"{ev.op_1pct.recall:>8.2%} | {ev.op_01pct.recall:>10.2%} | "
            f"{ev.op_1pct.alerts_per_10k_benign:>9.1f} | ${ev.op_1pct.expected_cost_per_10k:>10,.0f}"
        )
    return "\n".join(lines)


def format_family_recall_table(evaluations: list[SOCEvaluation]) -> str:
    """Format per-attack-family recall table at FPR <= 1%."""
    families = sorted(
        {fam for ev in evaluations for fam in ev.per_family_recall_1pct}
    )
    if not families:
        return "No attack families present in evaluation set."

    col_w = 13
    header = f"{'Model':<20} | " + " | ".join(f"{fam:>{col_w}}" for fam in families)
    sep = "-" * len(header)
    lines = [header, sep]
    for ev in evaluations:
        vals = [
            f"{ev.per_family_recall_1pct.get(fam, 0.0):>{col_w - 1}.2%} "
            for fam in families
        ]
        lines.append(f"{ev.model_name:<20} | " + " | ".join(v.strip().rjust(col_w) for v in vals))
    return "\n".join(lines)
