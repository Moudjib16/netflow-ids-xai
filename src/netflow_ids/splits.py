"""Train/test splitting strategies and leakage verification for NetFlow IDS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass(frozen=True)
class SplitIndices:
    """Index partition for a train/test split."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    strategy: str


@dataclass(frozen=True)
class LeakageCheck:
    """Audit summary of host overlap and temporal ordering across a split."""

    strategy: str
    n_train: int
    n_test: int
    n_dropped: int
    host_overlap_count: int
    host_overlap_pct: float
    time_ordering_valid: bool
    train_max_ts: float
    test_min_ts: float

    @property
    def is_leak_free(self) -> bool:
        return self.host_overlap_count == 0 and self.time_ordering_valid


@dataclass(frozen=True)
class AuditComparisonRow:
    """Side-by-side leakage audit and metric summary for one split strategy."""

    leakage: LeakageCheck
    pr_auc: float
    recall_at_1pct_fpr: float
    recall_at_01pct_fpr: float


def naive_random_split(
    df: pd.DataFrame,
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> SplitIndices:
    """Stratified random split (intentionally leaky for audit comparison)."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df["label"]))
    return SplitIndices(
        train_idx=np.sort(train_idx),
        test_idx=np.sort(test_idx),
        strategy="naive_random",
    )


def temporal_host_split(
    df: pd.DataFrame,
    *,
    test_size: float = 0.25,
    host_col: str = "src_ip",
    time_col: str = "timestamp",
    seed: int = 42,
) -> SplitIndices:
    """Strict temporal + host-grouped split with zero host overlap.

    1. Partition flows chronologically at the (1 - test_size) timestamp quantile.
    2. For hosts active on both sides of the cutoff, assign each host exclusively
       to either train or test (preserving approximate test_size ratio) and drop
       their flows from the opposite window.

    This guarantees both:
      - max(train[time_col]) < min(test[time_col])
      - set(train[host_col]).isdisjoint(set(test[host_col]))
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be in [0.05, 0.5], got {test_size}")

    timestamps = df[time_col].to_numpy(dtype=float)
    cutoff = float(np.quantile(timestamps, 1.0 - test_size))

    early_mask = timestamps < cutoff
    late_mask = timestamps >= cutoff

    early_hosts = set(df.loc[early_mask, host_col].unique())
    late_hosts = set(df.loc[late_mask, host_col].unique())
    overlap_hosts = sorted(early_hosts & late_hosts)

    rng = np.random.default_rng(seed)
    n_test_overlap = int(round(len(overlap_hosts) * test_size))
    shuffled_overlap = list(overlap_hosts)
    rng.shuffle(shuffled_overlap)

    test_assigned_overlap = set(shuffled_overlap[:n_test_overlap])
    train_assigned_overlap = set(shuffled_overlap[n_test_overlap:])

    allowed_train_hosts = (early_hosts - late_hosts) | train_assigned_overlap
    allowed_test_hosts = (late_hosts - early_hosts) | test_assigned_overlap

    hosts = df[host_col]
    train_mask = early_mask & hosts.isin(allowed_train_hosts)
    test_mask = late_mask & hosts.isin(allowed_test_hosts)

    train_idx = np.flatnonzero(train_mask.to_numpy())
    test_idx = np.flatnonzero(test_mask.to_numpy())

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            "Temporal + host-grouped split produced an empty partition; "
            "check host cardinality and timestamp distribution."
        )

    return SplitIndices(
        train_idx=train_idx,
        test_idx=test_idx,
        strategy="temporal_host",
    )


def temporal_validation_split(
    train_df: pd.DataFrame,
    *,
    val_size: float = 0.2,
    time_col: str = "timestamp",
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological inner split of training data for leak-free threshold calibration."""
    timestamps = train_df[time_col].to_numpy(dtype=float)
    cutoff = float(np.quantile(timestamps, 1.0 - val_size))
    fit_idx = np.flatnonzero(timestamps < cutoff)
    val_idx = np.flatnonzero(timestamps >= cutoff)
    if len(fit_idx) == 0 or len(val_idx) == 0:
        mid = max(1, int(len(train_df) * (1.0 - val_size)))
        order = np.argsort(timestamps, kind="mergesort")
        return order[:mid], order[mid:]
    return fit_idx, val_idx


def verify_split_leakage(
    df: pd.DataFrame,
    split: SplitIndices,
    *,
    host_col: str = "src_ip",
    time_col: str = "timestamp",
) -> LeakageCheck:
    """Measure host overlap and temporal ordering violations for a split."""
    train_df = df.iloc[split.train_idx]
    test_df = df.iloc[split.test_idx]

    train_hosts = set(train_df[host_col].unique())
    test_hosts = set(test_df[host_col].unique())
    overlap = train_hosts & test_hosts

    overlap_pct = (100.0 * len(overlap) / len(test_hosts)) if test_hosts else 0.0
    train_max_ts = float(train_df[time_col].max())
    test_min_ts = float(test_df[time_col].min())
    time_valid = train_max_ts < test_min_ts

    n_dropped = len(df) - (len(split.train_idx) + len(split.test_idx))
    return LeakageCheck(
        strategy=split.strategy,
        n_train=len(split.train_idx),
        n_test=len(split.test_idx),
        n_dropped=n_dropped,
        host_overlap_count=len(overlap),
        host_overlap_pct=round(overlap_pct, 2),
        time_ordering_valid=time_valid,
        train_max_ts=train_max_ts,
        test_min_ts=test_min_ts,
    )


def compare_splits(
    df: pd.DataFrame,
    evaluate_fn: Callable[[SplitIndices], tuple[float, float, float]],
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> list[AuditComparisonRow]:
    """Run naive random vs temporal+host splits and collect leakage + SOC metrics."""
    splits = [
        naive_random_split(df, test_size=test_size, seed=seed),
        temporal_host_split(df, test_size=test_size, seed=seed),
    ]
    rows: list[AuditComparisonRow] = []
    for split in splits:
        leakage = verify_split_leakage(df, split)
        pr_auc, rec_1pct, rec_01pct = evaluate_fn(split)
        rows.append(
            AuditComparisonRow(
                leakage=leakage,
                pr_auc=pr_auc,
                recall_at_1pct_fpr=rec_1pct,
                recall_at_01pct_fpr=rec_01pct,
            )
        )
    return rows


def format_leakage_audit_table(rows: list[AuditComparisonRow]) -> str:
    """Format a readable plain-text comparison table for terminal output."""
    header = (
        f"{'Split Strategy':<18} | {'Train/Test':<11} | {'Host Overlap':<15} | "
        f"{'Time Order':<10} | {'PR-AUC':>7} | {'Rec@1%FPR':>9} | {'Rec@0.1%FPR':>11}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in rows:
        lk = row.leakage
        overlap_str = f"{lk.host_overlap_count} ({lk.host_overlap_pct:.1f}%)"
        time_str = "PASS" if lk.time_ordering_valid else "FAIL"
        lines.append(
            f"{lk.strategy:<18} | {lk.n_train:>4}/{lk.n_test:<6} | {overlap_str:<15} | "
            f"{time_str:<10} | {row.pr_auc:>7.4f} | {row.recall_at_1pct_fpr:>8.2%} | "
            f"{row.recall_at_01pct_fpr:>10.2%}"
        )
    if len(rows) == 2:
        delta_pr = rows[0].pr_auc - rows[1].pr_auc
        delta_r1 = rows[0].recall_at_1pct_fpr - rows[1].recall_at_1pct_fpr
        lines.append(sep)
        lines.append(
            f"Leakage inflation (naive - temporal_host): "
            f"PR-AUC {delta_pr:+.4f}, Recall@1%FPR {delta_r1:+.2%}"
        )
    return "\n".join(lines)
