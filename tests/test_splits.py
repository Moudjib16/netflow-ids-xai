"""Tests verifying zero host overlap and strict time ordering in splits."""

from __future__ import annotations

from netflow_ids.data import load_flows
from netflow_ids.splits import (
    naive_random_split,
    temporal_host_split,
    temporal_validation_split,
    verify_split_leakage,
)


def test_temporal_host_split_has_zero_leakage() -> None:
    ds = load_flows(n_sample_flows=2500, seed=42)
    split = temporal_host_split(ds.df, test_size=0.25, seed=42)
    check = verify_split_leakage(ds.df, split)

    assert check.host_overlap_count == 0
    assert check.host_overlap_pct == 0.0
    assert check.time_ordering_valid is True
    assert check.train_max_ts < check.test_min_ts
    assert check.is_leak_free is True

    # Double-check directly on the DataFrame
    train_hosts = set(ds.df.iloc[split.train_idx]["src_ip"])
    test_hosts = set(ds.df.iloc[split.test_idx]["src_ip"])
    assert train_hosts.isdisjoint(test_hosts)


def test_naive_random_split_exhibits_leakage() -> None:
    ds = load_flows(n_sample_flows=2500, seed=42)
    split = naive_random_split(ds.df, test_size=0.25, seed=42)
    check = verify_split_leakage(ds.df, split)

    assert check.host_overlap_count > 0
    assert check.time_ordering_valid is False
    assert check.is_leak_free is False


def test_temporal_validation_split_is_chronological() -> None:
    ds = load_flows(n_sample_flows=1500, seed=7)
    split = temporal_host_split(ds.df, test_size=0.25, seed=7)
    train_df = ds.df.iloc[split.train_idx]
    fit_idx, val_idx = temporal_validation_split(train_df, val_size=0.2)

    assert float(train_df.iloc[fit_idx]["timestamp"].max()) < float(
        train_df.iloc[val_idx]["timestamp"].min()
    )
