"""Tests for NetFlow loading, deduplication, and shortcut column stripping."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from netflow_ids.data import SHORTCUT_COLUMNS, TARGET_COLUMNS, load_flows


def test_sample_loader_deduplicates_and_strips_shortcuts() -> None:
    ds = load_flows(n_sample_flows=1000, seed=42)

    assert ds.n_raw == 1000
    assert ds.n_duplicates_removed > 0
    assert len(ds.df) == ds.n_raw - ds.n_duplicates_removed
    assert len(ds.X) == len(ds.df)

    forbidden = set(SHORTCUT_COLUMNS) | set(TARGET_COLUMNS)
    assert forbidden.isdisjoint(ds.X.columns)

    for engineered in ("byte_asymmetry", "pkt_rate", "syn_ack_ratio", "bytes_per_pkt"):
        assert engineered in ds.X.columns


def test_unsw_csv_normalization(tmp_path: Path) -> None:
    csv_path = tmp_path / "unsw_sample.csv"
    df = pd.DataFrame(
        [
            {
                "srcip": "10.0.0.1",
                "dstip": "172.16.0.5",
                "sport": 41234,
                "dsport": 80,
                "stime": 1700000001,
                "dur": 0.12,
                "proto": "tcp",
                "service": "http",
                "state": "FIN",
                "Spkts": 10,
                "Dpkts": 8,
                "sbytes": 1200,
                "dbytes": 2400,
                "rate": 150.0,
                "sttl": 64,
                "dttl": 64,
                "synack": 0.01,
                "ackdat": 0.01,
                "ct_srv_src": 2,
                "ct_dst_ltm": 2,
                "Label": 0,
                "attack_cat": "Normal",
            },
            {
                "srcip": "10.0.0.1",
                "dstip": "172.16.0.5",
                "sport": 41234,
                "dsport": 80,
                "stime": 1700000001,
                "dur": 0.12,
                "proto": "tcp",
                "service": "http",
                "state": "FIN",
                "Spkts": 10,
                "Dpkts": 8,
                "sbytes": 1200,
                "dbytes": 2400,
                "rate": 150.0,
                "sttl": 64,
                "dttl": 64,
                "synack": 0.01,
                "ackdat": 0.01,
                "ct_srv_src": 2,
                "ct_dst_ltm": 2,
                "Label": 0,
                "attack_cat": "Normal",
            },
            {
                "srcip": "10.0.0.2",
                "dstip": "172.16.0.5",
                "sport": 55112,
                "dsport": 22,
                "stime": 1700000099,
                "dur": 0.02,
                "proto": "tcp",
                "service": "-",
                "state": "REQ",
                "Spkts": 2,
                "Dpkts": 0,
                "sbytes": 120,
                "dbytes": 0,
                "rate": 100.0,
                "sttl": 64,
                "dttl": 0,
                "synack": 0.08,
                "ackdat": 0.0,
                "ct_srv_src": 18,
                "ct_dst_ltm": 22,
                "Label": 1,
                "attack_cat": "Reconnaissance",
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    ds = load_flows(csv_path)
    assert ds.n_raw == 3
    assert ds.n_duplicates_removed == 1
    assert len(ds.df) == 2
    assert set(ds.attack_cat) == {"Normal", "Recon"}
    assert "src_ip" not in ds.X.columns


def test_missing_csv_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_flows("does-not-exist.csv")
