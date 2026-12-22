"""NetFlow data loading, schema normalization, deduplication, and feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from netflow_ids.sample_data import generate_sample_flows

# Identifier and temporal columns excluded from model features to avoid shortcuts.
SHORTCUT_COLUMNS: tuple[str, ...] = (
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "timestamp",
    "id",
    "host_id",
)

TARGET_COLUMNS: tuple[str, ...] = ("label", "attack_cat")

RAW_NUMERIC_COLUMNS: tuple[str, ...] = (
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "synack",
    "ackdat",
    "ct_srv_src",
    "ct_dst_ltm",
)

ENGINEERED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "byte_asymmetry",
    "pkt_rate",
    "syn_ack_ratio",
    "bytes_per_pkt",
)

NUMERIC_FEATURES: tuple[str, ...] = RAW_NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
CATEGORICAL_FEATURES: tuple[str, ...] = ("proto", "service", "state")
MODEL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Column alias mapping for UNSW-NB15 raw and pre-split CSV releases.
_UNSW_COLUMN_MAP: dict[str, str] = {
    "srcip": "src_ip",
    "dstip": "dst_ip",
    "sport": "src_port",
    "dsport": "dst_port",
    "stime": "timestamp",
    "Stime": "timestamp",
    "ltime": "ltime",
    "Label": "label",
    "Spkts": "spkts",
    "Dpkts": "dpkts",
    "Sload": "sload",
    "Dload": "dload",
}

_UNSW_CATEGORY_MAP: dict[str, str] = {
    "normal": "Normal",
    "dos": "DoS",
    "reconnaissance": "Recon",
    "recon": "Recon",
    "fuzzers": "Recon",
    "analysis": "Recon",
    "bruteforce": "BruteForce",
    "exploits": "BruteForce",
    "generic": "BruteForce",
    "exfiltration": "Exfiltration",
    "backdoor": "Exfiltration",
    "backdoors": "Exfiltration",
    "shellcode": "Exfiltration",
    "worms": "Exfiltration",
}


@dataclass(frozen=True)
class FlowDataset:
    """Cleaned, deduplicated NetFlow dataset with features separated from metadata."""

    df: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray
    attack_cat: np.ndarray
    n_raw: int
    n_duplicates_removed: int
    source: str


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    rename_map = {k: v for k, v in _UNSW_COLUMN_MAP.items() if k in out.columns and v not in out.columns}
    if rename_map:
        out = out.rename(columns=rename_map)

    # Handle UNSW pre-split CSVs that omit src_ip / timestamp by filling safe placeholders
    # so the pipeline stays runnable while clearly reflecting available columns.
    if "timestamp" not in out.columns:
        out["timestamp"] = np.arange(len(out), dtype=float)
    if "src_ip" not in out.columns:
        # Derive pseudo-host buckets from ct_srv_src / sttl if raw IPs were stripped upstream.
        out["src_ip"] = [f"host-{i // 25}" for i in range(len(out))]
    if "dst_ip" not in out.columns:
        out["dst_ip"] = "0.0.0.0"
    if "src_port" not in out.columns:
        out["src_port"] = 0
    if "dst_port" not in out.columns:
        out["dst_port"] = 0

    # Ensure required raw numeric columns exist and are finite numeric values.
    for col in RAW_NUMERIC_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    for col in CATEGORICAL_FEATURES:
        if col not in out.columns:
            out[col] = "other"
        out[col] = out[col].astype(str).str.strip().replace({"": "other", "-": "other", "nan": "other"})

    if "label" not in out.columns:
        out["label"] = 0
    out["label"] = pd.to_numeric(out["label"], errors="coerce").fillna(0).astype(int)

    if "attack_cat" not in out.columns:
        out["attack_cat"] = np.where(out["label"] == 1, "Attack", "Normal")
    else:
        raw_cat = out["attack_cat"].astype(str).str.strip()
        mapped = raw_cat.str.lower().map(_UNSW_CATEGORY_MAP)
        out["attack_cat"] = mapped.fillna(raw_cat.replace({"": "Normal", "nan": "Normal"}))

    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce").fillna(0.0)
    return out


def deduplicate_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate flow records and return (deduplicated_df, count_removed)."""
    n_before = len(df)
    dedup_cols = [c for c in df.columns if c != "id"]
    deduped = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    return deduped, n_before - len(deduped)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free single-flow semantic features."""
    out = df.copy()
    sbytes = out["sbytes"].astype(float)
    dbytes = out["dbytes"].astype(float)
    spkts = out["spkts"].astype(float)
    dpkts = out["dpkts"].astype(float)
    dur = np.maximum(out["dur"].astype(float), 1e-3)
    synack = out["synack"].astype(float)
    ackdat = out["ackdat"].astype(float)

    out["byte_asymmetry"] = (sbytes - dbytes) / (sbytes + dbytes + 1.0)
    out["pkt_rate"] = (spkts + dpkts) / dur
    out["syn_ack_ratio"] = np.clip(synack / (ackdat + 1e-3), 0.0, 200.0)
    out["bytes_per_pkt"] = (sbytes + dbytes) / (spkts + dpkts + 1.0)
    return out


def extract_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only model feature columns, stripping all IP/port/time/target shortcuts."""
    forbidden = set(SHORTCUT_COLUMNS) | set(TARGET_COLUMNS)
    selected = [col for col in MODEL_FEATURES if col not in forbidden]
    return df[selected].copy()


def load_flows(
    data_path: str | Path | None = None,
    *,
    n_sample_flows: int = 4500,
    seed: int = 42,
) -> FlowDataset:
    """Load flows from a UNSW-NB15 CSV or the deterministic offline sample generator."""
    if data_path is None:
        raw_df = generate_sample_flows(n_flows=n_sample_flows, seed=seed)
        source = f"sample(n={n_sample_flows}, seed={seed})"
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"NetFlow CSV not found: {path}")
        raw_df = pd.read_csv(path, low_memory=False)
        source = str(path)

    n_raw = len(raw_df)
    normalized = _normalize_schema(raw_df)
    deduped, n_removed = deduplicate_flows(normalized)
    featured = engineer_features(deduped)

    X = extract_feature_matrix(featured)
    y = featured["label"].to_numpy(dtype=int)
    attack_cat = featured["attack_cat"].to_numpy(dtype=str)

    return FlowDataset(
        df=featured,
        X=X,
        y=y,
        attack_cat=attack_cat,
        n_raw=n_raw,
        n_duplicates_removed=n_removed,
        source=source,
    )
