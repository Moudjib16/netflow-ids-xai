# netflow-ids-xai

[![CI](https://github.com/Moudjib16/netflow-ids-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/Moudjib16/netflow-ids-xai/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lean, leakage-free network intrusion detection pipeline with **per-alert SHAP explanations** and **SOC false-positive cost analysis**.

Most public IDS notebooks evaluate models with a random train/test split and report ROC-AUC or accuracy. On real NetFlow telemetry, that hides two severe issues: **data leakage** (the same compromised hosts and attack bursts appear in both train and test) and **alert fatigue** (a 5% false-positive rate on millions of daily flows overwhelms a SOC). `netflow-ids-xai` addresses both directly:

- **Deduplication & shortcut removal**: drops exact collector-retry duplicates and strips IP addresses, ports, and timestamps from model features.
- **Leakage audit**: compares a naive random split against a strict **temporal + host-grouped split** (zero host overlap, `max(train_time) < min(test_time)`).
- **SOC-realistic evaluation**: compares Logistic Regression against XGBoost using PR-AUC, **Recall @ FPR <= 1%** and **<= 0.1%**, expected triage cost per 10k flows, and per-attack-family recall (`DoS`, `Recon`, `BruteForce`, `Exfiltration`).
- **Actionable SHAP triage**: maps per-alert TreeSHAP attributions back to concrete network semantics (`byte_asymmetry`, `syn_ack_ratio`, `pkt_rate`, `dur`, connection bursts) and outputs deterministic JSON plus a self-contained single-file HTML report ([`docs/demo-report.html`](docs/demo-report.html)).

---

## Quickstart (Offline, ~2.5s)

Requires Python 3.12 (`uv` or `pip`).

```bash
git clone https://github.com/Moudjib16/netflow-ids-xai.git
cd netflow-ids-xai
uv sync --extra dev

# Run the offline end-to-end demo (writes out/report.json and out/report.html)
uv run netflow-ids demo --output-dir out
```

With standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
netflow-ids demo --output-dir out
```

### CLI Commands

```bash
# 1. Audit naive random vs temporal + host-grouped splits
netflow-ids audit
netflow-ids audit --data path/to/UNSW-NB15_1.csv --json

# 2. Train models on a leak-free split and save the calibrated XGBoost bundle
netflow-ids train --data path/to/UNSW-NB15_1.csv --model-out out/xgb-ids.joblib

# 3. Score flows and generate SHAP alert explanations (JSON + HTML)
netflow-ids score --model out/xgb-ids.joblib --data path/to/UNSW-NB15_2.csv --output-dir out
```

### Docker

```bash
docker build -t netflow-ids-xai .
docker run --rm netflow-ids-xai
```

---

## Leakage Audit Results (Offline Sample Dataset)

On the bundled 4,500-flow dataset (135 exact duplicates removed -> 4,365 clean flows across 120 hosts and 7 days), a naive random split leaks **100% of test hosts** and violates chronological ordering, inflating Recall @ 1% FPR by **+35.1 percentage points**:

| Split Strategy | Train / Test | Host Overlap | Time Order | PR-AUC | Recall @ 1% FPR | Recall @ 0.1% FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_random` | 3,273 / 1,092 | 119 (100.0%) | FAIL | 0.9745 | 89.54% | 63.40% |
| `temporal_host` | 2,623 / 942 | 0 (0.0%) | PASS | 0.9028 | 54.48% | 33.79% |
| **Inflation (`naive - temporal_host`)** | — | — | — | **+0.0718** | **+35.06%** | **+29.61%** |

---

## SOC Evaluation & False-Positive Cost Analysis

Evaluated on the strict `temporal_host` test set (942 future flows from unseen hosts). Cost assumes **$15** analyst triage cost per false positive and **$500** expected incident cost per missed attack, normalized per 10,000 flows:

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 0.1% FPR | FP / 10k Benign (@ 1%) | Expected Cost / 10k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` | 0.7951 | 0.9644 | 25.52% | 19.31% | 87.8 | $574,363 |
| `XGBoost` | **0.9126** | **0.9825** | **61.38%** | **31.03%** | 87.8 | **$298,355** |

### Per-Attack-Family Recall @ 1% FPR

| Model | DoS | Recon | Exfiltration | BruteForce |
| :--- | :---: | :---: | :---: | :---: |
| `LogisticRegression` | 68.42% | 7.32% | 24.14% | 2.70% |
| `XGBoost` | **86.84%** | **65.85%** | **48.28%** | **40.54%** |

At the same 1% false-positive alert budget, XGBoost more than doubles overall recall and cuts expected SOC cost nearly in half. Stealthier late-window `BruteForce` and `Exfiltration` flows remain the hardest to separate from noisy benign backups and CI SSH bursts without raising false alarms.

A full rendered sample report with per-alert SHAP bars is committed at [`docs/demo-report.html`](docs/demo-report.html).

---

## Project Layout

```text
src/netflow_ids/
├── sample_data.py   # Deterministic 7-day NetFlow generator with drift & duplicates
├── data.py          # UNSW-NB15 / sample loader, deduplication, leak-free features
├── splits.py        # Naive random vs temporal + host-grouped split & leakage checks
├── model.py         # Logistic Regression & XGBoost pipelines + threshold calibration
├── metrics.py       # PR-AUC, Recall @ fixed FPR, SOC cost, per-family recall
├── explain.py       # Per-alert TreeSHAP attributions + JSON & XSS-safe HTML report
└── cli.py           # demo, audit, train, and score CLI commands
tests/               # Zero-leakage, FPR calibration, SHAP validity, XSS, CLI tests
docs/demo-report.html
```

---

## Testing & Linting

```bash
uv run ruff check src tests
uv run pytest
```

---

## Limitations

- **Single-flow scope**: features describe individual NetFlow records plus short exporter counters (`ct_srv_src`, `ct_dst_ltm`). Multi-stage lateral movement or slow low-volume exfiltration across hours benefits from host-graph or session-window aggregation.
- **Bundled sample vs. live telemetry**: the offline demo uses a deterministic synthetic dataset modeled after UNSW-NB15 schemas so anyone can run and verify the pipeline in seconds. Real enterprise traffic exhibits heavier protocol diversity, NAT translation, and encrypted payload opacity; pass `--data` with real UNSW-NB15 CSVs for benchmark experiments.
- **UNSW-NB15 pre-split CSVs**: Kaggle's pre-split UNSW-NB15 training/testing files omit `srcip` and `stime`. When those columns are absent, `data.py` falls back to sequential indices and bucketed host IDs—full raw UNSW-NB15 CSVs (`UNSW-NB15_1..4.csv`) are recommended for authentic host-grouped temporal audits.
- **Static cost model & SHAP caveats**: the $15 FP / $500 FN cost ratio is an illustrative SOC baseline and should be tuned to organizational SLAs. TreeSHAP attributions explain the model's learned associations, not causal proof of compromise.

## License

MIT — see [LICENSE](LICENSE).
