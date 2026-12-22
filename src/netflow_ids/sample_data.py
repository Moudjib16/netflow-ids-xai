"""Deterministic synthetic NetFlow generator for offline demo and testing.

Produces realistic NetFlow records modeled after UNSW-NB15 with four attack
families (DoS, Recon, BruteForce, Exfiltration), host-level behavioral
fingerprints, temporal drift in the final window, and ~3% exact duplicate
collector retries so deduplication and leakage audits behave realistically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATTACK_FAMILIES = ("DoS", "Recon", "BruteForce", "Exfiltration")


def _make_hosts(rng: np.random.Generator, n_hosts: int) -> list[dict[str, object]]:
    hosts: list[dict[str, object]] = []
    for idx in range(n_hosts):
        subnet = 10 + (idx // 30)
        octet = 10 + (idx % 30) * 7
        hosts.append(
            {
                "ip": f"10.{subnet}.1.{octet}",
                "ttl_base": int(rng.choice([31, 62, 64, 128, 254])),
                "rate_mult": float(rng.uniform(0.75, 1.35)),
                "ct_bias": int(rng.integers(0, 4)),
            }
        )
    return hosts


def generate_sample_flows(n_flows: int = 4500, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic NetFlow DataFrame with benign and attack traffic."""
    rng = np.random.default_rng(seed)

    # 7-day capture window starting 2026-12-01 00:00:00 UTC
    base_ts = 1796083200.0
    horizon_s = 7 * 24 * 3600.0
    drift_cutoff = base_ts + 0.72 * horizon_s

    n_hosts = 120
    hosts = _make_hosts(rng, n_hosts)

    # Reserve distinct subsets of hosts for early vs late attack campaigns
    # while keeping benign hosts active across the week.
    early_attack_hosts = list(range(0, 18))
    late_attack_hosts = list(range(18, 30))
    benign_only_hosts = list(range(30, n_hosts))

    dst_servers = [f"172.16.{i // 10}.{20 + (i % 10) * 5}" for i in range(40)]

    n_unique = int(n_flows * 0.97)
    n_dups = n_flows - n_unique

    records: list[dict[str, object]] = []

    # Class proportions: ~86% Normal, ~14% attacks
    attack_ratio = 0.14
    n_attacks = int(n_unique * attack_ratio)
    n_normal = n_unique - n_attacks

    # --- Benign flows ---
    for _ in range(n_normal):
        host_idx = int(rng.choice(benign_only_hosts if rng.random() < 0.82 else range(n_hosts)))
        host = hosts[host_idx]
        ts = float(base_ts + rng.uniform(0.0, horizon_s))
        is_noisy_benign = rng.random() < 0.06  # backups, health checks, scanners

        service = str(
            rng.choice(
                ["https", "http", "dns", "ssh", "smtp", "ftp", "other"],
                p=[0.36, 0.24, 0.20, 0.07, 0.05, 0.03, 0.05],
            )
        )
        proto = "udp" if service == "dns" else ("tcp" if rng.random() < 0.94 else "icmp")

        if service == "dns":
            dur = float(rng.lognormal(-3.2, 0.7))
            spkts = int(rng.integers(1, 5))
            dpkts = int(rng.integers(1, 5))
            sbytes = int(spkts * rng.uniform(55, 110))
            dbytes = int(dpkts * rng.uniform(90, 260))
            state = "CON"
            synack = 0.0
            ackdat = 0.0
            dst_port = 53
        elif is_noisy_benign:
            # Backup or monitoring burst that mimics some attack traits
            dur = float(rng.lognormal(1.2, 0.9))
            spkts = int(rng.integers(18, 120))
            dpkts = int(rng.integers(4, 50))
            sbytes = int(spkts * rng.uniform(400, 1250))
            dbytes = int(dpkts * rng.uniform(60, 450))
            state = str(rng.choice(["FIN", "CON", "RST"], p=[0.6, 0.3, 0.1]))
            synack = float(rng.uniform(0.005, 0.08))
            ackdat = float(rng.uniform(0.005, 0.06))
            dst_port = int(rng.choice([443, 22, 8080, 9100]))
        else:
            dur = float(rng.lognormal(-0.8, 1.1))
            spkts = int(rng.integers(3, 35))
            dpkts = int(rng.integers(3, 45))
            sbytes = int(spkts * rng.uniform(70, 320))
            dbytes = int(dpkts * rng.uniform(180, 950))
            state = str(rng.choice(["FIN", "CON", "RST"], p=[0.65, 0.30, 0.05]))
            synack = float(rng.uniform(0.002, 0.045))
            ackdat = float(rng.uniform(0.003, 0.055))
            dst_port = {"https": 443, "http": 80, "ssh": 22, "smtp": 25, "ftp": 21}.get(
                service, int(rng.integers(1024, 9000))
            )

        dur = max(dur, 0.001)
        rate = float(((spkts + dpkts) / dur) * host["rate_mult"])
        records.append(
            {
                "timestamp": round(ts, 3),
                "src_ip": host["ip"],
                "dst_ip": str(rng.choice(dst_servers)),
                "src_port": int(rng.integers(1024, 65535)),
                "dst_port": dst_port,
                "dur": round(dur, 6),
                "proto": proto,
                "service": service,
                "state": state,
                "spkts": spkts,
                "dpkts": dpkts,
                "sbytes": sbytes,
                "dbytes": dbytes,
                "rate": round(rate, 3),
                "sttl": int(host["ttl_base"]),
                "dttl": int(rng.choice([60, 64, 128, 252])),
                "synack": round(synack, 6),
                "ackdat": round(ackdat, 6),
                "ct_srv_src": int(rng.integers(1, 7) + host["ct_bias"]),
                "ct_dst_ltm": int(rng.integers(1, 8)),
                "label": 0,
                "attack_cat": "Normal",
            }
        )

    # --- Attack flows ---
    family_probs = [0.30, 0.28, 0.24, 0.18]  # DoS, Recon, BruteForce, Exfiltration
    families = rng.choice(ATTACK_FAMILIES, size=n_attacks, p=family_probs)

    for family in families:
        is_late = rng.random() < 0.28
        if is_late:
            host = hosts[int(rng.choice(late_attack_hosts))]
            ts = float(rng.uniform(drift_cutoff, base_ts + horizon_s))
            stealth = 0.78  # late-window attacks are slightly less loud
        else:
            host = hosts[int(rng.choice(early_attack_hosts))]
            ts = float(rng.uniform(base_ts, drift_cutoff))
            stealth = 1.0

        # Host-specific campaign quirk: leaks strongly under random split!
        host_burst_sig = float(host["rate_mult"])
        host_ct_bias = int(host["ct_bias"])

        if family == "DoS":
            dur = float(rng.uniform(0.002, 0.25) / stealth)
            proto = str(rng.choice(["tcp", "udp", "icmp"], p=[0.65, 0.25, 0.10]))
            service = str(rng.choice(["http", "https", "dns", "other"], p=[0.4, 0.3, 0.15, 0.15]))
            state = str(rng.choice(["INT", "REQ", "RST"], p=[0.50, 0.35, 0.15]))
            spkts = int(rng.integers(25, 160) * stealth)
            dpkts = int(rng.integers(0, 4))
            sbytes = int(spkts * rng.uniform(54, 180))
            dbytes = int(dpkts * rng.uniform(40, 100))
            synack = float(rng.uniform(0.06, 0.28) * stealth)
            ackdat = float(rng.uniform(0.001, 0.015))
            ct_srv_src = int(rng.integers(10, 32) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(14, 42) * stealth)
            dst_port = int(rng.choice([80, 443, 53]))

        elif family == "Recon":
            dur = float(rng.uniform(0.001, 0.09))
            proto = str(rng.choice(["tcp", "udp"], p=[0.8, 0.2]))
            service = str(rng.choice(["other", "http", "ssh", "https"], p=[0.55, 0.2, 0.15, 0.1]))
            state = str(rng.choice(["REQ", "RST", "INT"], p=[0.45, 0.40, 0.15]))
            spkts = int(rng.integers(1, 5))
            dpkts = int(rng.integers(0, 3))
            sbytes = int(spkts * rng.uniform(44, 90))
            dbytes = int(dpkts * rng.uniform(40, 75))
            synack = float(rng.uniform(0.02, 0.14) * stealth)
            ackdat = float(rng.uniform(0.001, 0.012))
            ct_srv_src = int(rng.integers(8, 28) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(10, 35) * stealth)
            dst_port = int(rng.integers(20, 10000))

        elif family == "BruteForce":
            dur = float(rng.uniform(0.12, 2.2))
            proto = "tcp"
            service = str(rng.choice(["ssh", "ftp", "http"], p=[0.55, 0.25, 0.20]))
            state = str(rng.choice(["FIN", "RST"], p=[0.55, 0.45]))
            spkts = int(rng.integers(7, 24))
            dpkts = int(rng.integers(5, 20))
            sbytes = int(spkts * rng.uniform(85, 210))
            dbytes = int(dpkts * rng.uniform(75, 190))
            synack = float(rng.uniform(0.015, 0.09))
            ackdat = float(rng.uniform(0.015, 0.08))
            ct_srv_src = int(rng.integers(12, 34) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(8, 22) * stealth)
            dst_port = {"ssh": 22, "ftp": 21, "http": 80}[service]

        else:  # Exfiltration
            dur = float(rng.uniform(3.5, 55.0))
            proto = str(rng.choice(["tcp", "udp"], p=[0.82, 0.18]))
            service = str(rng.choice(["https", "dns", "other", "ftp"], p=[0.45, 0.22, 0.23, 0.10]))
            state = str(rng.choice(["CON", "FIN"], p=[0.55, 0.45]))
            spkts = int(rng.integers(35, 240) * stealth)
            dpkts = int(rng.integers(4, 28))
            sbytes = int(spkts * rng.uniform(650, 1420))
            dbytes = int(dpkts * rng.uniform(55, 160))
            synack = float(rng.uniform(0.005, 0.05))
            ackdat = float(rng.uniform(0.008, 0.07))
            ct_srv_src = int(rng.integers(2, 10) + host_ct_bias)
            ct_dst_ltm = int(rng.integers(2, 9))
            dst_port = {"https": 443, "dns": 53, "ftp": 21}.get(service, 8443)

        dur = max(dur, 0.001)
        rate = float(((spkts + dpkts) / dur) * host_burst_sig)
        records.append(
            {
                "timestamp": round(ts, 3),
                "src_ip": host["ip"],
                "dst_ip": str(rng.choice(dst_servers)),
                "src_port": int(rng.integers(1024, 65535)),
                "dst_port": dst_port,
                "dur": round(dur, 6),
                "proto": proto,
                "service": service,
                "state": state,
                "spkts": spkts,
                "dpkts": dpkts,
                "sbytes": sbytes,
                "dbytes": dbytes,
                "rate": round(rate, 3),
                "sttl": int(host["ttl_base"]),
                "dttl": int(rng.choice([0, 60, 64, 128])),
                "synack": round(synack, 6),
                "ackdat": round(ackdat, 6),
                "ct_srv_src": ct_srv_src,
                "ct_dst_ltm": ct_dst_ltm,
                "label": 1,
                "attack_cat": str(family),
            }
        )

    df = pd.DataFrame(records)

    # Inject exact collector-retry duplicates (~3%)
    if n_dups > 0:
        dup_indices = rng.choice(len(df), size=n_dups, replace=True)
        df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return df
