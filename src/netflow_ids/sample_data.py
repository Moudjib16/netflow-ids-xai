"""Deterministic synthetic NetFlow generator for offline demo and testing.

Produces realistic NetFlow records modeled after UNSW-NB15 with four attack
families (DoS, Recon, BruteForce, Exfiltration), host-level behavioral
fingerprints, noisy benign edge cases (backups, health checks, CI automation),
temporal drift in the final window, and ~3% exact duplicate collector retries.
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
                "rate_mult": float(rng.uniform(0.7, 1.4)),
                "ct_bias": int(rng.integers(0, 6)),
            }
        )
    return hosts


def generate_sample_flows(n_flows: int = 4500, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic NetFlow DataFrame with benign and attack traffic."""
    rng = np.random.default_rng(seed)

    # 7-day capture window starting 2026-12-01 00:00:00 UTC
    base_ts = 1796083200.0
    horizon_s = 7 * 24 * 3600.0
    # Align host-lease turnover slightly after the 75% temporal split boundary
    # so the final window naturally contains unseen hosts + persistent servers.
    turnover_ts = base_ts + 0.76 * horizon_s

    n_hosts = 120
    hosts = _make_hosts(rng, n_hosts)

    early_attack_hosts = list(range(0, 18))
    late_attack_hosts = list(range(18, 30))
    early_benign_hosts = list(range(30, 80))
    late_benign_hosts = list(range(80, 108))
    persistent_benign_hosts = list(range(108, n_hosts))

    dst_servers = [f"172.16.{i // 10}.{20 + (i % 10) * 5}" for i in range(40)]

    n_unique = int(n_flows * 0.97)
    n_dups = n_flows - n_unique

    records: list[dict[str, object]] = []

    attack_ratio = 0.14
    n_attacks = int(n_unique * attack_ratio)
    n_normal = n_unique - n_attacks

    # --- Benign flows ---
    for _ in range(n_normal):
        ts = float(base_ts + rng.uniform(0.0, horizon_s))
        if ts < turnover_ts:
            pool = early_benign_hosts if rng.random() < 0.88 else persistent_benign_hosts
        else:
            pool = late_benign_hosts if rng.random() < 0.88 else persistent_benign_hosts
        host = hosts[int(rng.choice(pool))]

        archetype = float(rng.random())
        service = str(
            rng.choice(
                ["https", "http", "dns", "ssh", "smtp", "ftp", "other"],
                p=[0.35, 0.24, 0.20, 0.08, 0.05, 0.03, 0.05],
            )
        )
        proto = "udp" if service == "dns" else ("tcp" if rng.random() < 0.94 else "icmp")

        if archetype < 0.04:
            # Noisy benign: outbound backup / telemetry upload (overlaps with Exfiltration)
            service = str(rng.choice(["https", "other", "ftp"], p=[0.55, 0.30, 0.15]))
            proto = "tcp"
            dur = float(rng.uniform(2.5, 42.0))
            spkts = int(rng.integers(25, 160))
            dpkts = int(rng.integers(4, 30))
            sbytes = int(spkts * rng.uniform(450, 1250))
            dbytes = int(dpkts * rng.uniform(60, 220))
            state = str(rng.choice(["CON", "FIN"], p=[0.55, 0.45]))
            synack = float(rng.uniform(0.006, 0.055))
            ackdat = float(rng.uniform(0.008, 0.07))
            ct_srv_src = int(rng.integers(2, 11) + host["ct_bias"])
            ct_dst_ltm = int(rng.integers(2, 10))
            dst_port = {"https": 443, "ftp": 21}.get(service, 8443)
        elif archetype < 0.08:
            # Noisy benign: health-check / vulnerability scanner / CI SSH burst
            service = str(rng.choice(["ssh", "http", "other"], p=[0.4, 0.35, 0.25]))
            proto = "tcp"
            dur = float(rng.uniform(0.01, 1.4))
            spkts = int(rng.integers(2, 22))
            dpkts = int(rng.integers(1, 16))
            sbytes = int(spkts * rng.uniform(55, 190))
            dbytes = int(dpkts * rng.uniform(50, 175))
            state = str(rng.choice(["FIN", "RST", "REQ"], p=[0.45, 0.35, 0.20]))
            synack = float(rng.uniform(0.015, 0.11))
            ackdat = float(rng.uniform(0.004, 0.06))
            ct_srv_src = int(rng.integers(8, 22) + host["ct_bias"])
            ct_dst_ltm = int(rng.integers(6, 20))
            dst_port = {"ssh": 22, "http": 80}.get(service, int(rng.integers(1024, 9000)))
        elif service == "dns":
            dur = float(rng.lognormal(-3.1, 0.75))
            spkts = int(rng.integers(1, 5))
            dpkts = int(rng.integers(1, 5))
            sbytes = int(spkts * rng.uniform(55, 115))
            dbytes = int(dpkts * rng.uniform(85, 260))
            state = "CON"
            synack = 0.0
            ackdat = 0.0
            ct_srv_src = int(rng.integers(1, 9) + host["ct_bias"])
            ct_dst_ltm = int(rng.integers(1, 9))
            dst_port = 53
        else:
            dur = float(rng.lognormal(-0.7, 1.15))
            spkts = int(rng.integers(3, 38))
            dpkts = int(rng.integers(3, 48))
            sbytes = int(spkts * rng.uniform(70, 340))
            dbytes = int(dpkts * rng.uniform(160, 950))
            state = str(rng.choice(["FIN", "CON", "RST"], p=[0.64, 0.30, 0.06]))
            synack = float(rng.uniform(0.002, 0.055))
            ackdat = float(rng.uniform(0.003, 0.065))
            ct_srv_src = int(rng.integers(1, 8) + host["ct_bias"])
            ct_dst_ltm = int(rng.integers(1, 9))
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
                "ct_srv_src": ct_srv_src,
                "ct_dst_ltm": ct_dst_ltm,
                "label": 0,
                "attack_cat": "Normal",
            }
        )

    # --- Attack flows ---
    family_probs = [0.29, 0.27, 0.24, 0.20]  # DoS, Recon, BruteForce, Exfiltration
    families = rng.choice(ATTACK_FAMILIES, size=n_attacks, p=family_probs)

    for family in families:
        is_late = rng.random() < 0.26
        if is_late:
            host = hosts[int(rng.choice(late_attack_hosts))]
            ts = float(rng.uniform(turnover_ts, base_ts + horizon_s))
            # Late-window attacker campaigns are stealthier (concept drift).
            stealth = 0.65
            host_ttl = int(rng.choice([64, 128]))
        else:
            host = hosts[int(rng.choice(early_attack_hosts))]
            ts = float(rng.uniform(base_ts, turnover_ts))
            stealth = 1.0
            # Early attack hosts share a slightly narrower TTL/burst signature
            # that random splits can exploit via host memorization.
            host_ttl = int(host["ttl_base"])

        host_burst_sig = float(host["rate_mult"])
        host_ct_bias = int(host["ct_bias"])

        if family == "DoS":
            dur = float(rng.uniform(0.002, 0.35) / stealth)
            proto = str(rng.choice(["tcp", "udp", "icmp"], p=[0.65, 0.25, 0.10]))
            service = str(rng.choice(["http", "https", "dns", "other"], p=[0.4, 0.3, 0.15, 0.15]))
            state = str(rng.choice(["INT", "REQ", "RST", "FIN"], p=[0.42, 0.33, 0.15, 0.10]))
            spkts = int(max(8, rng.integers(20, 150) * stealth))
            dpkts = int(rng.integers(0, 6))
            sbytes = int(spkts * rng.uniform(54, 210))
            dbytes = int(dpkts * rng.uniform(40, 130))
            synack = float(rng.uniform(0.04, 0.26) * stealth)
            ackdat = float(rng.uniform(0.001, 0.02))
            ct_srv_src = int(rng.integers(8, 30) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(10, 38) * stealth)
            dst_port = int(rng.choice([80, 443, 53]))

        elif family == "Recon":
            dur = float(rng.uniform(0.001, 0.14) / stealth)
            proto = str(rng.choice(["tcp", "udp"], p=[0.8, 0.2]))
            service = str(rng.choice(["other", "http", "ssh", "https"], p=[0.50, 0.22, 0.16, 0.12]))
            state = str(rng.choice(["REQ", "RST", "INT", "FIN"], p=[0.38, 0.36, 0.16, 0.10]))
            spkts = int(rng.integers(1, 7))
            dpkts = int(rng.integers(0, 4))
            sbytes = int(spkts * rng.uniform(44, 110))
            dbytes = int(dpkts * rng.uniform(40, 110))
            synack = float(rng.uniform(0.015, 0.14) * stealth)
            ackdat = float(rng.uniform(0.001, 0.02))
            ct_srv_src = int(rng.integers(7, 26) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(8, 30) * stealth)
            dst_port = int(rng.integers(20, 10000))

        elif family == "BruteForce":
            dur = float(rng.uniform(0.10, 2.6))
            proto = "tcp"
            service = str(rng.choice(["ssh", "ftp", "http", "https"], p=[0.48, 0.22, 0.20, 0.10]))
            state = str(rng.choice(["FIN", "RST", "CON"], p=[0.50, 0.38, 0.12]))
            spkts = int(rng.integers(6, 25))
            dpkts = int(rng.integers(4, 22))
            sbytes = int(spkts * rng.uniform(80, 240))
            dbytes = int(dpkts * rng.uniform(70, 230))
            synack = float(rng.uniform(0.012, 0.10) * stealth)
            ackdat = float(rng.uniform(0.010, 0.085))
            ct_srv_src = int(rng.integers(9, 30) * stealth + host_ct_bias)
            ct_dst_ltm = int(rng.integers(6, 20) * stealth)
            dst_port = {"ssh": 22, "ftp": 21, "http": 80, "https": 443}[service]

        else:  # Exfiltration (hardest family, especially under late stealth drift)
            dur = float(rng.uniform(3.0, 55.0))
            proto = str(rng.choice(["tcp", "udp"], p=[0.84, 0.16]))
            service = str(rng.choice(["https", "dns", "other", "ftp"], p=[0.48, 0.18, 0.24, 0.10]))
            state = str(rng.choice(["CON", "FIN"], p=[0.55, 0.45]))
            spkts = int(max(12, rng.integers(28, 220) * stealth))
            dpkts = int(rng.integers(4, 34))
            sbytes = int(spkts * rng.uniform(520, 1380))
            dbytes = int(dpkts * rng.uniform(60, 240))
            synack = float(rng.uniform(0.004, 0.055))
            ackdat = float(rng.uniform(0.006, 0.075))
            ct_srv_src = int(rng.integers(2, 11) + host_ct_bias)
            ct_dst_ltm = int(rng.integers(2, 10))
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
                "sttl": host_ttl,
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
