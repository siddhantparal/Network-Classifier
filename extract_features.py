"""
Encrypted Traffic Classification — Phase 2: Feature Extraction
================================================================
Parses 4 .pcap files and extracts flow-level statistical features.
Output: D:/Traffic/traffic_dataset.csv (labeled, ready for ML)

Traffic classes:
    0 = YouTube
    1 = GMeet
    2 = Download
    3 = Browsing
"""

import pyshark
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ────────────────────────────────────────────────────────────

PCAP_FILES = {
    "youtube":   r"D:\Traffic\youtube_traffic.pcap",
    "gmeet":     r"D:\Traffic\gmeet_traffic.pcap",
    "download":  r"D:\Traffic\download_traffic.pcap",
    "browsing":  r"D:\Traffic\browsing_traffic.pcap",
}

OUTPUT_CSV  = r"D:\Traffic\traffic_dataset.csv"
FLOW_TIMEOUT = 60        # seconds — split into new flow after this idle gap
MIN_PACKETS  = 5         # discard flows with fewer than this many packets
TSHARK_PATH  = r"D:\Program Files\Wireshark\tshark.exe"

# ── Flow key helper ───────────────────────────────────────────────────────────

def get_flow_key(pkt):
    """Return a canonical 5-tuple (src_ip, dst_ip, src_port, dst_port, proto)."""
    try:
        proto = pkt.transport_layer          # 'TCP' / 'UDP' / None
        src   = pkt.ip.src
        dst   = pkt.ip.dst
        sp    = int(pkt[proto].srcport)
        dp    = int(pkt[proto].dstport)
        # Canonical: always put the lower port first so A→B == B→A
        if (src, sp) > (dst, dp):
            src, dst, sp, dp = dst, src, dp, sp
        return (src, dst, sp, dp, proto)
    except Exception:
        return None

# ── Per-flow feature computation ──────────────────────────────────────────────

def compute_features(packets_info, label):
    """
    packets_info: list of (timestamp_float, pkt_length_int)
    Returns a dict of statistical features + label.
    """
    timestamps = np.array([p[0] for p in packets_info])
    lengths    = np.array([p[1] for p in packets_info], dtype=float)

    # Inter-arrival times
    iats = np.diff(timestamps) if len(timestamps) > 1 else np.array([0.0])

    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
    total_bytes = lengths.sum()

    return {
        # Volume
        "packet_count":        len(lengths),
        "total_bytes":         total_bytes,
        "mean_pkt_size":       lengths.mean(),
        "std_pkt_size":        lengths.std(),
        "min_pkt_size":        lengths.min(),
        "max_pkt_size":        lengths.max(),
        "median_pkt_size":     np.median(lengths),

        # Timing
        "flow_duration":       round(duration, 6),
        "mean_iat":            iats.mean(),
        "std_iat":             iats.std(),
        "min_iat":             iats.min(),
        "max_iat":             iats.max(),
        "median_iat":          np.median(iats),

        # Rate
        "bytes_per_second":    total_bytes / duration if duration > 0 else 0.0,
        "packets_per_second":  len(lengths) / duration if duration > 0 else 0.0,

        # Burst (packets arriving within 10 ms of each other)
        "burst_count":         int((iats < 0.01).sum()),
        "burst_ratio":         (iats < 0.01).sum() / len(iats) if len(iats) > 0 else 0.0,

        # Label
        "label": label,
    }

# ── Main extraction loop ──────────────────────────────────────────────────────

def extract_from_pcap(pcap_path, label):
    """
    Reads a .pcap file, groups packets into flows, computes features per flow.
    Returns a list of feature dicts.
    """
    print(f"\n  Processing: {os.path.basename(pcap_path)}  (label={label})")

    # flows dict: flow_key → list of (timestamp, length)
    flows      = {}
    # last seen time per flow (for timeout splitting)
    last_seen  = {}

    cap = pyshark.FileCapture(
        pcap_path,
        display_filter="tls or quic or udp or tcp",
        keep_packets=False,
        tshark_path=TSHARK_PATH
    )

    pkt_count = 0
    for pkt in cap:
        try:
            fkey = get_flow_key(pkt)
            if fkey is None:
                continue

            ts  = float(pkt.sniff_timestamp)
            ln  = int(pkt.length)

            # Flow timeout — start a new flow if gap > FLOW_TIMEOUT
            if fkey in last_seen and (ts - last_seen[fkey]) > FLOW_TIMEOUT:
                # archive old flow under a unique sub-key
                old_key = fkey + (last_seen[fkey],)
                flows[old_key] = flows.pop(fkey)

            flows.setdefault(fkey, []).append((ts, ln))
            last_seen[fkey] = ts
            pkt_count += 1

        except Exception:
            continue

    cap.close()
    print(f"    Packets read : {pkt_count}")
    print(f"    Flows found  : {len(flows)}")

    # Compute features for each flow
    records = []
    skipped = 0
    for fkey, pkts in flows.items():
        if len(pkts) < MIN_PACKETS:
            skipped += 1
            continue
        records.append(compute_features(pkts, label))

    print(f"    Flows kept   : {len(records)}  (skipped {skipped} short flows)")
    return records

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Encrypted Traffic Feature Extractor")
    print("=" * 60)

    label_map = {"youtube": 0, "gmeet": 1, "download": 2, "browsing": 3}
    all_records = []

    for name, path in PCAP_FILES.items():
        if not os.path.exists(path):
            print(f"\n  [ERROR] File not found: {path}")
            print(f"  Make sure the file exists and the path is correct.")
            continue
        records = extract_from_pcap(path, label_map[name])
        all_records.extend(records)

    if not all_records:
        print("\n[ERROR] No data extracted. Check your file paths.")
        return

    df = pd.DataFrame(all_records)

    # ── Dataset summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Dataset Summary")
    print("=" * 60)
    label_names = {0: "YouTube", 1: "GMeet", 2: "Download", 3: "Browsing"}
    for lbl, name in label_names.items():
        count = (df["label"] == lbl).sum()
        print(f"  {name:12s} : {count:5d} flows")
    print(f"  {'TOTAL':12s} : {len(df):5d} flows")
    print(f"  Features     : {df.shape[1] - 1}")

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n  Dataset saved to: {OUTPUT_CSV}")
    print("\n  Phase 2 complete. Ready for Phase 3 (ML training).")
    print("=" * 60)

if __name__ == "__main__":
    main()
