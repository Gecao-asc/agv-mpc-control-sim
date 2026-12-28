"""Exp.3 robustness plots: read results/exp3_summary.csv, print
aggregate table, write lateral RMS + final offset bar chart PNG.

Save as python/plot_exp3.py and run from the repo root:
    python python/plot_exp3.py
"""
import csv
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = "results/exp3_summary.csv"
ORDER = ["mpc_nominal", "mpc_tau_delay_on", "mpc_tau_delay_off",
         "mpc_gain", "mpc_drift", "mpc_combined",
         "pp_combined", "pid_combined"]


def mean(rows, key):
    return statistics.fmean(float(r[key]) for r in rows)


def main():
    groups = defaultdict(list)
    with open(SUMMARY, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["variant"]].append(row)

    print("variant success lateral_until heading_rms arrival_abs "
          "arrival_s fallback")
    stats = {}
    for name in ORDER:
        rows = groups[name]
        success = sum(int(r["success"]) for r in rows)
        arrivals = [float(r["arrival_time"]) for r in rows
                    if float(r["arrival_time"]) >= 0]
        final_abs = statistics.fmean(
            float(r["arrival_lateral_abs"]) for r in rows)
        stats[name] = (mean(rows, "lateral_rms_until_arrival"), final_abs)
        print(f"{name} {success}/{len(rows)} "
              f"{mean(rows, 'lateral_rms_until_arrival'):.4f} "
              f"{mean(rows, 'heading_rms'):.4f} "
              f"{final_abs:.4f} "
              f"{statistics.fmean(arrivals) if arrivals else -1:.2f} "
              f"{sum(int(r['mpc_fallback_cycles']) for r in rows)}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(ORDER))
    axes[0].bar(x, [stats[n][0] for n in ORDER])
    axes[0].set_xticks(list(x), ORDER, rotation=30, ha="right",
                       fontsize=8)
    axes[0].set_ylabel("lateral RMS mean (m)")
    axes[0].set_title("Exp.3 lateral RMS by mismatch")
    axes[1].bar(x, [stats[n][1] for n in ORDER])
    axes[1].axhline(0.15, color="red", linestyle="--", linewidth=1,
                    label="success limit 0.15")
    axes[1].set_xticks(list(x), ORDER, rotation=30, ha="right",
                       fontsize=8)
    axes[1].set_ylabel("arrival |lateral error| mean (m)")
    axes[1].set_title("Lateral offset at arrival")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/exp3_robustness.png", dpi=150)
    print("wrote results/exp3_robustness.png")


if __name__ == "__main__":
    main()
