"""Exp.4 localization plots: read results/exp4_summary.csv,
print aggregate table, write lateral RMS + max offset bars.

Save as python/plot_exp4.py and run from the repo root:
    python python/plot_exp4.py
"""
import csv
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = "results/exp4_summary.csv"
ORDER = ["truth", "mcl_noise", "mcl_noise_filtered",
         "kidnapped", "kidnapped_filtered"]


def mean(rows, key):
    return statistics.fmean(float(r[key]) for r in rows)


def main():
    groups = defaultdict(list)
    with open(SUMMARY, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["variant"]].append(row)

    print("variant success lateral_until lateral_max arrival_abs "
          "guard shifted")
    stats = {}
    for name in ORDER:
        rows = groups[name]
        success = sum(int(r["success"]) for r in rows)
        stats[name] = (mean(rows, "lateral_rms_until_arrival"),
                       mean(rows, "lateral_max_abs"))
        print(f"{name} {success}/{len(rows)} "
              f"{stats[name][0]:.4f} {stats[name][1]:.4f} "
              f"{mean(rows, 'arrival_lateral_abs'):.4f} "
              f"{sum(int(r['mpc_guard_cycles']) for r in rows)} "
              f"{sum(int(r['mpc_shifted_cycles']) for r in rows)}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = range(len(ORDER))
    axes[0].bar(x, [stats[n][0] for n in ORDER])
    axes[0].set_xticks(list(x), ORDER, rotation=25, ha="right",
                       fontsize=8)
    axes[0].set_ylabel("lateral RMS until arrival (m)")
    axes[0].set_title("Exp.4 tracking degradation")
    axes[1].bar(x, [stats[n][1] for n in ORDER])
    axes[1].set_xticks(list(x), ORDER, rotation=25, ha="right",
                       fontsize=8)
    axes[1].set_ylabel("max |lateral error| mean (m)")
    axes[1].set_title("Worst lateral excursion")
    fig.tight_layout()
    fig.savefig("results/exp4_localization.png", dpi=150)
    print("wrote results/exp4_localization.png")


if __name__ == "__main__":
    main()
