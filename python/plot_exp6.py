"""Exp.6 trigger plots: read results/exp6_summary.csv, print
aggregate table with RMS degradation vs periodic, write
solve-rate vs degradation scatter PNG.

Save as python/plot_exp6.py and run from the repo root:
    python python/plot_exp6.py
"""
import csv
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = "results/exp6_summary.csv"
ORDER = ["periodic", "static_0p02", "static_0p05", "static_0p10",
         "dynamic_0p25", "dynamic_0p50", "dynamic_1p00"]


def mean(rows, key):
    return statistics.fmean(float(r[key]) for r in rows)


def main():
    groups = defaultdict(list)
    with open(SUMMARY, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["variant"]].append(row)

    base = mean(groups["periodic"], "lateral_rms_until_arrival")
    print("variant success solve_rate lateral_until rms_change_pct "
          "arrival_abs shifted")
    points = []
    for name in ORDER:
        rows = groups[name]
        success = sum(int(r["success"]) for r in rows)
        solves = sum(int(r["mpc_resolved_cycles"]) for r in rows)
        solve_rate = solves / (len(rows) * 500)
        lateral = mean(rows, "lateral_rms_until_arrival")
        change = (lateral / base - 1.0) * 100.0
        points.append((name, solve_rate, change))
        print(f"{name} {success}/{len(rows)} {solve_rate:.3f} "
              f"{lateral:.4f} {change:+.1f} "
              f"{mean(rows, 'arrival_lateral_abs'):.4f} "
              f"{sum(int(r['mpc_shifted_cycles']) for r in rows)}")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, rate, change in points:
        ax.scatter(rate, change)
        ax.annotate(name, (rate, change), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.axvline(0.6, color="red", linestyle="--", linewidth=1,
               label="40% fewer solves")
    ax.axhline(10.0, color="red", linestyle=":", linewidth=1,
               label="10% RMS degradation")
    ax.set_xlabel("solve rate (resolved / total cycles)")
    ax.set_ylabel("lateral RMS change vs periodic (%)")
    ax.set_title("Exp.6 event-triggered re-optimization tradeoff")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/exp6_trigger.png", dpi=150)
    print("wrote results/exp6_trigger.png")


if __name__ == "__main__":
    main()
