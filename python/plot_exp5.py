"""Exp.5 timing plots: read results/exp5_summary.csv, print table,
write mean/p95/max bar chart (log scale) PNG.

Save as python/plot_exp5.py and run from the repo root:
    python python/plot_exp5.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = "results/exp5_summary.csv"


def main():
    with open(SUMMARY, newline="") as f:
        rows = list(csv.DictReader(f))

    print("variant cycles total_mean total_p95 total_max misses "
          "fallback lateral_rms wall_ms")
    for r in rows:
        print(f"{r['variant']} {r['cycles']} "
              f"{float(r['total_mean_ms']):.4f} "
              f"{float(r['total_p95_ms']):.4f} "
              f"{float(r['total_max_ms']):.4f} "
              f"{r['deadline_misses']} {r['fallback_cycles']} "
              f"{float(r['lateral_rms_mean']):.4f} "
              f"{float(r['wall_ms_per_episode']):.1f}")

    names = [r["variant"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for offset, key, label in [(-0.25, "total_mean_ms", "mean"),
                               (0.0, "total_p95_ms", "p95"),
                               (0.25, "total_max_ms", "max")]:
        ax.bar([i + offset for i in x],
               [float(r[key]) for r in rows],
               width=0.25, label=label)
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1,
               label="50 ms deadline")
    ax.set_yscale("log")
    ax.set_xticks(list(x), names, rotation=15, ha="right")
    ax.set_ylabel("total step time (ms, log scale)")
    ax.set_title("Exp.5 steady-state step timing by solver variant")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/exp5_timing.png", dpi=150)
    print("wrote results/exp5_timing.png")


if __name__ == "__main__":
    main()
