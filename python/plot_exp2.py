"""Exp.2 sweep plots: read results/exp2_summary.csv, print aggregate
table, write heatmap + corridor comparison PNGs.

Save as python/plot_exp2.py and run from the repo root:
    python python/plot_exp2.py
"""
import csv
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = "results/exp2_summary.csv"


def mean(rows, key):
    return statistics.fmean(float(r[key]) for r in rows)


def main():
    groups = defaultdict(list)
    with open(SUMMARY, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["variant"]].append(row)

    print("variant success lateral_rms heading_rms arrival_s "
          "gate_max delta_alpha_var fallback wall_ms")
    stats = {}
    for name in sorted(groups):
        rows = groups[name]
        success = sum(int(r["success"]) for r in rows)
        arrivals = [float(r["arrival_time"]) for r in rows
                    if float(r["arrival_time"]) >= 0]
        stats[name] = {
            "horizon": int(rows[0]["horizon_N"]),
            "weight": float(rows[0]["lateral_weight"]),
            "corridor": int(rows[0]["corridor"]),
            "lateral": mean(rows, "lateral_rms"),
            "gate": mean(rows, "gate_max_abs"),
            "wall": mean(rows, "episode_wall_ms"),
        }
        print(f"{name} {success}/{len(rows)} "
              f"{mean(rows, 'lateral_rms'):.4f} "
              f"{mean(rows, 'heading_rms'):.4f} "
              f"{statistics.fmean(arrivals) if arrivals else -1:.2f} "
              f"{mean(rows, 'gate_max_abs'):.4f} "
              f"{mean(rows, 'delta_alpha_variance'):.5f} "
              f"{sum(int(r['mpc_fallback_cycles']) for r in rows)} "
              f"{mean(rows, 'episode_wall_ms'):.1f}")

    horizons = sorted({s["horizon"] for s in stats.values()
                       if not s["corridor"]})
    weights = sorted({s["weight"] for s in stats.values()
                      if not s["corridor"]})
    grid = [[next(s["lateral"] for s in stats.values()
                   if not s["corridor"] and s["horizon"] == n
                   and s["weight"] == w)
             for w in weights] for n in horizons]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    image = axes[0].imshow(grid, cmap="viridis")
    axes[0].set_xticks(range(len(weights)),
                       [f"Qey={w:g}" for w in weights])
    axes[0].set_yticks(range(len(horizons)),
                       [f"N={n}" for n in horizons])
    axes[0].set_title("Lateral RMS mean (m)")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            axes[0].text(j, i, f"{value:.4f}", ha="center",
                         va="center", color="white", fontsize=9)
    fig.colorbar(image, ax=axes[0], shrink=0.85)

    off = next(s for s in stats.values()
               if not s["corridor"] and s["horizon"] == 20
               and s["weight"] == 10.0)
    on = next(s for s in stats.values() if s["corridor"])
    labels = ["lateral RMS", "gate max |ey|"]
    axes[1].bar([0, 1], [off["lateral"], off["gate"]], width=0.35,
                label="corridor off")
    axes[1].bar([0.35, 1.35], [on["lateral"], on["gate"]], width=0.35,
                label="corridor on")
    axes[1].axhline(0.08, color="red", linestyle="--", linewidth=1,
                    label="gate halfwidth 0.08")
    axes[1].set_xticks([0.175, 1.175], labels)
    axes[1].set_title("Corridor on/off (N=20, Qey=10)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/exp2_sweep.png", dpi=150)
    print("wrote results/exp2_sweep.png")


if __name__ == "__main__":
    main()
