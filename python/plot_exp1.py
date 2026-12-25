"""Exp.1 plots: MPC vs Pure Pursuit vs PID over 20 paired seeds.

Run from the repo root after exp1_controllers:
    python python/plot_exp1.py

Reads results/exp1_summary.csv and results/exp1_trajectories.csv.
Writes results/exp1_summary.png and results/exp1_seed0.png.
Figure text is English; console aggregate table is the number source
to paste back for checking.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = sys.argv[1] if len(sys.argv) > 1 else "results/exp1_summary.csv"
TRAJ = sys.argv[2] if len(sys.argv) > 2 else "results/exp1_trajectories.csv"
REFERENCE = "data/reference_path.csv"
ORDER = ["mpc", "pure_pursuit", "pid"]
LABELS = {"mpc": "MPC", "pure_pursuit": "Pure Pursuit", "pid": "PID"}


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_std(values):
    if not values:
        return float("nan"), 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


summary = read_rows(SUMMARY)
traj = read_rows(TRAJ)
reference = read_rows(REFERENCE)
by_controller = defaultdict(list)
for row in summary:
    by_controller[row["controller"]].append(row)

missing = [name for name in ORDER if name not in by_controller]
if missing:
    raise SystemExit(f"missing controllers in {SUMMARY}: {missing}")

metrics = [
    ("lateral_rms", "Lateral RMS (m)"),
    ("heading_rms", "Heading RMS (rad)"),
    ("arrival_time", "Arrival time (s)"),
    ("delta_alpha_variance", "Delta-alpha variance"),
]

print("controller success lateral_rms heading_rms arrival_s "
      "cmd_viol state_viol")
aggregates = {}
for name in ORDER:
    rows = by_controller[name]
    aggregates[name] = {}
    for key, _ in metrics:
        values = [float(r[key]) for r in rows
                  if float(r[key]) >= 0.0 or key != "arrival_time"]
        aggregates[name][key] = mean_std(values)
    success = sum(int(r["success"]) for r in rows)
    cmd_viol = sum(int(r["command_violation_cycles"]) for r in rows)
    state_viol = sum(int(r["state_violation_cycles"]) for r in rows)
    print(
        f"{name} {success}/{len(rows)} "
        f"{aggregates[name]['lateral_rms'][0]:.4f} "
        f"{aggregates[name]['heading_rms'][0]:.4f} "
        f"{aggregates[name]['arrival_time'][0]:.2f} "
        f"{cmd_viol} {state_viol}"
    )

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (key, title) in zip(axes.flat, metrics):
    means = [aggregates[name][key][0] for name in ORDER]
    stds = [aggregates[name][key][1] for name in ORDER]
    ax.bar([LABELS[name] for name in ORDER], means, yerr=stds, capsize=4)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Exp.1: three controllers, 20 paired seeds (mean +/- std)")
fig.tight_layout()
fig.savefig("results/exp1_summary.png", dpi=150)
plt.close(fig)

seed0 = defaultdict(list)
for row in traj:
    if int(row["seed"]) == 0:
        seed0[row["controller"]].append(row)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].plot([float(r["x"]) for r in reference],
             [float(r["y"]) for r in reference],
             "k--", linewidth=1.2, label="reference")
for name in ORDER:
    rows = seed0[name]
    axes[0].plot([float(r["px"]) for r in rows],
                 [float(r["py"]) for r in rows], label=LABELS[name])
    axes[1].plot([float(r["time"]) for r in rows],
                 [float(r["lateral_error"]) for r in rows],
                 label=LABELS[name])
axes[0].set_xlabel("x (m)")
axes[0].set_ylabel("y (m)")
axes[0].set_title("Seed 0 trajectories")
axes[0].axis("equal")
axes[0].grid(alpha=0.3)
axes[0].legend()
axes[1].axhline(0.0, color="k", linewidth=0.8)
axes[1].set_xlabel("time (s)")
axes[1].set_ylabel("lateral error ey (m)")
axes[1].set_title("Seed 0 lateral error")
axes[1].grid(alpha=0.3)
axes[1].legend()
fig.tight_layout()
fig.savefig("results/exp1_seed0.png", dpi=150)
plt.close(fig)

if not math.isfinite(aggregates["mpc"]["lateral_rms"][0]):
    raise SystemExit("MPC lateral RMS aggregate is not finite")
print("wrote results/exp1_summary.png and results/exp1_seed0.png")
