"""Demo GIF from results/demo_trajectory.csv.

Save as python/make_demo_gif.py and run from the repo root:
    python python/make_demo_gif.py
Needs pillow for GIF writing: python -m pip install pillow
"""
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

TRAJECTORY = "results/demo_trajectory.csv"
STEP = 5  # 500 steps at dt=0.05 -> 100 frames, 10 fps


def main():
    rows = []
    with open(TRAJECTORY, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    frames = list(range(0, len(rows), STEP))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2),
                             gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.plot([r["ref_px"] for r in rows],
            [r["ref_py"] for r in rows], "--", color="gray",
            label="reference")
    trail, = ax.plot([], [], "-", color="tab:blue",
                     label="MPC trajectory")
    car, = ax.plot([], [], "o", color="tab:red")
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->",
                                        color="tab:red"))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("LTV-MPC trajectory tracking (corridor on)")
    ax.legend(loc="best", fontsize=8)

    ax2 = axes[1]
    times = [r["time"] for r in rows]
    errors = [r["lateral_error"] for r in rows]
    ax2.plot(times, errors, color="lightgray")
    err_line, = ax2.plot([], [], color="tab:blue")
    ax2.axhline(0.0, color="gray", linewidth=0.8)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("lateral error (m)")
    ax2.set_title("Lateral error")

    def update(frame):
        i = frames[frame]
        r = rows[i]
        trail.set_data([x["px"] for x in rows[: i + 1]],
                       [x["py"] for x in rows[: i + 1]])
        car.set_data([r["px"]], [r["py"]])
        arrow.set_position((r["px"], r["py"]))
        arrow.xy = (r["px"] + 0.4 * math.cos(r["theta"]),
                    r["py"] + 0.4 * math.sin(r["theta"]))
        err_line.set_data(times[: i + 1], errors[: i + 1])
        return trail, car, arrow, err_line

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=100, blit=False)
    anim.save("results/demo.gif", writer=PillowWriter(fps=10))
    print(f"wrote results/demo.gif ({len(frames)} frames)")


if __name__ == "__main__":
    main()
