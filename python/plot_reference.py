"""D3 profile plot: reads results/reference_profile.csv (written by
reference_demo) and draws the path coloured by speed, the speed profile,
and the curvature profile. Run from the repo root:

    python python/plot_reference.py
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "results/reference_profile.csv"
rows = list(csv.DictReader(open(path, newline="")))
s = [float(r["s"]) for r in rows]
x = [float(r["x"]) for r in rows]
y = [float(r["y"]) for r in rows]
kappa = [float(r["kappa"]) for r in rows]
v = [float(r["v_ref"]) for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sc = axes[0].scatter(x, y, c=v, s=8, cmap="viridis")
axes[0].set_xlabel("x (m)")
axes[0].set_ylabel("y (m)")
axes[0].set_title("Reference path, coloured by v_ref")
axes[0].axis("equal")
fig.colorbar(sc, ax=axes[0], label="v_ref (m/s)")

axes[1].plot(s, v)
axes[1].set_xlabel("s (m)")
axes[1].set_ylabel("v_ref (m/s)")
axes[1].set_title("Speed profile")
axes[1].grid(True)

axes[2].plot(s, kappa)
axes[2].set_xlabel("s (m)")
axes[2].set_ylabel("kappa (1/m)")
axes[2].set_title("Signed curvature")
axes[2].grid(True)

fig.tight_layout()
out = "results/reference_profile.png"
fig.savefig(out, dpi=150)
print(f"wrote {out} from {len(rows)} points")
