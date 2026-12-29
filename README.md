# agv-mpc-control-sim

Hand-written C++17 LTV-MPC trajectory-tracking controller for a
differential-drive AGV, with a full experiment suite: baseline
comparison, horizon/weight sweep, plant-mismatch robustness,
localization-error replay, real-time timing, and event-triggered
re-optimization. All numbers below are measured on the author's
machine from committed CSVs; negative results are reported as-is.

![demo](results/demo.gif)

## What it does

- Error-state LTV model around a curvature-limited reference
  (arc-length resampling, projection-based lateral/heading error).
- Condensed QP (10 decision variables, N=20, M=5, dt=0.05 s),
  OSQP via osqp-eigen with in-place updates and shifted warm
  start; hand-written dual-FISTA projected-gradient fallback
  backend.
- RTI-style prepare/feedback split, actuator-delay compensation,
  DARE terminal cost, corridor constraints, guard/fallback
  hierarchy with safe stop, preallocated controller buffers
  (full-step zero allocation is *not* claimed: return-by-value
  assembly and OSQP internals still allocate).
- Periodic / static / dynamic event-triggered re-optimization.
- Pure Pursuit and cascade PID baselines behind a common
  controller interface; simulator with actuator lag, gain
  mismatch and lateral drift.

Design patterns are borrowed, code is not: projection/corridor
from MPCC-style contouring control, prepare/feedback and
guard/fallback from Autoware/Nav2-style controller engineering,
condensing organization from acados/HPIPM, persistent workspace
usage from OSQP.

## Results (20 paired seeds, fixed 500-step horizon)

### Exp.1 MPC vs Pure Pursuit vs PID

All 20/20 success. Lateral RMS: MPC 0.0232 m, PP 0.0222 m,
PID 0.0575 m — MPC slightly *loses* lateral RMS to PP, wins
heading RMS (0.044 vs 0.067 rad) and arrival (13.4 vs 14.2 s).
MPC/PID state-violation counts are centimetre-per-second
reverse creep after arrival in the fixed-horizon tail
(final speed about -0.02..-0.04 m/s, final gap 0.02..0.04 m);
PP stops 0.21 m short and has none.

### Exp.2 Horizon / weight sweep + corridor gate

N in {10,20,30} x Q_ey in {2.5,10,40}, all 20/20. N=10 is
fastest and best laterally under nominal conditions; the
default N=20 is a conservative choice (1 s preview, margin for
disturbance/corridor cases), not an optimum. The original
0.08 m corridor gate never activated (worst excursion
0.0189 m); a post-hoc 0.015 m narrow-gate supplement keeps all
seeds inside the gate (worst 0.0147 m) at no lateral-RMS cost
and +13% control chatter. Labelled post-hoc; original data
preserved.

### Exp.3 Plant-mismatch robustness

Delay compensation under actuator-tau mismatch cuts
arrival-window lateral RMS 0.0423 -> 0.0336 m (-21%). Constant
lateral drift leaves a 0.059 m steady offset (no integral
action). Under combined mismatch MPC arrival-window RMS
0.0600 m does not beat PP 0.0594 m (PID 0.0646 m); MPC only
wins arrival offset. Arrival-window metrics are used because
the fixed-horizon tail lets drift push the stopped vehicle
sideways (~0.6 m), which measures the protocol, not tracking.

### Exp.4 Localization-error replay

Correlated pose noise at MCL scale (sigma 0.05 m/axis,
AR(1) rho=0.9) degrades lateral RMS 0.0317 -> 0.0475 m
(+50%). A pose low-pass filter hurts under correlated noise
(0.0510 m, added lag) but helps a kidnapped-robot transient
(0.5 m offset decaying from t=10 s: 0.0938 -> 0.0874 m,
max excursion 0.256 m, 20/20 recovery, guard never trips).
Filter default is off. The error stream is a replay constructed
at measured MCL magnitude/correlation, not a live MCL coupling;
the pose-stream interface makes live coupling a drop-in.

### Exp.5 Timing

OSQP default: prepare 0.109 ms + feedback 0.311 ms =
0.420 ms mean, p99 1.11 ms, zero 50 ms deadline misses in
9900 steady-state cycles (~45x margin). Warm start shows no
measurable benefit on this 10-dim QP; polishing cost sits in
the tail (max 7.5 vs 3.0 ms). Projected gradient: 2.52 ms
mean, fallback on 1800/9900 cycles — not viable as primary
backend at current settings.

### Exp.6 Event-triggered re-optimization

Pre-registered criterion: >=40% fewer solves, <=10% lateral
RMS degradation. Static threshold 0.02 meets it: solve rate
0.54, RMS +7.0%. Larger thresholds and dynamic triggering cut
solves to ~0.09 (the max-interval floor) at +24..32% RMS;
dynamic did not beat static at comparable solve rates here.
Non-triggered cycles execute the shifted previous sequence
(reported as shifted cycles, not solver fallback).

## Build and run

Windows, MSVC, CMake presets + vcpkg (Eigen, osqp-eigen,
GoogleTest):

```powershell
cmake --preset windows
cmake --build --preset windows-debug
ctest --preset windows-debug          # 203 tests
cmake --build --preset windows-release
.\build\Release\exp1_controllers.exe  # ... exp2..exp6, demo
python python/plot_exp1.py            # one plot script per experiment
python python/make_demo_gif.py
```

Experiment summary CSVs are committed under `results/`; plots
regenerate from them.

## Layout

- `include/mpc/`, `src/` — controller library (reference,
  linearization, DARE, condensing, constraints, QP solvers,
  trigger policy, simulator, baselines, experiment runner)
- `experiments/` — one main per experiment plus demo
- `tests/` — GoogleTest suite, golden-QP and closed-loop checks
- `python/` — plot/GIF scripts reading committed CSVs
- `data/` — reference path
- `results/` — committed summary CSVs and demo GIF

## Limitations

Simulation only, no hardware; kinematic model with actuator
lag; localization is error replay, not live MCL; corridor
constraint is lateral-only; no integral action, so constant
drift leaves a steady offset by design.
