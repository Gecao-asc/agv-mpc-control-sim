# agv-mpc-control-sim

C++ LTV-MPC trajectory tracking control for a differential-drive AGV.
Hand-written C++17 core (CMake + vcpkg, Eigen, OSQP/osqp-eigen,
GoogleTest); Python only exports assets and plots results.

Status: D1 toolchain verification (see docs/D1_GUIDE.md).
Full plan: docs/PLAN_v1.3.md. Daily schedule: docs/DAILY_CHECKLIST.md.

## Build (Windows, MSVC + vcpkg)

Prerequisites: Visual Studio 2022 with the C++ workload, CMake >= 3.21,
vcpkg with VCPKG_ROOT set.

```powershell
cmake --preset windows
cmake --build --preset windows-debug
ctest --preset windows-debug
.\build\Debug\mpc_smoke.exe
```

## Layout

- `include/mpc/`, `src/` — C++ core (arrives day by day)
- `tests/` — GoogleTest suites (the judge for every module)
- `python/` — asset export and plotting scripts
- `data/` — map, clearance field, reference path, MCL replay, golden QP cases
- `experiments/` — formal experiment runners
- `results/` — CSV outputs and figures
