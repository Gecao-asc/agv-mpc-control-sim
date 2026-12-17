"""Generate the D7 golden QP case by exact active-set enumeration.

Pure numpy, no QP solver: enumerate every candidate active set, solve the
KKT system, keep the feasible point with nonnegative multipliers and the
lowest objective. That is exact for this small strictly convex QP, so the
printed x_star / objective are golden values the C++ tests embed (and D8's
OSQP wrapper will later have to reproduce to < 1e-4).

Run:  python make_golden_qp.py
"""
import itertools

import numpy as np

H = np.array([[4.0, 1.0, 0.5],
              [1.0, 3.0, -0.5],
              [0.5, -0.5, 2.0]])
f = np.array([-3.0, 1.0, -1.0])
A = np.vstack([np.eye(3), [1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
lower = np.array([-0.5, -0.5, -0.2, -np.inf, -0.4])
upper = np.array([0.5, 0.5, 0.6, 0.3, 0.4])


def solve_by_enumeration():
    bounds = ([(i, -1, lower[i]) for i in range(5) if np.isfinite(lower[i])]
              + [(i, 1, upper[i]) for i in range(5) if np.isfinite(upper[i])])
    best = None
    for r in range(4):
        for act in itertools.combinations(bounds, r):
            if len({a[0] for a in act}) < r:
                continue
            if r:
                a_act = np.array([sign * A[i] for i, sign, _ in act])
                b_act = np.array([sign * val for _, sign, val in act])
                kkt = np.block([[H, a_act.T], [a_act, np.zeros((r, r))]])
                rhs = np.concatenate([-f, b_act])
            else:
                kkt, rhs = H, -f
            try:
                sol = np.linalg.solve(kkt, rhs)
            except np.linalg.LinAlgError:
                continue
            x, lam = sol[:3], sol[3:]
            if (np.all(A @ x <= upper + 1e-9)
                    and np.all(A @ x >= lower - 1e-9)
                    and np.all(lam >= -1e-9)):
                obj = 0.5 * x @ H @ x + f @ x
                if best is None or obj < best[0]:
                    best = (obj, x, act, lam)
    return best


def main():
    obj, x, act, lam = solve_by_enumeration()
    print("unconstrained optimum:", -np.linalg.solve(H, f))
    print("active bounds (row, side):", [(i, s) for i, s, _ in act])
    print("multipliers:", lam)
    print("x_star =", [repr(v) for v in x])
    print("objective =", repr(obj))
    print("A @ x_star =", A @ x)
    assert np.all(A @ x <= upper + 1e-12)
    assert np.all(A @ x >= lower - 1e-12)


if __name__ == "__main__":
    main()
