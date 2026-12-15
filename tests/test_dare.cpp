// D5 acceptance tests: DARE via Riccati iteration + LQR gain, checked
// against scipy goldens (scipy.linalg.solve_discrete_are).
// Save as tests/test_dare.cpp. Interfaces per 8-1_D5_Guide.md sec. 4.
//
// Golden regeneration (run from the repo root; A/B come from the D4
// linearization formulas, Q/R are defaultStageWeights()):
//   python - <<'EOF'
//   import numpy as np
//   from scipy.linalg import solve_discrete_are
//   dt = 0.05
//   def ab(v, om):
//       d = om * dt; c, s = np.cos(d), np.sin(d)
//       A = np.zeros((5, 5))
//       A[0] = [c, s, v*dt*s, dt*c, 0]; A[1] = [-s, c, v*dt*c, -dt*s, 0]
//       A[2, 2] = 1; A[2, 4] = dt; A[3, 3] = 1; A[4, 4] = 1
//       B = np.zeros((5, 2)); B[3, 0] = dt; B[4, 1] = dt
//       return A, B
//   Q = np.diag([1, 10, 3, 0.2, 0.1]); R = np.diag([0.05, 0.02])
//   for v, om in [(0.6, 0.0), (0.5, 0.4)]:  # straight, turning
//       A, B = ab(v, om)
//       P = solve_discrete_are(A, B, Q, R)
//       K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
//       np.set_printoptions(precision=10, suppress=True, linewidth=200)
//       print(P); print(K)
//   EOF
#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>

#include "mpc/dare.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/linearization.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

const double kDt = 0.05;

mpc::RefPoint makeRef(double x, double y, double theta, double v,
                      double omega) {
  mpc::RefPoint r;
  r.x = x;
  r.y = y;
  r.theta = theta;
  r.v_ref = v;
  r.omega_ref = omega;
  return r;
}

// Same helper as D4 tests: reference point one Euler step ahead, so the
// pair is consistent (g = 0; g does not enter the DARE anyway).
mpc::RefPoint consistentNext(const mpc::RefPoint& r,
                             const mpc::Control& u_ref, double dt) {
  mpc::State xr;
  xr << r.x, r.y, r.theta, r.v_ref, r.omega_ref;
  const mpc::State xn = mpc::stepEuler(xr, u_ref, dt);
  return makeRef(xn[mpc::kPx], xn[mpc::kPy], xn[mpc::kTheta], xn[mpc::kV],
                 xn[mpc::kOmega]);
}

// Straight driving: v_ref = 0.6 m/s, omega_ref = 0.
mpc::Linearization straightLin() {
  const auto r = makeRef(0.0, 0.0, 0.0, 0.6, 0.0);
  return mpc::linearizeError(r, consistentNext(r, mpc::Control::Zero(), kDt),
                             mpc::Control::Zero(), kDt);
}

// Turning: v_ref = 0.5 m/s, omega_ref = 0.4 rad/s (Delta = 0.02 rad/step).
mpc::Linearization turningLin() {
  const auto r = makeRef(0.0, 0.0, 0.0, 0.5, 0.4);
  return mpc::linearizeError(r, consistentNext(r, mpc::Control::Zero(), kDt),
                             mpc::Control::Zero(), kDt);
}

template <typename DerivedA, typename DerivedB>
void expectMatrixNear(const Eigen::MatrixBase<DerivedA>& a,
                      const Eigen::MatrixBase<DerivedB>& b, double tol) {
  for (int i = 0; i < a.rows(); ++i)
    for (int j = 0; j < a.cols(); ++j)
      EXPECT_NEAR(a(i, j), b(i, j), tol) << "(" << i << "," << j << ")";
}

// DARE equation residual ||P - RHS(P)||_F, recomputed independently of
// the solver's own bookkeeping.
double dareResidual(const mpc::MatrixA& A, const mpc::MatrixB& B,
                    const mpc::MatrixA& Q, const mpc::MatrixR& R,
                    const mpc::MatrixA& P) {
  const mpc::MatrixR S = R + B.transpose() * P * B;
  const mpc::MatrixA rhs =
      Q + A.transpose() * P * A -
      A.transpose() * P * B * S.ldlt().solve(B.transpose() * P * A);
  return (P - rhs).norm();
}

}  // namespace

TEST(DefaultWeights, DiagonalValues) {
  const auto w = mpc::defaultStageWeights();
  const double q_diag[mpc::kNx] = {1.0, 10.0, 3.0, 0.2, 0.1};
  const double r_diag[mpc::kNu] = {0.05, 0.02};
  for (int i = 0; i < mpc::kNx; ++i)
    for (int j = 0; j < mpc::kNx; ++j)
      EXPECT_NEAR(w.Q(i, j), i == j ? q_diag[i] : 0.0, 1e-12)
          << "Q(" << i << "," << j << ")";
  for (int i = 0; i < mpc::kNu; ++i)
    for (int j = 0; j < mpc::kNu; ++j)
      EXPECT_NEAR(w.R(i, j), i == j ? r_diag[i] : 0.0, 1e-12)
          << "R(" << i << "," << j << ")";
}

TEST(Dare, StraightMatchesScipyGolden) {
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  // scipy.linalg.solve_discrete_are, see header comment. Straight-line
  // longitudinal (ex, ev) and lateral (ey, e_theta, e_omega) channels
  // decouple, hence the exact zeros.
  mpc::MatrixA P_gold;
  P_gold << 17.1124052617, 0.0, 0.0, 4.8930502144, 0.0,
            0.0, 282.7012406085, 65.6394685532, 0.0, 10.4953470053,
            0.0, 65.6394685532, 47.4026853188, 0.0, 8.5862824469,
            4.8930502144, 0.0, 0.0, 3.9419404010, 0.0,
            0.0, 10.4953470053, 8.5862824469, 0.0, 3.0152308762;
  mpc::MatrixK K_gold;
  K_gold << 4.0874299514, 0.0, 0.0, 3.4972878903, 0.0,
            0.0, 19.0560635964, 16.1615184595, 0.0, 6.2541494359;
  expectMatrixNear(res.P, P_gold, 1e-6);
  expectMatrixNear(res.K, K_gold, 1e-6);
}

TEST(Dare, TurningMatchesScipyGolden) {
  const auto lin = turningLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  // Turning couples longitudinal and lateral channels: no zero entries.
  mpc::MatrixA P_gold;
  P_gold << 28.5512201951, -44.3280905771, -10.5273325708, 7.7459271478,
            -1.8186185985,
            -44.3280905771, 242.8605079343, 45.6152691407, -9.7652397208,
            7.1024782729,
            -10.5273325708, 45.6152691407, 39.9339255641, -2.4746196886,
            7.3037728711,
            7.7459271478, -9.7652397208, -2.4746196886, 4.6975609138,
            -0.4482682032,
            -1.8186185985, 7.1024782729, 7.3037728711, -0.4482682032,
            2.7894001201;
  mpc::MatrixK K_gold;
  K_gold << 6.3683661380, -7.5488351919, -1.9482530601, 4.1102645565,
            -0.3573372733,
            -3.3691552079, 12.7819761270, 13.7852391982, -0.8418594212,
            5.8327239360;
  expectMatrixNear(res.P, P_gold, 1e-6);
  expectMatrixNear(res.K, K_gold, 1e-6);
}

TEST(Dare, ResidualSmallWithTightTol) {
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  // Default tol=1e-10 is relative to ||P||_F (~300), so the absolute
  // residual lands around 1e-8. Ask for tol=1e-12 to check the equation
  // itself is satisfied far tighter.
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R, 1e-12, 10000);
  EXPECT_GT(res.iterations, 1);
  EXPECT_LT(res.residual, 1e-9);
  EXPECT_NEAR(res.residual, dareResidual(lin.A, lin.B, w.Q, w.R, res.P),
              1e-9);
}

TEST(Dare, PSymmetricPositiveSemidefinite) {
  const auto lin = turningLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  EXPECT_LT((res.P - res.P.transpose()).norm(), 1e-9);
  Eigen::SelfAdjointEigenSolver<mpc::MatrixA> solver(res.P);
  ASSERT_EQ(solver.info(), Eigen::Success);
  EXPECT_GE(solver.eigenvalues().minCoeff(), -1e-9);
}

TEST(Dare, ClosedLoopEigenvaluesInsideUnitCircle) {
  const auto w = mpc::defaultStageWeights();
  for (const auto& lin : {straightLin(), turningLin()}) {
    const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
    const mpc::MatrixA A_cl = lin.A - lin.B * res.K;  // du = -K e
    Eigen::EigenSolver<mpc::MatrixA> solver(A_cl);
    ASSERT_EQ(solver.info(), Eigen::Success);
    // Open-loop A has eigenvalues on the unit circle (integrators);
    // LQR must pull every pole strictly inside. Sandbox reference:
    // max |lambda| ~ 0.95 (straight), ~0.92 (turning).
    EXPECT_LT(solver.eigenvalues().cwiseAbs().maxCoeff(), 0.99);
  }
}

TEST(Lqr, GainSignConvention) {
  // Convention: du = -K e with K itself a positive gain. A car left of
  // the path (ey > 0) must be steered right: du_alpha < 0. A car ahead
  // of the reference (ex > 0) must slow down: du_a < 0.
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  mpc::State e_left = mpc::State::Zero();
  e_left[mpc::kPy] = 0.1;  // ey = +0.1 m
  const mpc::Control du_left = -res.K * e_left;
  EXPECT_LT(du_left[mpc::kAlpha], 0.0);
  EXPECT_NEAR(du_left[mpc::kAlpha], -19.0560635964 * 0.1, 1e-6);
  mpc::State e_ahead = mpc::State::Zero();
  e_ahead[mpc::kPx] = 0.1;  // ex = +0.1 m
  EXPECT_LT((-res.K * e_ahead)[mpc::kA], 0.0);
}

TEST(Lqr, RolloutConverges) {
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  mpc::State e;
  e << 0.2, -0.15, 0.1, 0.05, -0.08;
  const double norm0 = e.norm();
  double prev_cost = e.dot(res.P * e);  // V(e) = e^T P e
  double norm_50 = 0.0, norm_100 = 0.0;
  for (int k = 1; k <= 200; ++k) {
    e = lin.A * e + lin.B * (-res.K * e);
    // ||e|| itself need not decrease every step (A_cl is non-normal and
    // the channels trade error), but V(e) = e^T P e must: each step it
    // drops by exactly e^T Q e + du^T R du > 0.
    const double cost = e.dot(res.P * e);
    EXPECT_LE(cost, prev_cost + 1e-12) << "k=" << k;
    prev_cost = cost;
    if (k == 50) norm_50 = e.norm();
    if (k == 100) norm_100 = e.norm();
  }
  // Sandbox reference: ||e|| ~ 0.038 at k=50, ~0.0023 at k=100,
  // ~9e-6 at k=200 (10 s). Thresholds keep wide margins.
  EXPECT_LT(norm_50, norm0);
  EXPECT_LT(norm_100, norm_50);
  EXPECT_LT(e.norm(), 1e-3);
}

TEST(Lqr, InfiniteHorizonCostEqualsQuadraticForm) {
  // The defining property of P: e0^T P e0 equals the total stage cost
  // sum_k (e_k^T Q e_k + du_k^T R du_k) under du = -K e. This is what
  // makes e^T P e the right terminal cost for the MPC (guide sec. 2).
  const auto lin = turningLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  mpc::State e;
  e << 0.2, -0.15, 0.1, 0.05, -0.08;
  const double predicted = e.dot(res.P * e);
  double total = 0.0;
  for (int k = 0; k < 2000; ++k) {
    const mpc::Control du = -res.K * e;
    total += e.dot(w.Q * e) + du.dot(w.R * du);
    e = lin.A * e + lin.B * du;
  }
  EXPECT_NEAR(total, predicted, 1e-6 * std::max(1.0, predicted));
}

TEST(Lqr, LqrGainMatchesSolveDare) {
  const auto lin = turningLin();
  const auto w = mpc::defaultStageWeights();
  const auto res = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  expectMatrixNear(mpc::lqrGain(lin.A, lin.B, res.P, w.R), res.K, 1e-12);
}

TEST(Dare, LargerRMakesGainSmaller) {
  // Penalize control 100x more: the optimal feedback must get gentler.
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  const auto base = mpc::solveDare(lin.A, lin.B, w.Q, w.R);
  const auto gentle = mpc::solveDare(lin.A, lin.B, w.Q, 100.0 * w.R);
  // Sandbox reference: ||K||_F ~ 26.3 -> ~4.3.
  EXPECT_LT(gentle.K.norm(), 0.5 * base.K.norm());
}

TEST(Dare, RejectsInvalidTolAndMaxIter) {
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, w.R, 0.0, 10000),
               std::invalid_argument);
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, w.R, -1e-10, 10000),
               std::invalid_argument);
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, w.R, 1e-10, 0),
               std::invalid_argument);
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, w.R, 1e-10, -5),
               std::invalid_argument);
}

TEST(Dare, RejectsNonPositiveDefiniteR) {
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  mpc::MatrixR R_bad = w.R;
  R_bad(0, 0) = -0.05;  // negative control penalty: nonsense input
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, R_bad),
               std::invalid_argument);
  EXPECT_THROW(mpc::lqrGain(lin.A, lin.B, w.Q, R_bad),
               std::invalid_argument);
}

TEST(Dare, ThrowsWhenMaxIterTooSmall) {
  // One Riccati step from P0 = Q is nowhere near converged
  // (||P1 - P0||_F ~ 10.5), so max_iter = 1 must raise, not silently
  // return a half-baked P.
  const auto lin = straightLin();
  const auto w = mpc::defaultStageWeights();
  EXPECT_THROW(mpc::solveDare(lin.A, lin.B, w.Q, w.R, 1e-10, 1),
               std::runtime_error);
}
