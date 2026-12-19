// D8 acceptance tests: OSQP wrapper lifecycle (persistent workspace,
// in-place updates, warm start, polishing/tolerance settings, status
// and residual reporting) plus the hand-written dual projected-gradient
// (FISTA) fallback. Golden QP from D7 (exact enumeration optimum);
// OSQP must reproduce it to < 1e-4 (plan acceptance line).
// Save as tests/test_qp_solver.cpp. Interfaces per 11-1_D8_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/dare.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/linearization.hpp"
#include "mpc/ocp_problem.hpp"
#include "mpc/qp_problem.hpp"
#include "mpc/qp_solver.hpp"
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

mpc::RefPoint consistentNext(const mpc::RefPoint& r,
                             const mpc::Control& u_ref, double dt) {
  mpc::State xr;
  xr << r.x, r.y, r.theta, r.v_ref, r.omega_ref;
  const mpc::State xn = mpc::stepEuler(xr, u_ref, dt);
  return makeRef(xn[mpc::kPx], xn[mpc::kPy], xn[mpc::kTheta], xn[mpc::kV],
                 xn[mpc::kOmega]);
}

// Straight driving, consistent reference (g = 0), corridor unset (0).
mpc::OcpProblem straightProblem(int n, int m) {
  mpc::OcpProblem prob;
  prob.control_M = m;
  prob.weights = mpc::defaultStageWeights();
  prob.refs.push_back(makeRef(0.0, 0.0, 0.0, 0.6, 0.0));
  for (int k = 0; k < n; ++k) {
    prob.u_ref.push_back(mpc::Control::Zero());
    prob.refs.push_back(
        consistentNext(prob.refs.back(), mpc::Control::Zero(), kDt));
    prob.stages.push_back(mpc::linearizeError(
        prob.refs[k], prob.refs[k + 1], mpc::Control::Zero(), kDt));
  }
  const auto dare = mpc::solveDare(prob.stages[0].A, prob.stages[0].B,
                                   prob.weights.Q, prob.weights.R);
  prob.terminal_P = dare.P;
  return prob;
}

mpc::State sampleE0() {
  mpc::State e0;
  e0 << 0.2, -0.15, 0.1, 0.05, -0.03;
  return e0;
}

// Golden QP (D7, 10-3_make_golden_qp.py): min 0.5 x^T H x + f^T x
// s.t. lower <= A x <= upper; optimum sits on rows 3 and 4.
struct GoldenQp {
  Eigen::MatrixXd h;
  Eigen::VectorXd f;
  Eigen::MatrixXd a;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  Eigen::VectorXd x_star;
  double objective;
};

GoldenQp goldenQp() {
  GoldenQp g;
  g.h = Eigen::MatrixXd(3, 3);
  g.h << 4.0, 1.0, 0.5,
         1.0, 3.0, -0.5,
         0.5, -0.5, 2.0;
  g.f = Eigen::VectorXd(3);
  g.f << -3.0, 1.0, -1.0;
  g.a = Eigen::MatrixXd(5, 3);
  g.a << 1.0, 0.0, 0.0,
         0.0, 1.0, 0.0,
         0.0, 0.0, 1.0,
         1.0, 1.0, 1.0,
         1.0, -1.0, 0.0;
  const double inf = std::numeric_limits<double>::infinity();
  g.lower = Eigen::VectorXd(5);
  g.lower << -0.5, -0.5, -0.2, -inf, -0.4;
  g.upper = Eigen::VectorXd(5);
  g.upper << 0.5, 0.5, 0.6, 0.3, 0.4;
  g.x_star = Eigen::VectorXd(3);
  g.x_star << 0.2823529411764707, -0.11764705882352954,
      0.13529411764705876;
  g.objective = -0.9076470588235296;
  return g;
}

// Default-horizon MPC QP after D7 scaling (10 variables, 80 rows).
mpc::ScaledQp mpcScaledQp() {
  const auto cond = mpc::condenseOcp(straightProblem(20, 5));
  const mpc::MpcConfig cfg;
  const auto cons = mpc::assembleConstraints(cond, cfg);
  const mpc::State e0 = sampleE0();
  const auto bounds = mpc::evaluateBounds(cons, e0);
  const Eigen::VectorXd f = mpc::qpGradient(cond, e0);
  return mpc::scaleQp(cond.H, f, cons.A, bounds.lower, bounds.upper);
}

double maxAbsDiff(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  const Eigen::VectorXd diff = a - b;
  return diff.lpNorm<Eigen::Infinity>();
}

}  // namespace

TEST(OsqpSolver, GoldenMatchesExact) {
  const GoldenQp g = goldenQp();
  mpc::OsqpQpSolver solver;
  const mpc::QpResult result =
      solver.solve(g.h, g.f, g.a, g.lower, g.upper);
  EXPECT_EQ(result.status, mpc::QpStatus::kSolved);
  // Plan acceptance line is 1e-4; eps 1e-7 + polishing should beat it
  // by orders of magnitude, but ADMM is a first-order method, so the
  // bound stays at the acceptance line, not at machine precision.
  EXPECT_LT(maxAbsDiff(result.x, g.x_star), 1e-4);
  EXPECT_NEAR(result.objective, g.objective, 1e-5);
  EXPECT_FALSE(result.warm_started);
}

TEST(OsqpSolver, GoldenKktResiduals) {
  const GoldenQp g = goldenQp();
  mpc::OsqpQpSolver solver;
  const mpc::QpResult result =
      solver.solve(g.h, g.f, g.a, g.lower, g.upper);
  ASSERT_EQ(result.status, mpc::QpStatus::kSolved);
  EXPECT_EQ(result.y.size(), 5);
  // Primal feasibility and stationarity Hx + f + A^T y = 0, both
  // recomputed by the wrapper (osqp-eigen exposes no residuals).
  EXPECT_LE(result.primal_violation, 1e-6);
  EXPECT_LE(result.dual_residual, 1e-5);
  // Rows 3 and 4 are active at the optimum.
  const Eigen::VectorXd ax = g.a * result.x;
  EXPECT_NEAR(ax[3], g.upper[3], 1e-5);
  EXPECT_NEAR(ax[4], g.upper[4], 1e-5);
}

TEST(OsqpSolver, UnconstrainedMatchesD7) {
  const GoldenQp g = goldenQp();
  const double inf = std::numeric_limits<double>::infinity();
  const Eigen::MatrixXd a = Eigen::MatrixXd::Identity(3, 3);
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant(3, -inf);
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant(3, inf);
  mpc::OsqpQpSolver solver;
  const mpc::QpResult result = solver.solve(g.h, g.f, a, lower, upper);
  ASSERT_EQ(result.status, mpc::QpStatus::kSolved);
  const Eigen::VectorXd expected =
      mpc::solveUnconstrainedQp(g.h, g.f);
  EXPECT_LT(maxAbsDiff(result.x, expected), 1e-5);
}

TEST(OsqpSolver, UpdateInPlaceResolvesNewProblem) {
  // Same solver object, same sizes, new gradient: the second solve
  // must go through the update path and land on the new optimum.
  const Eigen::MatrixXd h = Eigen::MatrixXd::Identity(2, 2);
  const Eigen::MatrixXd a = Eigen::MatrixXd::Identity(2, 2);
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant(2, -0.5);
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant(2, 0.5);
  Eigen::VectorXd f(2);
  f << -2.0, 0.0;
  mpc::OsqpQpSolver solver;
  const mpc::QpResult first = solver.solve(h, f, a, lower, upper);
  ASSERT_EQ(first.status, mpc::QpStatus::kSolved);
  EXPECT_NEAR(first.x[0], 0.5, 1e-5);
  EXPECT_NEAR(first.x[1], 0.0, 1e-5);
  f << 2.0, 0.0;
  const mpc::QpResult second = solver.solve(h, f, a, lower, upper);
  ASSERT_EQ(second.status, mpc::QpStatus::kSolved);
  EXPECT_NEAR(second.x[0], -0.5, 1e-5);
  EXPECT_NEAR(second.x[1], 0.0, 1e-5);
}

TEST(OsqpSolver, WarmStartConsistentAndFlagged) {
  const GoldenQp g = goldenQp();
  mpc::OsqpQpSolver solver;
  const mpc::QpResult cold =
      solver.solve(g.h, g.f, g.a, g.lower, g.upper);
  ASSERT_EQ(cold.status, mpc::QpStatus::kSolved);
  // Second solve of the same problem reuses the previous primal/dual
  // pair as warm start; the answer must not move.
  const mpc::QpResult warm =
      solver.solve(g.h, g.f, g.a, g.lower, g.upper);
  ASSERT_EQ(warm.status, mpc::QpStatus::kSolved);
  EXPECT_TRUE(warm.warm_started);
  EXPECT_LT(maxAbsDiff(warm.x, cold.x), 1e-6);
  // Explicit warm start (the shifted-sequence path D9 will use).
  mpc::OsqpQpSolver fresh;
  const mpc::QpResult seeded =
      fresh.solve(g.h, g.f, g.a, g.lower, g.upper, g.x_star);
  ASSERT_EQ(seeded.status, mpc::QpStatus::kSolved);
  EXPECT_TRUE(seeded.warm_started);
  EXPECT_LT(maxAbsDiff(seeded.x, g.x_star), 1e-4);
}

TEST(OsqpSolver, InfeasibleReported) {
  // x in [1, 2] and x in [-2, -1] at once: no feasible point.
  Eigen::MatrixXd h(1, 1);
  h << 1.0;
  Eigen::VectorXd f(1);
  f << 0.0;
  Eigen::MatrixXd a(2, 1);
  a << 1.0, 1.0;
  Eigen::VectorXd lower(2);
  lower << 1.0, -2.0;
  Eigen::VectorXd upper(2);
  upper << 2.0, -1.0;
  mpc::OsqpQpSolver solver;
  const mpc::QpResult result = solver.solve(h, f, a, lower, upper);
  EXPECT_EQ(result.status, mpc::QpStatus::kPrimalInfeasible);
}

TEST(OsqpSolver, MpcScaledFeasibleAndImprovesObjective) {
  const mpc::ScaledQp scaled = mpcScaledQp();
  mpc::OsqpQpSolver solver;
  const mpc::QpResult result = solver.solve(
      scaled.H, scaled.f, scaled.A, scaled.lower, scaled.upper);
  ASSERT_EQ(result.status, mpc::QpStatus::kSolved);
  EXPECT_EQ(result.x.size(), 10);
  EXPECT_EQ(result.y.size(), 80);
  EXPECT_LE(result.primal_violation, 1e-5);
  // Zero control is feasible on this problem with objective 0 (the
  // scaled QP has no constant term), so the optimum must beat it.
  // Sandbox mirror optimum is about -2.137 with the first accel
  // block saturated; assert the sign and a loose magnitude only.
  EXPECT_LT(result.objective, -1.0);
  EXPECT_GT(result.objective, -3.0);
}

TEST(OsqpSolver, PolishOffStillWithinLooseBound) {
  const GoldenQp g = goldenQp();
  mpc::QpSolverSettings settings;
  settings.polish = false;
  mpc::OsqpQpSolver solver(settings);
  const mpc::QpResult result =
      solver.solve(g.h, g.f, g.a, g.lower, g.upper);
  ASSERT_EQ(result.status, mpc::QpStatus::kSolved);
  // Without polishing the ADMM iterate itself must meet eps 1e-7
  // residuals; solution error is then ~1e-6..1e-5 territory. The
  // bound is deliberately two orders looser than the polished one.
  EXPECT_LT(maxAbsDiff(result.x, g.x_star), 1e-3);
}

TEST(ShiftControlSequence, ShiftsAndHoldsLast) {
  Eigen::VectorXd u(6);
  u << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
  const Eigen::VectorXd shifted = mpc::shiftControlSequence(u, 3);
  Eigen::VectorXd expected(6);
  expected << 3.0, 4.0, 5.0, 6.0, 5.0, 6.0;
  EXPECT_LT(maxAbsDiff(shifted, expected), 1e-12);
  // One block: shifting is the identity (hold repeats the only block).
  Eigen::VectorXd single(2);
  single << 7.0, 8.0;
  EXPECT_LT(maxAbsDiff(mpc::shiftControlSequence(single, 1), single),
            1e-12);
}

TEST(ProjectedGradient, GoldenMatchesExact) {
  const GoldenQp g = goldenQp();
  const mpc::QpResult result = mpc::solveProjectedGradient(
      g.h, g.f, g.a, g.lower, g.upper);
  EXPECT_EQ(result.status, mpc::QpStatus::kSolved);
  EXPECT_GT(result.iterations, 0);
  // Dual FISTA with gradient-mapping tol 1e-9: sandbox mirror
  // reaches ~1e-12 in ~70 iterations. Bound keeps three orders of
  // margin for the C++ ldlt/eigenvalue path.
  EXPECT_LT(maxAbsDiff(result.x, g.x_star), 1e-6);
  EXPECT_NEAR(result.objective, g.objective, 1e-7);
  EXPECT_LE(result.primal_violation, 1e-6);
}

TEST(ProjectedGradient, UnconstrainedMatchesD7) {
  const GoldenQp g = goldenQp();
  const double inf = std::numeric_limits<double>::infinity();
  const Eigen::MatrixXd a = Eigen::MatrixXd::Identity(3, 3);
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant(3, -inf);
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant(3, inf);
  const mpc::QpResult result =
      mpc::solveProjectedGradient(g.h, g.f, a, lower, upper);
  ASSERT_EQ(result.status, mpc::QpStatus::kSolved);
  const Eigen::VectorXd expected =
      mpc::solveUnconstrainedQp(g.h, g.f);
  EXPECT_LT(maxAbsDiff(result.x, expected), 1e-8);
}

TEST(ProjectedGradient, MatchesOsqpOnMpcScaled) {
  const mpc::ScaledQp scaled = mpcScaledQp();
  mpc::OsqpQpSolver solver;
  const mpc::QpResult osqp = solver.solve(
      scaled.H, scaled.f, scaled.A, scaled.lower, scaled.upper);
  ASSERT_EQ(osqp.status, mpc::QpStatus::kSolved);
  const mpc::QpResult pg = mpc::solveProjectedGradient(
      scaled.H, scaled.f, scaled.A, scaled.lower, scaled.upper);
  ASSERT_EQ(pg.status, mpc::QpStatus::kSolved);
  // Two unrelated algorithms (ADMM vs dual FISTA) on the same
  // 80-row problem. Sandbox mirror: PG optimum objective -2.137,
  // first block saturated. Agreement bound is set by OSQP's eps,
  // not by PG, which converges far tighter here.
  EXPECT_LT(maxAbsDiff(pg.x, osqp.x), 1e-4);
  EXPECT_NEAR(pg.objective, osqp.objective, 1e-5);
  EXPECT_LE(pg.primal_violation, 1e-6);
}

TEST(ProjectedGradient, MaxIterReportedWhenCapped) {
  const GoldenQp g = goldenQp();
  mpc::QpSolverSettings settings;
  settings.pg_max_iter = 1;
  const mpc::QpResult result = mpc::solveProjectedGradient(
      g.h, g.f, g.a, g.lower, g.upper, settings);
  EXPECT_EQ(result.status, mpc::QpStatus::kMaxIterReached);
  EXPECT_EQ(result.iterations, 1);
}

TEST(QpSolver, RejectsBadInputs) {
  const GoldenQp g = goldenQp();
  mpc::OsqpQpSolver solver;
  // Gradient size does not match H.
  EXPECT_THROW(solver.solve(g.h, Eigen::VectorXd::Zero(2), g.a,
                            g.lower, g.upper),
               std::invalid_argument);
  // Bound size does not match A rows.
  EXPECT_THROW(solver.solve(g.h, g.f, g.a, Eigen::VectorXd::Zero(4),
                            g.upper),
               std::invalid_argument);
  EXPECT_THROW(mpc::solveProjectedGradient(
                   g.h, Eigen::VectorXd::Zero(2), g.a, g.lower,
                   g.upper),
               std::invalid_argument);
  // Non-positive-definite H: PG needs H^{-1} via ldlt.
  Eigen::MatrixXd indefinite = Eigen::MatrixXd::Zero(2, 2);
  indefinite(0, 0) = 1.0;
  indefinite(1, 1) = -1.0;
  EXPECT_THROW(mpc::solveProjectedGradient(
                   indefinite, Eigen::VectorXd::Zero(2),
                   Eigen::MatrixXd::Identity(2, 2),
                   Eigen::VectorXd::Constant(2, -1.0),
                   Eigen::VectorXd::Constant(2, 1.0)),
               std::runtime_error);
  // Bad settings and bad shift requests.
  mpc::QpSolverSettings bad;
  bad.eps_abs = 0.0;
  EXPECT_THROW(mpc::OsqpQpSolver{bad}, std::invalid_argument);
  EXPECT_THROW(mpc::shiftControlSequence(Eigen::VectorXd::Zero(6), 2),
               std::invalid_argument);
  EXPECT_THROW(mpc::shiftControlSequence(Eigen::VectorXd::Zero(6), 0),
               std::invalid_argument);
}
