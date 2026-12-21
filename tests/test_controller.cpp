// D9 acceptance tests: MPC controller core. Prepare/feedback RTI
// split, reference-window timing, delay-compensation prediction,
// cost diagnostics decomposition, solver-failure behaviour, and a
// straight-line closed loop. Save as tests/test_controller.cpp.
// Interfaces per 12-1_D9_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/controller.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/ocp_problem.hpp"
#include "mpc/qp_solver.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

// Straight 12 m path: trapezoid profile, cruise v_ref = 1 between
// s = 0.625 and s = 11.375 (D3 profile rules).
mpc::ReferencePath straightReference() {
  const mpc::MpcConfig cfg;
  return mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {12.0, 0.0}}, cfg);
}

mpc::State makeState(double px, double py, double theta, double v,
                     double omega) {
  mpc::State x;
  x << px, py, theta, v, omega;
  return x;
}

double maxAbsDiff(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  const Eigen::VectorXd diff = a - b;
  return diff.lpNorm<Eigen::Infinity>();
}

}  // namespace

TEST(ReferenceWindow, CruiseSpacingAndZeroFeedforward) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  const mpc::ReferenceWindow window =
      mpc::buildReferenceWindow(ref, 5.0, cfg);
  ASSERT_EQ(window.refs.size(), 21u);
  ASSERT_EQ(window.u_ref.size(), 20u);
  EXPECT_NEAR(window.s_start, 5.0, 1e-12);
  EXPECT_NEAR(window.refs[0].s, 5.0, 1e-12);
  // Cruise v_ref = 1: one step advances v_ref * dt = 0.05 m.
  EXPECT_NEAR(window.refs[1].s, 5.05, 1e-9);
  EXPECT_NEAR(window.refs[20].s, 6.0, 1e-9);
  EXPECT_NEAR(window.refs[0].v_ref, 1.0, 1e-12);
  for (const mpc::Control& u : window.u_ref) {
    EXPECT_NEAR(u.norm(), 0.0, 1e-12);
  }
}

TEST(ReferenceWindow, KickStartsFromRest) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  const mpc::ReferenceWindow window =
      mpc::buildReferenceWindow(ref, 0.0, cfg);
  // v_ref(0) = 0 must not freeze the window: first step is the
  // 0.5 * a_max * dt^2 = 0.001 m kick, then spacing grows.
  EXPECT_NEAR(window.refs[1].s, 0.001, 1e-12);
  EXPECT_GT(window.refs[2].s, 0.002);
  EXPECT_LT(window.refs[2].s, 0.003);
  for (int k = 1; k <= cfg.horizon_N; ++k) {
    EXPECT_GT(window.refs[k].s, window.refs[k - 1].s);
  }
  // Feedforward acceleration from the profile slope, inside limits.
  EXPECT_GT(window.u_ref[0][mpc::kA], 0.05);
  EXPECT_LE(window.u_ref[0][mpc::kA], cfg.a_max);
}

TEST(ReferenceWindow, ClampsBeyondEndAndRejectsBadInput) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  const mpc::ReferenceWindow window =
      mpc::buildReferenceWindow(ref, 99.0, cfg);
  EXPECT_NEAR(window.refs[0].s, 12.0, 1e-12);
  EXPECT_NEAR(window.refs[20].s, 12.0, 1e-12);

  const mpc::ReferencePath empty;
  EXPECT_THROW(mpc::buildReferenceWindow(empty, 0.0, cfg),
               std::invalid_argument);
  mpc::MpcConfig bad = cfg;
  bad.dt = 0.0;
  EXPECT_THROW(mpc::buildReferenceWindow(ref, 0.0, bad),
               std::invalid_argument);
}

TEST(DelayPrediction, HandComputedSubsteps) {
  // tau = 0.08 with dt = 0.05: substeps 0.05 + 0.03, Euler order
  // (pose from step-start velocities, then velocities update).
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.6, 0.5);
  mpc::Control u;
  u << 0.8, 1.0;
  const mpc::State y = mpc::predictDelayedState(x, u, 0.08, 0.05);
  // px: 0.6*0.05 + 0.64*cos(0.025)*0.03; py: 0.64*sin(0.025)*0.03.
  EXPECT_NEAR(y[mpc::kPx], 0.049194, 1e-6);
  EXPECT_NEAR(y[mpc::kPy], 0.000480, 1e-6);
  EXPECT_NEAR(y[mpc::kTheta], 0.0415, 1e-12);
  EXPECT_NEAR(y[mpc::kV], 0.664, 1e-12);
  EXPECT_NEAR(y[mpc::kOmega], 0.58, 1e-12);
}

TEST(DelayPrediction, ZeroTauIdentityAndRejectsBadInput) {
  const mpc::State x = makeState(1.0, 2.0, 0.3, 0.6, -0.2);
  const mpc::State y =
      mpc::predictDelayedState(x, mpc::Control::Zero(), 0.0, 0.05);
  EXPECT_NEAR((y - x).norm(), 0.0, 1e-15);
  EXPECT_THROW(
      mpc::predictDelayedState(x, mpc::Control::Zero(), -0.1, 0.05),
      std::invalid_argument);
  EXPECT_THROW(
      mpc::predictDelayedState(x, mpc::Control::Zero(), 0.08, 0.0),
      std::invalid_argument);
}

TEST(CostDiagnostics, HandComputedDecomposition) {
  // N = 2, M = 1, zero prediction maps: e_1 = e_2 = 0, so only
  // the k = 0 stage term and the (held) control term survive.
  mpc::CondensedOcp cond;
  cond.horizon_N = 2;
  cond.control_M = 1;
  cond.Phi = Eigen::MatrixXd::Zero(10, 5);
  cond.S = Eigen::MatrixXd::Zero(10, 2);
  cond.d = Eigen::VectorXd::Zero(10);
  const mpc::State e0 = makeState(1.0, 2.0, 0.5, 0.2, -0.1);
  Eigen::VectorXd u(2);
  u << 0.5, -1.0;
  const mpc::CostDiagnostics diag = mpc::computeCostDiagnostics(
      cond, mpc::defaultStageWeights(), mpc::MatrixA::Identity(), e0,
      u);
  // Q = diag(1, 10, 3, 0.2, 0.1), R = diag(0.05, 0.02).
  EXPECT_NEAR(diag.longitudinal, 1.0, 1e-12);
  EXPECT_NEAR(diag.lateral, 40.0, 1e-12);
  EXPECT_NEAR(diag.heading, 0.75, 1e-12);
  EXPECT_NEAR(diag.velocity, 0.009, 1e-12);
  // Hold: same du charged at k = 0 and k = 1.
  EXPECT_NEAR(diag.control, 2.0 * (0.05 * 0.25 + 0.02 * 1.0), 1e-12);
  EXPECT_NEAR(diag.terminal, 0.0, 1e-12);
  EXPECT_NEAR(diag.total, 41.824, 1e-12);
}

TEST(Controller, PrepareFeedbackMatchesStep) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  mpc::MpcControllerSettings settings;
  settings.delay_compensation = false;

  mpc::MpcController two_phase(settings);
  two_phase.prepare(ref, 5.0);
  const mpc::MpcOutput a = two_phase.feedback(x);

  mpc::MpcController one_step(settings);
  const mpc::MpcOutput b = one_step.step(ref, x);

  ASSERT_EQ(a.status, mpc::QpStatus::kSolved);
  ASSERT_EQ(b.status, mpc::QpStatus::kSolved);
  EXPECT_LT((a.u_cmd - b.u_cmd).norm(), 1e-6);
  EXPECT_LT(maxAbsDiff(a.du_sequence, b.du_sequence), 1e-6);
  EXPECT_NEAR(a.costs.total, b.costs.total, 1e-6);
}

TEST(Controller, FeedbackBeforePrepareThrows) {
  mpc::MpcController controller;
  EXPECT_FALSE(controller.prepared());
  EXPECT_THROW(
      controller.feedback(makeState(5.0, 0.0, 0.0, 0.6, 0.0)),
      std::logic_error);
}

TEST(Controller, FirstStepShapeLimitsAndWarmFlag) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  mpc::MpcController controller;
  const mpc::MpcOutput first = controller.step(ref, x);
  ASSERT_EQ(first.status, mpc::QpStatus::kSolved);
  EXPECT_EQ(first.du_sequence.size(), 10);
  EXPECT_EQ(first.predicted_errors.size(), 100);
  EXPECT_FALSE(first.warm_started);
  EXPECT_LE(std::abs(first.u_cmd[mpc::kA]), 0.8 + 1e-9);
  EXPECT_LE(std::abs(first.u_cmd[mpc::kAlpha]), 3.0 + 1e-9);
  EXPECT_GE(first.prepare_ms, 0.0);
  EXPECT_GE(first.feedback_ms, 0.0);
  // Cost groups must sum to the reported total.
  const mpc::CostDiagnostics& c = first.costs;
  EXPECT_NEAR(c.longitudinal + c.lateral + c.heading + c.velocity +
                  c.control + c.terminal,
              c.total, 1e-9);
  EXPECT_GT(c.total, 0.0);

  const mpc::MpcOutput second = controller.step(ref, x);
  ASSERT_EQ(second.status, mpc::QpStatus::kSolved);
  EXPECT_TRUE(second.warm_started);
}

TEST(Controller, ZeroErrorZeroCommandAndCost) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  const mpc::MpcOutput out =
      controller.step(ref, makeState(5.0, 0.0, 0.0, 1.0, 0.0));
  ASSERT_EQ(out.status, mpc::QpStatus::kSolved);
  EXPECT_LT(out.u_cmd.norm(), 1e-5);
  EXPECT_LT(out.du_sequence.lpNorm<Eigen::Infinity>(), 1e-5);
  EXPECT_LT(out.costs.total, 1e-6);
}

TEST(Controller, DelayCompensationShiftsError) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);

  mpc::MpcController with_delay;
  const mpc::MpcOutput on = with_delay.step(ref, x);
  EXPECT_TRUE(on.delay_compensated);
  EXPECT_NEAR(on.delay_horizon, 0.08, 1e-12);
  // Reference advances 1.0*0.08, car advances 0.6*0.08 (pipeline
  // command is u_ref = 0 on the first cycle): ex = -0.032.
  EXPECT_NEAR(on.e0[mpc::kPx], -0.032, 1e-9);
  EXPECT_NEAR(on.e0[mpc::kPy], 0.3, 1e-12);

  mpc::MpcControllerSettings settings;
  settings.delay_compensation = false;
  mpc::MpcController without_delay(settings);
  const mpc::MpcOutput off = without_delay.step(ref, x);
  EXPECT_FALSE(off.delay_compensated);
  EXPECT_NEAR(off.delay_horizon, 0.0, 1e-15);
  EXPECT_NEAR(off.e0[mpc::kPx], 0.0, 1e-12);
}

TEST(Controller, InfeasibleVelocityReportedFiniteCommand) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  // v = 2.0 is twice v_max; even full braking cannot bring the
  // first predicted velocity inside the bound: QP infeasible.
  const mpc::MpcOutput out =
      controller.step(ref, makeState(5.0, 0.0, 0.0, 2.0, 0.0));
  EXPECT_EQ(out.status, mpc::QpStatus::kPrimalInfeasible);
  EXPECT_TRUE(std::isfinite(out.u_cmd[mpc::kA]));
  EXPECT_TRUE(std::isfinite(out.u_cmd[mpc::kAlpha]));
  EXPECT_LE(std::abs(out.u_cmd[mpc::kA]), 0.8 + 1e-9);
  EXPECT_LE(std::abs(out.u_cmd[mpc::kAlpha]), 3.0 + 1e-9);
  EXPECT_NEAR(out.du_sequence.norm(), 0.0, 1e-15);
}

TEST(Controller, CorridorRespectedInPrediction) {
  mpc::ReferencePath ref = straightReference();
  for (mpc::RefPoint& point : ref.points) {
    point.corridor = 0.5;
  }
  mpc::MpcController controller;
  const mpc::MpcOutput out =
      controller.step(ref, makeState(5.0, 0.3, 0.0, 0.6, 0.0));
  ASSERT_EQ(out.status, mpc::QpStatus::kSolved);
  for (int k = 0; k < 20; ++k) {
    const double ey = out.predicted_errors[5 * k + mpc::kPy];
    EXPECT_LE(std::abs(ey), 0.5 + 1e-5);
  }
}

TEST(Controller, ClosedLoopStraightConverges) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  mpc::MpcController controller;
  mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  for (int k = 0; k < 100; ++k) {
    const mpc::MpcOutput out = controller.step(ref, x);
    ASSERT_EQ(out.status, mpc::QpStatus::kSolved) << "step " << k;
    EXPECT_LE(std::abs(out.u_cmd[mpc::kA]), cfg.a_max + 1e-9);
    EXPECT_LE(std::abs(out.u_cmd[mpc::kAlpha]),
              cfg.alpha_max + 1e-9);
    x = mpc::stepExact(x, out.u_cmd, cfg.dt);
  }
  EXPECT_LT(std::abs(x[mpc::kPy]), 0.01);
  EXPECT_LT(std::abs(x[mpc::kTheta]), 0.01);
  EXPECT_NEAR(x[mpc::kV], 1.0, 0.05);
  EXPECT_GT(x[mpc::kPx], 9.0);
}

TEST(Controller, RejectsBadSettings) {
  mpc::MpcControllerSettings bad_cfg;
  bad_cfg.cfg.horizon_N = 2;
  bad_cfg.cfg.control_M = 5;
  EXPECT_THROW(mpc::MpcController{bad_cfg}, std::invalid_argument);

  mpc::MpcControllerSettings bad_weights;
  bad_weights.weights.R(0, 0) = -1.0;
  EXPECT_THROW(mpc::MpcController{bad_weights},
               std::invalid_argument);

  mpc::MpcControllerSettings bad_solver;
  bad_solver.solver.eps_abs = 0.0;
  EXPECT_THROW(mpc::MpcController{bad_solver},
               std::invalid_argument);
}

TEST(Controller, ResetClearsPreparedAndWarmStart) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  mpc::MpcController controller;
  const mpc::MpcOutput first = controller.step(ref, x);
  ASSERT_EQ(first.status, mpc::QpStatus::kSolved);
  EXPECT_TRUE(controller.prepared());

  controller.reset();
  EXPECT_FALSE(controller.prepared());
  EXPECT_THROW(controller.feedback(x), std::logic_error);

  const mpc::MpcOutput again = controller.step(ref, x);
  ASSERT_EQ(again.status, mpc::QpStatus::kSolved);
  EXPECT_FALSE(again.warm_started);
}
