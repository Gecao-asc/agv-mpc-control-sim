// D12 acceptance tests: Pure Pursuit and cascade PID baselines,
// plus the common TrackingController interface used to run MPC,
// Pure Pursuit, and PID in the same experiment loop.
// Save as tests/test_baselines.cpp. Interfaces per
// 15-1_D12_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/config.hpp"
#include "mpc/reference.hpp"
#include "mpc/simulator.hpp"
#include "mpc/types.hpp"

namespace {

mpc::ReferencePath straightReference() {
  const mpc::MpcConfig cfg;
  return mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {12.0, 0.0}}, cfg);
}

mpc::ReferencePath manualReference(double v_ref) {
  mpc::ReferencePath ref;
  ref.length = 2.0;
  ref.points.resize(3);
  for (int i = 0; i < 3; ++i) {
    ref.points[i].s = static_cast<double>(i);
    ref.points[i].x = static_cast<double>(i);
    ref.points[i].y = 0.0;
    ref.points[i].theta = 0.0;
    ref.points[i].kappa = 0.0;
    ref.points[i].v_ref = v_ref;
    ref.points[i].omega_ref = 0.0;
  }
  return ref;
}

mpc::State makeState(double px, double py, double theta, double v,
                     double omega) {
  mpc::State x;
  x << px, py, theta, v, omega;
  return x;
}

void runClosedLoop(mpc::TrackingController& controller,
                   const mpc::ReferencePath& ref, int steps,
                   mpc::State& x) {
  mpc::Simulator sim;  // nominal plant: tau = 0.08, gain 1, no drift
  controller.reset();
  for (int i = 0; i < steps; ++i) {
    const mpc::Control u = controller.step(ref, x);
    ASSERT_TRUE(u.allFinite());
    EXPECT_LE(std::abs(u[mpc::kA]), 0.8 + 1e-12);
    EXPECT_LE(std::abs(u[mpc::kAlpha]), 3.0 + 1e-12);
    x = sim.step(x, u, 0.05);
  }
}

}  // namespace

TEST(PurePursuit, OnReferenceCruiseNeedsNoCommand) {
  const mpc::ReferencePath ref = straightReference();
  mpc::PurePursuitController controller;
  const mpc::State x = makeState(5.0, 0.0, 0.0, 1.0, 0.0);
  const mpc::Control u = controller.step(ref, x);
  EXPECT_NEAR(u[mpc::kA], 0.0, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], 0.0, 1e-12);
}

TEST(PurePursuit, LeftOffsetSteersRightHandComputed) {
  const mpc::ReferencePath ref = straightReference();
  mpc::PurePursuitController controller;
  // v = 1 -> lookahead = 0.35 + 0.45 = 0.80 m.
  // Target body coordinates are (0.80, -0.10), so
  // kappa = 2*(-0.10)/(0.80^2+0.10^2) = -0.307692 1/m.
  // alpha = 4.0 * (1.0*kappa - 0) = -1.230769 rad/s^2.
  const mpc::State x = makeState(5.0, 0.1, 0.0, 1.0, 0.0);
  const mpc::Control u = controller.step(ref, x);
  EXPECT_NEAR(u[mpc::kA], 0.0, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], -1.230769, 1e-6);
}

TEST(PurePursuit, LookaheadScalesWithSpeed) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PurePursuitController controller;
  const mpc::Control slow =
      controller.step(ref, makeState(0.0, 0.1, 0.0, 0.0, 0.0));
  const mpc::Control fast =
      controller.step(ref, makeState(0.0, 0.1, 0.0, 1.0, 0.0));
  EXPECT_LT(slow[mpc::kAlpha], 0.0);
  EXPECT_LT(fast[mpc::kAlpha], 0.0);
  // A longer lookahead at speed gives a gentler steering command.
  EXPECT_GT(fast[mpc::kAlpha], slow[mpc::kAlpha]);
}

TEST(PurePursuit, UsesCurvatureLimitedProfileSpeed) {
  const mpc::ReferencePath ref = manualReference(0.4);
  mpc::PurePursuitController controller;
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.0, 0.0);
  const mpc::Control u = controller.step(ref, x);
  // a = speed_gain * (v_target - v) = 1.5 * 0.4 = 0.6.
  EXPECT_NEAR(u[mpc::kA], 0.6, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], 0.0, 1e-12);
}

TEST(PurePursuit, ClosedLoopStraightConverges) {
  const mpc::ReferencePath ref = straightReference();
  mpc::PurePursuitController controller;
  mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  runClosedLoop(controller, ref, 120, x);
  EXPECT_LT(std::abs(x[mpc::kPy]), 0.01);
  EXPECT_LT(std::abs(x[mpc::kTheta]), 0.01);
  EXPECT_NEAR(x[mpc::kV], 1.0, 0.02);
  EXPECT_GT(x[mpc::kPx], 10.4);
}

TEST(Pid, ZeroErrorZeroCommand) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PidController controller;
  const mpc::Control u =
      controller.step(ref, makeState(0.0, 0.0, 0.0, 1.0, 0.0));
  EXPECT_NEAR(u[mpc::kA], 0.0, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], 0.0, 1e-12);
}

TEST(Pid, SpeedIntegralAccumulatesHandComputed) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PidController controller;
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  // e_v = 0.4. First integral = 0.4*0.05 = 0.02, derivative = 0:
  // a = 1.8*0.4 + 0.08*0.02 = 0.7216.
  const mpc::Control first = controller.step(ref, x);
  EXPECT_NEAR(first[mpc::kA], 0.7216, 1e-12);
  EXPECT_NEAR(controller.integralSpeed(), 0.02, 1e-12);
  // Same state again: integral = 0.04, derivative remains zero.
  const mpc::Control second = controller.step(ref, x);
  EXPECT_NEAR(second[mpc::kA], 0.7232, 1e-12);
  EXPECT_NEAR(controller.integralSpeed(), 0.04, 1e-12);
}

TEST(Pid, LeftOffsetSteersRightHandComputed) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PidController controller;
  // ey = 0.3 -> desired heading offset
  // atan2(-0.8*0.3, 1.0) = -0.235545 rad.
  // omega_cmd = 2.6*(-0.235545) + 0.08*(-0.235545*0.05)
  //           = -0.613359 rad/s; alpha = 4*omega_cmd.
  const mpc::Control u =
      controller.step(ref, makeState(0.0, 0.3, 0.0, 1.0, 0.0));
  EXPECT_NEAR(u[mpc::kA], 0.0, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], -2.453437, 1e-6);
  EXPECT_NEAR(controller.integralHeading(), -0.011777, 1e-6);
}

TEST(Pid, AntiWindupStopsIntegralWhileSaturated) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PidController controller;
  const mpc::State x = makeState(0.0, 0.0, 0.0, -1.0, 0.0);
  mpc::Control u = mpc::Control::Zero();
  for (int i = 0; i < 20; ++i) {
    u = controller.step(ref, x);
    EXPECT_NEAR(u[mpc::kA], 0.8, 1e-12);
  }
  // Conditional integration: saturation in the same direction as
  // the speed error must not charge the integral.
  EXPECT_NEAR(controller.integralSpeed(), 0.0, 1e-15);
}

TEST(Pid, ResetClearsMemoryAndBadInputRejected) {
  const mpc::ReferencePath ref = manualReference(1.0);
  mpc::PidController controller;
  controller.step(ref, makeState(0.0, 0.3, 0.0, 0.6, 0.0));
  EXPECT_NE(controller.integralSpeed(), 0.0);
  EXPECT_NE(controller.integralHeading(), 0.0);
  controller.reset();
  EXPECT_NEAR(controller.integralSpeed(), 0.0, 1e-15);
  EXPECT_NEAR(controller.integralHeading(), 0.0, 1e-15);

  mpc::State bad = makeState(0.0, 0.0, 0.0, 1.0, 0.0);
  bad[mpc::kPy] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(controller.step(ref, bad), std::invalid_argument);
  EXPECT_THROW(controller.step(mpc::ReferencePath{},
                               makeState(0.0, 0.0, 0.0, 1.0, 0.0)),
               std::invalid_argument);
}

TEST(Pid, ClosedLoopStraightConverges) {
  const mpc::ReferencePath ref = straightReference();
  mpc::PidController controller;
  mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  runClosedLoop(controller, ref, 120, x);
  EXPECT_LT(std::abs(x[mpc::kPy]), 0.01);
  EXPECT_LT(std::abs(x[mpc::kTheta]), 0.01);
  EXPECT_NEAR(x[mpc::kV], 1.0, 0.03);
  EXPECT_GT(x[mpc::kPx], 10.4);
}

TEST(TrackingInterface, ThreeControllersRunSameLoop) {
  const mpc::ReferencePath ref = straightReference();
  std::vector<std::unique_ptr<mpc::TrackingController>> controllers;
  controllers.push_back(std::make_unique<mpc::MpcTrackingController>());
  controllers.push_back(std::make_unique<mpc::PurePursuitController>());
  controllers.push_back(std::make_unique<mpc::PidController>());

  for (std::unique_ptr<mpc::TrackingController>& controller :
       controllers) {
    mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
    runClosedLoop(*controller, ref, 100, x);
    EXPECT_GT(x[mpc::kPx], 9.0);
    EXPECT_LT(std::abs(x[mpc::kPy]), 0.05);
    EXPECT_TRUE(x.allFinite());
  }
}

TEST(TrackingInterface, MpcAdapterKeepsDiagnosticsAndRejectsBadSettings) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcTrackingController controller;
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  const mpc::Control u = controller.step(ref, x);
  EXPECT_TRUE(u.allFinite());
  EXPECT_NEAR((u - controller.lastOutput().u_cmd).norm(), 0.0, 1e-15);
  controller.reset();
  EXPECT_NEAR(controller.lastOutput().u_cmd.norm(), 0.0, 1e-15);

  mpc::PurePursuitSettings bad_pp;
  bad_pp.lookahead_min = 1.2;
  bad_pp.lookahead_max = 1.0;
  EXPECT_THROW(mpc::PurePursuitController{bad_pp},
               std::invalid_argument);

  mpc::PidSettings bad_pid;
  bad_pid.integral_speed_limit = 0.0;
  EXPECT_THROW(mpc::PidController{bad_pid}, std::invalid_argument);
}
