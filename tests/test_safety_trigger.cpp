// D10 acceptance tests: event-trigger policy, error guard,
// fallback hierarchy, and preallocated controller buffers.
// Save as tests/test_safety_trigger.cpp.
// Interfaces per 13-1_D10_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/controller.hpp"
#include "mpc/reference.hpp"
#include "mpc/safety.hpp"
#include "mpc/trigger_policy.hpp"
#include "mpc/types.hpp"

namespace {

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

TEST(TriggerPolicy, PeriodicAlwaysResolves) {
  mpc::TriggerPolicy policy;
  for (int i = 0; i < 5; ++i) {
    const mpc::TriggerDecision d = policy.decide(0.0, 0.0, 0.05);
    EXPECT_TRUE(d.resolve);
    EXPECT_EQ(d.steps_since_solve, 0);
  }
}

TEST(TriggerPolicy, StaticThresholdAndFirstSolve) {
  mpc::TriggerSettings settings;
  settings.mode = mpc::TriggerMode::kStatic;
  settings.static_threshold = 0.05;
  settings.max_interval = 10;
  mpc::TriggerPolicy policy(settings);

  // First call always solves, even with zero deviation.
  EXPECT_TRUE(policy.decide(0.0, 0.0, 0.05).resolve);
  const mpc::TriggerDecision quiet = policy.decide(0.01, 0.0, 0.05);
  EXPECT_FALSE(quiet.resolve);
  EXPECT_NEAR(quiet.threshold, 0.05, 1e-12);
  EXPECT_EQ(quiet.steps_since_solve, 0);
  const mpc::TriggerDecision loud = policy.decide(0.06, 0.0, 0.05);
  EXPECT_TRUE(loud.resolve);
  EXPECT_EQ(loud.steps_since_solve, 1);
}

TEST(TriggerPolicy, DynamicEtaHandComputed) {
  mpc::TriggerSettings settings;
  settings.mode = mpc::TriggerMode::kDynamic;
  settings.sigma = 0.5;
  settings.alpha = 1.0;
  settings.max_interval = 10;
  mpc::TriggerPolicy policy(settings);

  // eta <- max(0, (1-alpha*dt)*eta + dt*(sigma*||e||_Q - d)).
  const mpc::TriggerDecision first = policy.decide(0.0, 2.0, 0.05);
  EXPECT_TRUE(first.resolve);
  EXPECT_NEAR(first.eta, 0.05, 1e-12);
  EXPECT_NEAR(first.threshold, 1.05, 1e-12);

  const mpc::TriggerDecision second = policy.decide(0.0, 2.0, 0.05);
  EXPECT_FALSE(second.resolve);
  EXPECT_NEAR(second.eta, 0.0975, 1e-12);
  EXPECT_NEAR(second.threshold, 1.0975, 1e-12);

  const mpc::TriggerDecision third = policy.decide(1.2, 2.0, 0.05);
  EXPECT_TRUE(third.resolve);
  EXPECT_NEAR(third.eta, 0.082625, 1e-12);
  EXPECT_NEAR(third.threshold, 1.082625, 1e-12);
}

TEST(TriggerPolicy, MaxIntervalForcesResolveAndReset) {
  mpc::TriggerSettings settings;
  settings.mode = mpc::TriggerMode::kStatic;
  settings.static_threshold = 100.0;
  settings.max_interval = 2;
  mpc::TriggerPolicy policy(settings);

  EXPECT_TRUE(policy.decide(0.0, 0.0, 0.05).resolve);
  EXPECT_FALSE(policy.decide(0.0, 0.0, 0.05).resolve);
  EXPECT_FALSE(policy.decide(0.0, 0.0, 0.05).resolve);
  // Two skipped cycles is the cap: the next call must solve.
  EXPECT_TRUE(policy.decide(0.0, 0.0, 0.05).resolve);

  policy.reset();
  EXPECT_NEAR(policy.eta(), 0.0, 1e-15);
  EXPECT_TRUE(policy.decide(0.0, 0.0, 0.05).resolve);
}

TEST(TriggerPolicy, RejectsBadSettingsAndInputs) {
  mpc::TriggerSettings bad;
  bad.static_threshold = -1.0;
  EXPECT_THROW(mpc::TriggerPolicy{bad}, std::invalid_argument);
  bad = mpc::TriggerSettings{};
  bad.max_interval = 0;
  EXPECT_THROW(mpc::TriggerPolicy{bad}, std::invalid_argument);

  mpc::TriggerPolicy policy;
  EXPECT_THROW(policy.decide(-0.1, 0.0, 0.05), std::invalid_argument);
  EXPECT_THROW(policy.decide(0.0, 0.0, 0.0), std::invalid_argument);
}

TEST(Safety, GuardThresholds) {
  const mpc::GuardSettings guard;
  EXPECT_FALSE(mpc::guardViolated(makeState(0.3, 0.4, 0.2, 0.0, 0.0),
                                  guard));
  // Position error norm sqrt(1.2^2 + 1.2^2) > 1.5.
  EXPECT_TRUE(mpc::guardViolated(makeState(1.2, 1.2, 0.0, 0.0, 0.0),
                                 guard));
  EXPECT_TRUE(mpc::guardViolated(makeState(0.0, 0.0, 1.1, 0.0, 0.0),
                                 guard));

  mpc::GuardSettings off = guard;
  off.enabled = false;
  EXPECT_FALSE(mpc::guardViolated(makeState(10.0, 0.0, 3.0, 0.0, 0.0),
                                  off));
}

TEST(Safety, SafeStopCommandClamped) {
  const mpc::MpcConfig cfg;
  const mpc::Control u =
      mpc::safeStopCommand(makeState(0.0, 0.0, 0.0, 2.0, 1.0), cfg);
  EXPECT_NEAR(u[mpc::kA], -cfg.a_max, 1e-12);
  EXPECT_NEAR(u[mpc::kAlpha], -cfg.alpha_max, 1e-12);

  const mpc::Control gentle =
      mpc::safeStopCommand(makeState(0.0, 0.0, 0.0, 0.02, -0.05), cfg);
  EXPECT_NEAR(gentle[mpc::kA], -0.4, 1e-12);
  EXPECT_NEAR(gentle[mpc::kAlpha], 1.0, 1e-12);
}

TEST(Safety, ClampCommandToLimits) {
  const mpc::MpcConfig cfg;
  mpc::Control u;
  u << 5.0, -9.0;
  const mpc::Control clamped = mpc::clampCommand(u, cfg);
  EXPECT_NEAR(clamped[mpc::kA], cfg.a_max, 1e-12);
  EXPECT_NEAR(clamped[mpc::kAlpha], -cfg.alpha_max, 1e-12);
}

TEST(ControllerSafety, GuardFallsBackToShiftedSequence) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  const mpc::MpcOutput first =
      controller.step(ref, makeState(5.0, 0.3, 0.0, 0.6, 0.0));
  ASSERT_TRUE(first.resolved);
  ASSERT_EQ(first.fallback_level, mpc::FallbackLevel::kNone);

  // Lateral offset 2 m exceeds the 1.5 m guard: no QP solve, the
  // shifted previous sequence is executed instead.
  const mpc::MpcOutput guarded =
      controller.step(ref, makeState(5.05, 2.0, 0.0, 0.6, 0.0));
  EXPECT_TRUE(guarded.guard_triggered);
  EXPECT_FALSE(guarded.resolved);
  EXPECT_EQ(guarded.fallback_level,
            mpc::FallbackLevel::kShiftedSequence);
  EXPECT_TRUE(guarded.u_cmd.allFinite());
  EXPECT_LE(std::abs(guarded.u_cmd[mpc::kA]), 0.8 + 1e-12);
  EXPECT_LE(std::abs(guarded.u_cmd[mpc::kAlpha]), 3.0 + 1e-12);
  const Eigen::VectorXd expected =
      mpc::shiftControlSequence(first.du_sequence, 5);
  EXPECT_LT(maxAbsDiff(guarded.du_sequence, expected), 1e-12);
}

TEST(ControllerSafety, SolverFailureFallsBackToShiftedSequence) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  const mpc::MpcOutput first =
      controller.step(ref, makeState(5.0, 0.3, 0.0, 0.6, 0.0));
  ASSERT_TRUE(first.resolved);

  // v = 2 m/s violates the velocity bound at stage 1: primal
  // infeasible, so the shifted previous sequence takes over.
  const mpc::MpcOutput failed =
      controller.step(ref, makeState(5.05, 0.3, 0.0, 2.0, 0.0));
  EXPECT_EQ(failed.status, mpc::QpStatus::kPrimalInfeasible);
  EXPECT_FALSE(failed.resolved);
  EXPECT_EQ(failed.fallback_level,
            mpc::FallbackLevel::kShiftedSequence);
  EXPECT_TRUE(failed.u_cmd.allFinite());
  const Eigen::VectorXd expected =
      mpc::shiftControlSequence(first.du_sequence, 5);
  EXPECT_LT(maxAbsDiff(failed.du_sequence, expected), 1e-12);
}

TEST(ControllerSafety, FirstStepFailureSafeStops) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  const mpc::MpcOutput out =
      controller.step(ref, makeState(5.0, 0.0, 0.0, 2.0, 0.0));
  EXPECT_EQ(out.status, mpc::QpStatus::kPrimalInfeasible);
  EXPECT_FALSE(out.resolved);
  EXPECT_EQ(out.fallback_level, mpc::FallbackLevel::kSafeStop);
  EXPECT_NEAR(out.du_sequence.norm(), 0.0, 1e-15);
  EXPECT_NEAR(out.u_cmd[mpc::kA], -0.8, 1e-12);
}

TEST(ControllerTrigger, StaticTriggerSkipsResolve) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcControllerSettings settings;
  settings.trigger.mode = mpc::TriggerMode::kStatic;
  settings.trigger.static_threshold = 10.0;
  settings.trigger.max_interval = 10;
  mpc::MpcController controller(settings);

  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  const mpc::MpcOutput first = controller.step(ref, x);
  EXPECT_TRUE(first.resolved);

  const mpc::MpcOutput second = controller.step(ref, x);
  EXPECT_FALSE(second.resolved);
  EXPECT_EQ(second.fallback_level,
            mpc::FallbackLevel::kShiftedSequence);
  EXPECT_EQ(second.steps_since_solve, 0);
  EXPECT_TRUE(second.u_cmd.allFinite());

  const mpc::MpcOutput third = controller.step(ref, x);
  EXPECT_FALSE(third.resolved);
  EXPECT_EQ(third.steps_since_solve, 1);
}

TEST(ControllerBuffers, CapacitiesStableAfterWarmup) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  controller.step(ref, x);
  const mpc::ControllerBufferStats before = controller.bufferStats();
  EXPECT_GE(before.stage_capacity, 20u);
  EXPECT_GE(before.gradient_capacity, 10u);
  EXPECT_GE(before.du_capacity, 10u);
  EXPECT_GE(before.predicted_capacity, 100u);

  controller.step(ref, x);
  const mpc::ControllerBufferStats after = controller.bufferStats();
  EXPECT_EQ(after.stage_capacity, before.stage_capacity);
  EXPECT_EQ(after.gradient_capacity, before.gradient_capacity);
  EXPECT_EQ(after.du_capacity, before.du_capacity);
  EXPECT_EQ(after.predicted_capacity, before.predicted_capacity);
}

TEST(ControllerSafety, ResetClearsTriggerAndFallbackState) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcControllerSettings settings;
  settings.trigger.mode = mpc::TriggerMode::kStatic;
  settings.trigger.static_threshold = 10.0;
  mpc::MpcController controller(settings);
  const mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  controller.step(ref, x);
  EXPECT_FALSE(controller.step(ref, x).resolved);

  controller.reset();
  const mpc::MpcOutput again = controller.step(ref, x);
  EXPECT_TRUE(again.resolved);
  EXPECT_FALSE(again.warm_started);
}
