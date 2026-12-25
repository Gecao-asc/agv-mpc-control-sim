// D13 acceptance tests: deterministic Exp.1 scenarios and the common
// episode runner/metrics used for MPC, Pure Pursuit, and PID.
// Save as tests/test_experiment.cpp. Interfaces per
// 16-1_D13_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/config.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

mpc::ReferencePath straightReference(double length = 12.0) {
  const mpc::MpcConfig cfg;
  return mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {length, 0.0}}, cfg);
}

mpc::State makeState(double px, double py, double theta, double v,
                     double omega) {
  mpc::State x;
  x << px, py, theta, v, omega;
  return x;
}

mpc::EpisodeSettings shortSettings(int max_steps) {
  mpc::EpisodeSettings settings;
  settings.max_steps = max_steps;
  settings.plant.tau = 0.0;  // exact hand checks: actuator = command
  settings.plant.gain = 1.0;
  settings.plant.lateral_drift = 0.0;
  return settings;
}

class ConstantController final : public mpc::TrackingController {
 public:
  explicit ConstantController(mpc::Control command) : command_(command) {}
  mpc::Control step(const mpc::ReferencePath&,
                    const mpc::State&) override {
    return command_;
  }
  void reset() override { ++reset_count; }
  int reset_count = 0;

 private:
  mpc::Control command_;
};

class AlternatingController final : public mpc::TrackingController {
 public:
  mpc::Control step(const mpc::ReferencePath&,
                    const mpc::State&) override {
    mpc::Control u;
    u << (calls_ % 2 == 0 ? 0.0 : 0.2), 0.1;
    ++calls_;
    return u;
  }
  void reset() override { calls_ = 0; }

 private:
  int calls_ = 0;
};

class ThrowingController final : public mpc::TrackingController {
 public:
  mpc::Control step(const mpc::ReferencePath&,
                    const mpc::State&) override {
    throw std::runtime_error("boom");
  }
  void reset() override {}
};

class NanController final : public mpc::TrackingController {
 public:
  mpc::Control step(const mpc::ReferencePath&,
                    const mpc::State&) override {
    mpc::Control u;
    u << std::numeric_limits<double>::quiet_NaN(), 0.0;
    return u;
  }
  void reset() override {}
};

}  // namespace

TEST(ExperimentScenario, OffsetsAreDeterministicAndBounded) {
  const std::vector<mpc::InitialOffset> offsets =
      mpc::generateInitialOffsets(20);
  ASSERT_EQ(offsets.size(), 20u);
  EXPECT_EQ(offsets[0].seed, 0);
  EXPECT_NEAR(offsets[0].lateral_offset, 0.22998648492818557, 1e-15);
  EXPECT_NEAR(offsets[0].heading_offset, -0.027388801180596, 1e-15);
  EXPECT_NEAR(offsets[1].lateral_offset, 0.03993694510336854, 1e-15);
  EXPECT_NEAR(offsets[1].heading_offset, 0.09831270290508043, 1e-15);
  for (const mpc::InitialOffset& offset : offsets) {
    EXPECT_GE(offset.lateral_offset, -0.3);
    EXPECT_LT(offset.lateral_offset, 0.3);
    EXPECT_GE(offset.heading_offset, -0.2);
    EXPECT_LT(offset.heading_offset, 0.2);
  }
  EXPECT_THROW(mpc::generateInitialOffsets(0), std::invalid_argument);
}

TEST(ExperimentScenario, InitialStateUsesLeftPositiveOffset) {
  const mpc::ReferencePath ref = straightReference();
  mpc::InitialOffset offset;
  offset.seed = 7;
  offset.lateral_offset = 0.3;
  offset.heading_offset = 0.2;
  const mpc::State x = mpc::makeInitialState(ref, offset, 0.6);
  EXPECT_NEAR(x[mpc::kPx], 0.0, 1e-12);
  EXPECT_NEAR(x[mpc::kPy], 0.3, 1e-12);
  EXPECT_NEAR(x[mpc::kTheta], 0.2, 1e-12);
  EXPECT_NEAR(x[mpc::kV], 0.6, 1e-12);
  EXPECT_NEAR(x[mpc::kOmega], 0.0, 1e-12);
}

TEST(ExperimentRunner, ConstantOffsetMetricsHandComputed) {
  const mpc::ReferencePath ref = straightReference();
  ConstantController controller(mpc::Control::Zero());
  const mpc::State x0 = makeState(0.0, 0.3, 0.0, 1.0, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(10));
  EXPECT_EQ(controller.reset_count, 1);
  EXPECT_EQ(result.steps, 10);
  ASSERT_EQ(result.samples.size(), 11u);
  EXPECT_FALSE(result.success);
  EXPECT_FALSE(result.reached_goal);
  EXPECT_NEAR(result.arrival_time, -1.0, 1e-12);
  EXPECT_NEAR(result.lateral_rms, 0.3, 1e-12);
  EXPECT_NEAR(result.lateral_max_abs, 0.3, 1e-12);
  EXPECT_NEAR(result.heading_rms, 0.0, 1e-12);
  EXPECT_NEAR(result.final_s, 0.5, 1e-12);
  EXPECT_NEAR(result.final_lateral_error, 0.3, 1e-12);
  EXPECT_TRUE(result.failure_reason.empty());
}

TEST(ExperimentRunner, ChatterIsPopulationVarianceOfCommandDeltas) {
  const mpc::ReferencePath ref = straightReference();
  AlternatingController controller;
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(5));
  // a = 0, .2, 0, .2, 0 -> deltas .2, -.2, .2, -.2 -> variance .04.
  EXPECT_NEAR(result.delta_a_variance, 0.04, 1e-12);
  EXPECT_NEAR(result.delta_alpha_variance, 0.0, 1e-12);
}

TEST(ExperimentRunner, CountsCommandViolationsAndSaturation) {
  const mpc::ReferencePath ref = straightReference();
  mpc::Control command;
  command << 1.0, 4.0;  // limits are a_max=.8, alpha_max=3
  ConstantController controller(command);
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(10));
EXPECT_EQ(result.command_violation_cycles, 10);
EXPECT_EQ(result.saturation_cycles, 10);
// omega reaches 1.6/1.8/2.0 on steps 8/9/10 (limit 1.5).
EXPECT_EQ(result.state_violation_cycles, 3);
}

TEST(ExperimentRunner, ArrivalUsesGoalMarginAndRunsFixedHorizon) {
  const mpc::ReferencePath ref = straightReference(2.0);
  ConstantController controller(mpc::Control::Zero());
  const mpc::State x0 = makeState(1.7, 0.0, 0.0, 1.0, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(10));
  EXPECT_TRUE(result.reached_goal);
  EXPECT_TRUE(result.success);
  EXPECT_NEAR(result.arrival_time, 0.05, 1e-12);
  EXPECT_EQ(result.steps, 10);  // fixed horizon: does not stop at arrival
  ASSERT_EQ(result.samples.size(), 11u);
}

TEST(ExperimentRunner, ControllerExceptionIsRecordedNotThrown) {
  const mpc::ReferencePath ref = straightReference();
  ThrowingController controller;
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(10));
  EXPECT_FALSE(result.success);
  EXPECT_EQ(result.steps, 0);
  ASSERT_EQ(result.samples.size(), 1u);
  EXPECT_NE(result.failure_reason.find("boom"), std::string::npos);
}

TEST(ExperimentRunner, NonFiniteCommandIsRecorded) {
  const mpc::ReferencePath ref = straightReference();
  NanController controller;
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, shortSettings(10));
  EXPECT_FALSE(result.success);
  EXPECT_EQ(result.steps, 0);
  EXPECT_EQ(result.failure_reason, "non-finite command");
}

TEST(ExperimentRunner, ObserverSeesEveryExecutedCycle) {
  const mpc::ReferencePath ref = straightReference();
  ConstantController controller(mpc::Control::Zero());
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  std::vector<int> seen_steps;
  const mpc::EpisodeResult result = mpc::runEpisode(
      controller, ref, x0, shortSettings(4),
      [&seen_steps](int step, const mpc::State&, const mpc::Control&) {
        seen_steps.push_back(step);
      });
  EXPECT_EQ(result.steps, 4);
  ASSERT_EQ(seen_steps.size(), 4u);
  EXPECT_EQ(seen_steps[0], 0);
  EXPECT_EQ(seen_steps[3], 3);
}

TEST(ExperimentRunner, RejectsInvalidSettingsAndReference) {
  const mpc::ReferencePath ref = straightReference();
  ConstantController controller(mpc::Control::Zero());
  const mpc::State x0 = makeState(0.0, 0.0, 0.0, 0.6, 0.0);
  mpc::EpisodeSettings bad = shortSettings(0);
  EXPECT_THROW(mpc::runEpisode(controller, ref, x0, bad),
               std::invalid_argument);
  const mpc::ReferencePath empty_ref;
  EXPECT_THROW(
      mpc::runEpisode(controller, empty_ref, x0, shortSettings(4)),
      std::invalid_argument);
}

TEST(ExperimentRunner, ThreeRealControllersShareRunner) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::State x0 = makeState(0.0, 0.3, 0.1, 0.6, 0.0);
  std::vector<std::unique_ptr<mpc::TrackingController>> controllers;
  controllers.push_back(std::make_unique<mpc::MpcTrackingController>());
  controllers.push_back(std::make_unique<mpc::PurePursuitController>());
  controllers.push_back(std::make_unique<mpc::PidController>());
  for (std::unique_ptr<mpc::TrackingController>& controller : controllers) {
    const mpc::EpisodeResult result =
        mpc::runEpisode(*controller, ref, x0, shortSettings(20));
    EXPECT_EQ(result.steps, 20);
    ASSERT_EQ(result.samples.size(), 21u);
    EXPECT_TRUE(std::isfinite(result.lateral_rms));
    EXPECT_EQ(result.command_violation_cycles, 0);
    EXPECT_TRUE(result.failure_reason.empty());
  }
}

TEST(ExperimentRunner, DefaultSettingsAreExp1Protocol) {
  const mpc::EpisodeSettings settings;
  EXPECT_EQ(settings.max_steps, 500);
  EXPECT_NEAR(settings.initial_speed, 0.6, 1e-12);
  EXPECT_NEAR(settings.goal_s_margin, 0.25, 1e-12);
  EXPECT_NEAR(settings.success_lateral_limit, 0.15, 1e-12);
  EXPECT_NEAR(settings.plant.tau, 0.08, 1e-12);
  EXPECT_NEAR(settings.plant.gain, 1.0, 1e-12);
  EXPECT_NEAR(settings.plant.lateral_drift, 0.0, 1e-12);
}
