// D11 acceptance tests: plant simulator (actuator lag, gain,
// lateral drift), corridor safety validator, and closed-loop
// runs of controller + simulator. Save as tests/test_simulator.cpp.
// Interfaces per 14-1_D11_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/controller.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/reference.hpp"
#include "mpc/safety.hpp"
#include "mpc/simulator.hpp"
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

}  // namespace

TEST(Simulator, NoLagMatchesExactKinematics) {
  mpc::PlantSettings plant;
  plant.tau = 0.0;
  mpc::Simulator sim(plant);
  const mpc::State x = makeState(1.0, 2.0, 0.3, 0.6, 0.2);
  mpc::Control u;
  u << 0.8, -1.0;
  const mpc::State y = sim.step(x, u, 0.05);
  const mpc::State expected = mpc::stepExact(x, u, 0.05);
  EXPECT_NEAR((y - expected).norm(), 0.0, 1e-15);
  EXPECT_NEAR(sim.actuator()[mpc::kA], 0.8, 1e-15);
}

TEST(Simulator, ActuatorLagStepResponse) {
  mpc::PlantSettings plant;
  plant.tau = 0.08;
  mpc::Simulator sim(plant);
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.0, 0.0);
  mpc::Control u;
  u << 0.8, 0.0;
  const mpc::State y = sim.step(x, u, 0.05);
  // alpha = 1 - exp(-dt/tau) = 0.4647; a_act = alpha * 0.8.
  EXPECT_NEAR(sim.actuator()[mpc::kA], 0.371791, 1e-6);
  EXPECT_NEAR(y[mpc::kV], 0.018590, 1e-6);
  // Pose advances with step-start velocity (zero here).
  EXPECT_NEAR(y[mpc::kPx], 0.0, 1e-15);
}

TEST(Simulator, GainScalesCommand) {
  mpc::PlantSettings plant;
  plant.tau = 0.0;
  plant.gain = 0.7;
  mpc::Simulator sim(plant);
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.0, 0.0);
  mpc::Control u;
  u << 0.8, 2.0;
  const mpc::State y = sim.step(x, u, 0.05);
  EXPECT_NEAR(sim.actuator()[mpc::kA], 0.56, 1e-15);
  EXPECT_NEAR(y[mpc::kV], 0.028, 1e-15);
  EXPECT_NEAR(y[mpc::kOmega], 0.07, 1e-15);
}

TEST(Simulator, LateralDriftPushesSideways) {
  mpc::PlantSettings plant;
  plant.tau = 0.0;
  plant.lateral_drift = 0.05;
  mpc::Simulator sim(plant);
  const mpc::State x = makeState(0.0, 0.0, 0.0, 1.0, 0.0);
  const mpc::State y = sim.step(x, mpc::Control::Zero(), 0.05);
  EXPECT_NEAR(y[mpc::kPx], 0.05, 1e-15);
  EXPECT_NEAR(y[mpc::kPy], 0.0025, 1e-15);
}

TEST(Simulator, ResetClearsActuatorAndRejectsBadInput) {
  mpc::Simulator sim;
  const mpc::State x = makeState(0.0, 0.0, 0.0, 0.0, 0.0);
  mpc::Control u;
  u << 0.8, 0.0;
  sim.step(x, u, 0.05);
  EXPECT_GT(sim.actuator()[mpc::kA], 0.0);
  sim.reset();
  EXPECT_NEAR(sim.actuator().norm(), 0.0, 1e-15);

  EXPECT_THROW(sim.step(x, u, 0.0), std::invalid_argument);
  mpc::PlantSettings bad;
  bad.tau = -1.0;
  EXPECT_THROW(mpc::Simulator{bad}, std::invalid_argument);
  bad = mpc::PlantSettings{};
  bad.gain = 0.0;
  EXPECT_THROW(mpc::Simulator{bad}, std::invalid_argument);
}

TEST(CorridorValidator, InsideCorridorPasses) {
  std::vector<mpc::RefPoint> refs(3);
  for (mpc::RefPoint& r : refs) {
    r.corridor = 0.5;
  }
  Eigen::VectorXd predicted = Eigen::VectorXd::Zero(10);
  predicted[mpc::kPy] = 0.3;          // stage 1 ey
  predicted[mpc::kNx + mpc::kPy] = -0.4;  // stage 2 ey
  const mpc::CorridorValidation result =
      mpc::validatePredictedCorridor(predicted, refs);
  EXPECT_TRUE(result.ok);
  EXPECT_NEAR(result.max_ratio, 0.8, 1e-15);
  EXPECT_EQ(result.worst_stage, 2);
}

TEST(CorridorValidator, ViolationReportsWorstStage) {
  std::vector<mpc::RefPoint> refs(3);
  for (mpc::RefPoint& r : refs) {
    r.corridor = 0.5;
  }
  Eigen::VectorXd predicted = Eigen::VectorXd::Zero(10);
  predicted[mpc::kPy] = 0.6;
  const mpc::CorridorValidation result =
      mpc::validatePredictedCorridor(predicted, refs);
  EXPECT_FALSE(result.ok);
  EXPECT_NEAR(result.max_ratio, 1.2, 1e-15);
  EXPECT_EQ(result.worst_stage, 1);
}

TEST(CorridorValidator, ZeroCorridorSkippedAndSizeChecked) {
  std::vector<mpc::RefPoint> refs(3);  // corridor = 0: disabled
  Eigen::VectorXd predicted = Eigen::VectorXd::Zero(10);
  predicted[mpc::kPy] = 5.0;
  const mpc::CorridorValidation result =
      mpc::validatePredictedCorridor(predicted, refs);
  EXPECT_TRUE(result.ok);
  EXPECT_NEAR(result.max_ratio, 0.0, 1e-15);
  EXPECT_EQ(result.worst_stage, -1);

  EXPECT_THROW(mpc::validatePredictedCorridor(
                   Eigen::VectorXd::Zero(7), refs),
               std::invalid_argument);
  EXPECT_THROW(mpc::validatePredictedCorridor(predicted,
                                              std::vector<mpc::RefPoint>(2)),
               std::invalid_argument);
}

TEST(ClosedLoopSim, NominalPlantConverges) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  mpc::Simulator sim;  // tau = 0.08, gain 1, no drift
  mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  for (int i = 0; i < 100; ++i) {
    const mpc::MpcOutput out = controller.step(ref, x);
    ASSERT_TRUE(out.u_cmd.allFinite());
    x = sim.step(x, out.u_cmd, 0.05);
  }
  EXPECT_LT(std::abs(x[mpc::kPy]), 0.02);
  EXPECT_LT(std::abs(x[mpc::kTheta]), 0.02);
  EXPECT_NEAR(x[mpc::kV], 1.0, 0.05);
  EXPECT_GT(x[mpc::kPx], 9.0);
}

TEST(ClosedLoopSim, MismatchedPlantStillConverges) {
  const mpc::ReferencePath ref = straightReference();
  mpc::MpcController controller;
  mpc::PlantSettings plant;
  plant.tau = 0.15;          // Exp.3 mismatch values
  plant.gain = 0.7;
  plant.lateral_drift = 0.05;
  mpc::Simulator sim(plant);
  mpc::State x = makeState(5.0, 0.3, 0.0, 0.6, 0.0);
  int fallback_count = 0;
  for (int i = 0; i < 160; ++i) {
    const mpc::MpcOutput out = controller.step(ref, x);
    ASSERT_TRUE(out.u_cmd.allFinite());
    if (out.fallback_level != mpc::FallbackLevel::kNone) {
      ++fallback_count;
    }
    x = sim.step(x, out.u_cmd, 0.05);
  }
  EXPECT_LT(std::abs(x[mpc::kPy]), 0.10);
  EXPECT_GT(x[mpc::kPx], 10.0);
  EXPECT_EQ(fallback_count, 0);
}
