// test_kinematics.cpp -- D2 acceptance tests (types + config + kinematics).
// Save as tests/test_kinematics.cpp in D:\agv-mpc-control-sim.
// All expected values are derived in 5-1_D2_Guide.md; tolerances are stated
// next to each check together with the reason for the number.

#include <cmath>

#include <gtest/gtest.h>

#include "mpc/config.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/types.hpp"

namespace {

using mpc::Control;
using mpc::MpcConfig;
using mpc::State;

constexpr double kPi = 3.14159265358979323846;

// Fine-grained Euler reference: 2000 substeps of stepEuler. With a = alpha = 0
// the only integration error is the polygon-vs-arc error of the heading,
// which shrinks like 1/substeps; at 2000 substeps it is ~1e-7 m, far below
// the 1e-5 m tolerance used below.
State fineEulerReference(const State& x, const Control& u, double dt) {
  constexpr int kSubsteps = 2000;
  State cur = x;
  for (int i = 0; i < kSubsteps; ++i) {
    cur = mpc::stepEuler(cur, u, dt / kSubsteps);
  }
  return cur;
}

double positionError(const State& a, const State& b) {
  const double dx = a[mpc::kPx] - b[mpc::kPx];
  const double dy = a[mpc::kPy] - b[mpc::kPy];
  return std::sqrt(dx * dx + dy * dy);
}

}  // namespace

// ---------------------------------------------------------------- config ---

TEST(Config, DefaultsMatchLockedSpecs) {
  const MpcConfig cfg;
  EXPECT_DOUBLE_EQ(cfg.dt, 0.05);
  EXPECT_EQ(cfg.horizon_N, 20);
  EXPECT_EQ(cfg.control_M, 5);
  EXPECT_DOUBLE_EQ(cfg.v_max, 1.0);
  EXPECT_DOUBLE_EQ(cfg.omega_max, 1.5);
  EXPECT_DOUBLE_EQ(cfg.a_max, 0.8);
  EXPECT_DOUBLE_EQ(cfg.alpha_max, 3.0);
  EXPECT_DOUBLE_EQ(cfg.tau, 0.08);
}

TEST(Config, ValidateAcceptsDefaults) {
  EXPECT_TRUE(mpc::validateConfig(MpcConfig{}));
}

TEST(Config, ValidateRejectsNonPositiveDt) {
  MpcConfig cfg;
  cfg.dt = 0.0;
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg.dt = -0.05;
  EXPECT_FALSE(mpc::validateConfig(cfg));
}

TEST(Config, ValidateRejectsControlHorizonLongerThanPrediction) {
  MpcConfig cfg;
  cfg.horizon_N = 4;
  cfg.control_M = 5;  // M > N: more free moves than predicted steps
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg.horizon_N = 20;
  cfg.control_M = 0;  // M must be at least 1
  EXPECT_FALSE(mpc::validateConfig(cfg));
}

TEST(Config, ValidateRejectsNonPositiveLimitsAndNegativeTau) {
  MpcConfig cfg;
  cfg.v_max = 0.0;
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg = MpcConfig{};
  cfg.a_max = -0.8;
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg = MpcConfig{};
  cfg.tau = -0.08;
  EXPECT_FALSE(mpc::validateConfig(cfg));
}

// ------------------------------------------------------------ wrapAngle ---

TEST(WrapAngle, MapsToMinusPiPiInterval) {
  EXPECT_NEAR(mpc::wrapAngle(0.5), 0.5, 1e-12);
  EXPECT_NEAR(mpc::wrapAngle(kPi), kPi, 1e-12);    // +pi stays +pi
  EXPECT_NEAR(mpc::wrapAngle(-kPi), kPi, 1e-12);   // -pi maps to +pi: (-pi, pi]
  EXPECT_NEAR(mpc::wrapAngle(3.0 * kPi), kPi, 1e-12);
  EXPECT_NEAR(mpc::wrapAngle(kPi + 0.04), -kPi + 0.04, 1e-12);
  EXPECT_NEAR(mpc::wrapAngle(-kPi - 0.04), kPi - 0.04, 1e-12);
}

// ------------------------------------------------------------- kinematics ---

TEST(Kinematics, ExactStraightLineAlongX) {
  State x;
  x << 0.0, 0.0, 0.0, 1.0, 0.0;  // px, py, theta, v, omega
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, 0.05);
  EXPECT_NEAR(y[mpc::kPx], 0.05, 1e-12);  // v * dt = 1.0 * 0.05
  EXPECT_NEAR(y[mpc::kPy], 0.0, 1e-12);
  EXPECT_NEAR(y[mpc::kTheta], 0.0, 1e-12);
  EXPECT_NEAR(y[mpc::kV], 1.0, 1e-12);
}

TEST(Kinematics, ExactStraightLineAlongY) {
  State x;
  x << 0.0, 0.0, kPi / 2.0, 1.0, 0.0;  // heading +y
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, 0.05);
  EXPECT_NEAR(y[mpc::kPx], 0.0, 1e-12);
  EXPECT_NEAR(y[mpc::kPy], 0.05, 1e-12);
}

TEST(Kinematics, PureRotationInPlace) {
  State x;
  x << 1.0, 2.0, 0.0, 0.0, 1.0;  // v = 0, omega = 1 rad/s
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, 0.05);
  EXPECT_NEAR(y[mpc::kPx], 1.0, 1e-12);  // no translation without v
  EXPECT_NEAR(y[mpc::kPy], 2.0, 1e-12);
  EXPECT_NEAR(y[mpc::kTheta], 0.05, 1e-12);  // omega * dt
}

TEST(Kinematics, ExactQuarterCircle) {
  // v = omega = 1: turning radius R = v/omega = 1 m. After dt = pi/2 the
  // AGV has swept a quarter circle: px = R*sin(pi/2) = 1, py = R*(1-cos(pi/2)) = 1.
  State x;
  x << 0.0, 0.0, 0.0, 1.0, 1.0;
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, kPi / 2.0);
  EXPECT_NEAR(y[mpc::kPx], 1.0, 1e-12);
  EXPECT_NEAR(y[mpc::kPy], 1.0, 1e-12);
  EXPECT_NEAR(y[mpc::kTheta], kPi / 2.0, 1e-12);
}

TEST(Kinematics, ExactArcMatchesFineEuler) {
  State x;
  x << 0.0, 0.0, 0.3, 0.8, 0.7;  // on a curve: v and omega both nonzero
  const Control u(0.0, 0.0);
  const State exact = mpc::stepExact(x, u, 0.05);
  const State reference = fineEulerReference(x, u, 0.05);
  // Exact arc integration is the closed-form integral, so it must agree with
  // the fine-grained reference to well under a micrometre-scale tolerance.
  EXPECT_LT(positionError(exact, reference), 1e-5);
  EXPECT_NEAR(exact[mpc::kTheta], reference[mpc::kTheta], 1e-9);
}

TEST(Kinematics, EulerOneStepErrorExceedsExactOnCurve) {
  State x;
  x << 0.0, 0.0, 0.3, 0.8, 0.7;
  const Control u(0.0, 0.0);
  const State reference = fineEulerReference(x, u, 0.05);
  const double exact_err = positionError(mpc::stepExact(x, u, 0.05), reference);
  const double euler_err = positionError(mpc::stepEuler(x, u, 0.05), reference);
  // One Euler step freezes the heading at theta0, missing the arc curvature:
  // expected error ~ v*omega*dt^2/2 = 0.8*0.7*0.05^2/2 = 7e-4 m.
  EXPECT_GT(euler_err, 1e-4);
  EXPECT_GT(euler_err, 10.0 * exact_err);
}

TEST(Kinematics, VelocityAndYawRateUpdate) {
  State x;
  x << 0.0, 0.0, 0.0, 0.5, 0.2;
  const Control u(0.8, -1.0);  // a = 0.8 m/s^2, alpha = -1 rad/s^2
  for (const State& y :
       {mpc::stepEuler(x, u, 0.05), mpc::stepExact(x, u, 0.05)}) {
    EXPECT_NEAR(y[mpc::kV], 0.5 + 0.8 * 0.05, 1e-12);
    EXPECT_NEAR(y[mpc::kOmega], 0.2 - 1.0 * 0.05, 1e-12);
  }
}

TEST(Kinematics, HeadingWrapsAcrossPi) {
  State x;
  x << 0.0, 0.0, kPi - 0.01, 0.0, 1.0;  // just below +pi, rotating CCW
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, 0.05);  // raw heading pi + 0.04
  EXPECT_NEAR(y[mpc::kTheta], -kPi + 0.04, 1e-12);
  const State z = mpc::stepEuler(x, u, 0.05);
  EXPECT_NEAR(z[mpc::kTheta], -kPi + 0.04, 1e-12);
}

TEST(Kinematics, SmallOmegaBranchStaysFiniteAndStraight) {
  State x;
  x << 0.0, 0.0, 0.0, 1.0, 1e-9;  // omega below the straight-line threshold
  const Control u(0.0, 0.0);
  const State y = mpc::stepExact(x, u, 0.05);
  EXPECT_TRUE(std::isfinite(y[mpc::kPx]));
  EXPECT_TRUE(std::isfinite(y[mpc::kPy]));
  // True arc displacement differs from straight-line by ~v*omega*dt^2/2 = 1e-12 m.
  EXPECT_NEAR(y[mpc::kPx], 0.05, 1e-9);
  EXPECT_NEAR(y[mpc::kPy], 0.0, 1e-9);
}
