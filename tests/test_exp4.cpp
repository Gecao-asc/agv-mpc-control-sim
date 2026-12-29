// D18 acceptance tests: Exp.4 pose-error replay.
// Save as tests/test_exp4.cpp. Interfaces per 21-1_D18_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mpc/experiment.hpp"
#include "mpc/types.hpp"

TEST(PoseErrors, DeterministicPerSeed) {
  const std::vector<mpc::PoseError> a =
      mpc::generatePoseErrors(500, 3, false);
  const std::vector<mpc::PoseError> b =
      mpc::generatePoseErrors(500, 3, false);
  const std::vector<mpc::PoseError> c =
      mpc::generatePoseErrors(500, 4, false);
  ASSERT_EQ(a.size(), 500u);
  EXPECT_DOUBLE_EQ(a[10].dx, b[10].dx);
  EXPECT_DOUBLE_EQ(a[10].dy, b[10].dy);
  EXPECT_NE(a[10].dx, c[10].dx);
}

TEST(PoseErrors, MagnitudeMatchesMclScale) {
  double sum_sq = 0.0;
  int count = 0;
  for (int seed = 0; seed < 20; ++seed) {
    for (const mpc::PoseError& e :
         mpc::generatePoseErrors(500, seed, false)) {
      sum_sq += e.dx * e.dx + e.dy * e.dy;
      count += 1;
      EXPECT_TRUE(std::isfinite(e.dx));
      EXPECT_TRUE(std::isfinite(e.dtheta));
    }
  }
  const double rms = std::sqrt(sum_sq / count);
  // sigma 0.05 per axis -> position RMS about 0.071 m.
  EXPECT_GT(rms, 0.05);
  EXPECT_LT(rms, 0.10);
}

TEST(PoseErrors, KidnappedOffsetDecaysFromStep200) {
  const std::vector<mpc::PoseError> plain =
      mpc::generatePoseErrors(500, 0, false);
  const std::vector<mpc::PoseError> kidnapped =
      mpc::generatePoseErrors(500, 0, true);
  EXPECT_NEAR(kidnapped[199].dy, plain[199].dy, 1e-12);
  EXPECT_NEAR(kidnapped[200].dy - plain[200].dy, 0.5, 1e-9);
  EXPECT_NEAR(kidnapped[220].dy - plain[220].dy,
              0.5 * std::exp(-1.0), 1e-9);
  EXPECT_LT(kidnapped[400].dy - plain[400].dy, 0.01);
}

TEST(PoseErrors, RejectsNonPositiveSteps) {
  EXPECT_THROW(mpc::generatePoseErrors(0, 0, false),
               std::invalid_argument);
  EXPECT_THROW(mpc::generatePoseErrors(-5, 0, false),
               std::invalid_argument);
}

TEST(PoseErrors, ApplyShiftsPoseAndWrapsHeading) {
  mpc::State x;
  x << 1.0, 2.0, 3.10, 0.6, 0.1;
  mpc::PoseError error;
  error.dx = 0.05;
  error.dy = -0.03;
  error.dtheta = 0.10;
  const mpc::State y = mpc::applyPoseError(x, error);
  EXPECT_NEAR(y[mpc::kPx], 1.05, 1e-12);
  EXPECT_NEAR(y[mpc::kPy], 1.97, 1e-12);
  EXPECT_NEAR(y[mpc::kTheta], 3.20 - 2.0 * 3.141592653589793,
              1e-9);
  EXPECT_NEAR(y[mpc::kV], 0.6, 1e-12);
}
