// D3 acceptance tests: reference trajectory (arc-length resample,
// curvature speed profile, nearest-point projection, corridor bounds).
// Save as tests/test_reference.cpp. Written against the interfaces in
// 6-1_D3_Guide.md sections 4-5; all expected values are hand-computable.
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

const double kPi = 3.14159265358979323846;

std::vector<mpc::PathPoint> straight(double length) {
  return {{0.0, 0.0}, {length, 0.0}};
}

// Points on a circle of radius R, counter-clockwise from angle 0.
std::vector<mpc::PathPoint> circleArc(double radius, double sweepDeg) {
  std::vector<mpc::PathPoint> pts;
  const double step = 2.0 * kPi / 180.0;  // 2 degrees
  const double sweep = sweepDeg * kPi / 180.0;
  for (double a = 0.0; a <= sweep; a += step) {
    pts.push_back({radius * std::cos(a), radius * std::sin(a)});
  }
  return pts;
}

}  // namespace

TEST(LoadPathCsv, ReadsPointsWithHeader) {
  const auto tmp = std::filesystem::temp_directory_path() / "mpc_d3_path.csv";
  {
    std::ofstream out(tmp);
    out << "x,y\n0,0\n1.5,0\n1.5,2\n";
  }
  const auto pts = mpc::loadPathCsv(tmp.string());
  ASSERT_EQ(pts.size(), 3u);
  EXPECT_NEAR(pts[1].x, 1.5, 1e-9);
  EXPECT_NEAR(pts[2].y, 2.0, 1e-9);
  std::filesystem::remove(tmp);
}

TEST(LoadPathCsv, ThrowsOnMissingFile) {
  EXPECT_THROW(mpc::loadPathCsv("no_such_file_d3.csv"), std::runtime_error);
}

TEST(PathLength, SumsSegmentLengths) {
  // (0,0)->(3,4) is 5; (3,4)->(3,10) is 6; total 11.
  const std::vector<mpc::PathPoint> pts{{0, 0}, {3, 4}, {3, 10}};
  EXPECT_NEAR(mpc::pathLength(pts), 11.0, 1e-9);
}

TEST(Resample, StraightLineSpacing) {
  const mpc::MpcConfig cfg;  // ds_ref = 0.05
  const auto ref = mpc::buildReference(straight(1.0), cfg);
  ASSERT_EQ(ref.points.size(), 21u);  // 0, 0.05, ..., 1.0
  EXPECT_NEAR(ref.length, 1.0, 1e-9);
  EXPECT_NEAR(ref.points[10].s, 0.5, 1e-9);
  EXPECT_NEAR(ref.points[10].x, 0.5, 1e-9);
  EXPECT_NEAR(ref.points[10].y, 0.0, 1e-9);
  EXPECT_NEAR(ref.points[10].theta, 0.0, 1e-9);
}

TEST(Resample, KeepsExactEndpoint) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(1.03), cfg);
  EXPECT_NEAR(ref.points.back().s, 1.03, 1e-9);
  EXPECT_NEAR(ref.points.back().x, 1.03, 1e-9);
  // 21 full steps of 0.05 cover 1.00; endpoint is one extra point.
  EXPECT_EQ(ref.points.size(), 22u);
}

TEST(Resample, LShapeHeadings) {
  const mpc::MpcConfig cfg;
  const std::vector<mpc::PathPoint> pts{{0, 0}, {1, 0}, {1, 1}};
  const auto ref = mpc::buildReference(pts, cfg);
  EXPECT_NEAR(ref.points[10].theta, 0.0, 1e-9);         // s=0.5, first leg
  EXPECT_NEAR(ref.points.back().theta, kPi / 2, 1e-9);  // second leg
}

TEST(Curvature, StraightIsZero) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(2.0), cfg);
  for (const auto& p : ref.points) EXPECT_NEAR(p.kappa, 0.0, 1e-9);
}

TEST(Curvature, CircleGivesInverseRadius) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(circleArc(2.0, 180.0), cfg);
  const auto& mid = ref.points[ref.points.size() / 2];
  EXPECT_NEAR(mid.kappa, 0.5, 0.03);  // 1/R, positive = left turn (CCW)
  for (std::size_t i = 5; i + 5 < ref.points.size(); ++i) {
    EXPECT_GE(ref.points[i].kappa, 0.44);
    EXPECT_LE(ref.points[i].kappa, 0.56);
  }
}

TEST(SpeedLimit, CurvatureCapFormula) {
  const mpc::MpcConfig cfg;  // v_max=1.0, a_lat_max=0.5
  EXPECT_NEAR(mpc::speedLimit(0.0, cfg), 1.0, 1e-9);
  EXPECT_NEAR(mpc::speedLimit(2.0, cfg), 0.5, 1e-9);   // sqrt(0.5/2)
  EXPECT_NEAR(mpc::speedLimit(-2.0, cfg), 0.5, 1e-9);  // sign independent
  EXPECT_NEAR(mpc::speedLimit(0.1, cfg), 1.0, 1e-9);   // capped by v_max
}

TEST(Profile, StraightLineTrapezoid) {
  const mpc::MpcConfig cfg;  // a_max=0.8
  const auto ref = mpc::buildReference(straight(10.0), cfg);
  EXPECT_NEAR(ref.points.front().v_ref, 0.0, 1e-9);
  EXPECT_NEAR(ref.points.back().v_ref, 0.0, 1e-9);
  const auto mid = mpc::pointAt(ref, 5.0);
  EXPECT_NEAR(mid.v_ref, 1.0, 1e-9);  // cruise at v_max
  // v reaches 1.0 at s = v^2/(2a) = 0.625; at s=0.6 still below.
  EXPECT_LT(mpc::pointAt(ref, 0.6).v_ref, 1.0);
  EXPECT_NEAR(mpc::pointAt(ref, 0.65).v_ref, 1.0, 1e-9);
}

TEST(Profile, RespectsAccelLimitEverywhere) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(circleArc(1.0, 270.0), cfg);
  for (std::size_t i = 1; i < ref.points.size(); ++i) {
    const double ds = ref.points[i].s - ref.points[i - 1].s;
    const double dv2 = std::fabs(ref.points[i].v_ref * ref.points[i].v_ref -
                                 ref.points[i - 1].v_ref * ref.points[i - 1].v_ref);
    EXPECT_LE(dv2, 2.0 * cfg.a_max * ds + 1e-9);
  }
}

TEST(Profile, CircleCappedByCurvature) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(circleArc(1.0, 270.0), cfg);
  const auto& mid = ref.points[ref.points.size() / 2];
  EXPECT_NEAR(mid.v_ref, std::sqrt(0.5), 0.03);          // sqrt(a_lat/kappa)
  EXPECT_NEAR(mid.omega_ref, mid.v_ref * mid.kappa, 1e-9);
}

TEST(PointAt, InterpolatesAndClamps) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(2.0), cfg);
  EXPECT_NEAR(mpc::pointAt(ref, 0.025).x, 0.025, 1e-9);
  EXPECT_NEAR(mpc::pointAt(ref, 99.0).x, 2.0, 1e-9);   // clamped to end
  EXPECT_NEAR(mpc::pointAt(ref, -1.0).x, 0.0, 1e-9);   // clamped to start
}

TEST(Project, LeftSideGivesPositiveEy) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(4.0), cfg);
  const auto pr = mpc::project(ref, 1.0, 0.3, 0.0);
  EXPECT_NEAR(pr.s, 1.0, 1e-9);
  EXPECT_NEAR(pr.ey, 0.3, 1e-9);  // left of path direction = positive
  EXPECT_NEAR(pr.dist, 0.3, 1e-9);
  EXPECT_NEAR(pr.e_theta, 0.0, 1e-9);
}

TEST(Project, RightSideGivesNegativeEy) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(4.0), cfg);
  const auto pr = mpc::project(ref, 2.0, -0.2, 0.1);
  EXPECT_NEAR(pr.ey, -0.2, 1e-9);
  EXPECT_NEAR(pr.e_theta, 0.1, 1e-9);
}

TEST(Project, HeadingErrorWrapsAcrossPi) {
  const mpc::MpcConfig cfg;
  // Path heading is -pi+0.1 (pointing in -x, slightly -y).
  const double h = -kPi + 0.1;
  const std::vector<mpc::PathPoint> pts{{0, 0}, {std::cos(h), std::sin(h)}};
  const auto ref = mpc::buildReference(pts, cfg);
  const auto pr = mpc::project(ref, 0.0, 0.0, kPi - 0.1);
  // (pi-0.1) - (-pi+0.1) = 2pi-0.2, wrapped to -0.2 (not +6.08).
  EXPECT_NEAR(pr.e_theta, -0.2, 1e-9);
}

TEST(Project, BeyondEndClampsToLength) {
  const mpc::MpcConfig cfg;
  const auto ref = mpc::buildReference(straight(2.0), cfg);
  const auto pr = mpc::project(ref, 3.0, 0.0, 0.0);
  EXPECT_NEAR(pr.s, 2.0, 1e-9);
  EXPECT_NEAR(pr.dist, 1.0, 1e-9);
}

TEST(Corridor, BoundsFormulaAndFloor) {
  const mpc::MpcConfig cfg;  // radius 0.25, margin 0.05, floor 0.02
  const auto b = mpc::corridorBounds({1.0, 0.4, 0.28}, cfg);
  ASSERT_EQ(b.size(), 3u);
  EXPECT_NEAR(b[0], 0.7, 1e-9);
  EXPECT_NEAR(b[1], 0.1, 1e-9);
  EXPECT_NEAR(b[2], 0.02, 1e-9);  // 0.28-0.30 < 0, floored
}

TEST(Corridor, ApplySizeMismatchThrows) {
  const mpc::MpcConfig cfg;
  auto ref = mpc::buildReference(straight(1.0), cfg);
  EXPECT_THROW(mpc::applyCorridor(ref, {1.0, 1.0}, cfg),
               std::invalid_argument);
  const std::vector<double> cl(ref.points.size(), 1.0);
  mpc::applyCorridor(ref, cl, cfg);
  EXPECT_NEAR(ref.points[0].corridor, 0.7, 1e-9);
}

TEST(BuildReference, RejectsSinglePoint) {
  const mpc::MpcConfig cfg;
  EXPECT_THROW(mpc::buildReference({{0, 0}}, cfg), std::invalid_argument);
}

TEST(Config, NewFieldsValidated) {
  mpc::MpcConfig cfg;
  EXPECT_TRUE(mpc::validateConfig(cfg));
  cfg.ds_ref = 0.0;
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg = mpc::MpcConfig{};
  cfg.a_lat_max = -1.0;
  EXPECT_FALSE(mpc::validateConfig(cfg));
  cfg = mpc::MpcConfig{};
  cfg.corridor_min = 0.0;
  EXPECT_FALSE(mpc::validateConfig(cfg));
}
