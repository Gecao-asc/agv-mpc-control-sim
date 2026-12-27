// D14 acceptance tests: Exp.2 sweep variants, corridor gate clearances,
// and gate lateral-error metric. Save as tests/test_exp2.cpp.
// Interfaces per 17-1_D14_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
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

}  // namespace

TEST(Exp2Variants, GridPlusCorridorVariant) {
  const std::vector<mpc::SweepVariant> variants = mpc::exp2Variants();
  ASSERT_EQ(variants.size(), 10u);
  std::set<std::string> names;
  int corridor_count = 0;
  bool has_default = false;
  for (const mpc::SweepVariant& variant : variants) {
    names.insert(variant.name);
    if (variant.corridor) {
      ++corridor_count;
      EXPECT_EQ(variant.horizon_N, 20);
      EXPECT_NEAR(variant.lateral_weight, 10.0, 1e-12);
    }
    if (variant.horizon_N == 20 && variant.lateral_weight == 10.0 &&
        !variant.corridor) {
      has_default = true;
    }
  }
  EXPECT_EQ(names.size(), 10u);
  EXPECT_EQ(corridor_count, 1);
  EXPECT_TRUE(has_default);
}

TEST(Exp2Variants, MakeSettingsAppliesVariant) {
  mpc::SweepVariant variant;
  variant.name = "n30_q40";
  variant.horizon_N = 30;
  variant.lateral_weight = 40.0;
  variant.corridor = true;
  const mpc::MpcControllerSettings settings =
      mpc::makeVariantSettings(variant);
  EXPECT_EQ(settings.cfg.horizon_N, 30);
  EXPECT_EQ(settings.cfg.control_M, 5);
  EXPECT_NEAR(settings.weights.Q(mpc::kPy, mpc::kPy), 40.0, 1e-12);
  EXPECT_TRUE(settings.enable_corridor);
}

TEST(Exp2Variants, MakeSettingsRejectsInvalidVariant) {
  mpc::SweepVariant variant;
  variant.horizon_N = 4;  // shorter than control_M = 5
  EXPECT_THROW(mpc::makeVariantSettings(variant), std::invalid_argument);
  variant.horizon_N = 20;
  variant.lateral_weight = 0.0;
  EXPECT_THROW(mpc::makeVariantSettings(variant), std::invalid_argument);
  variant.lateral_weight = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(mpc::makeVariantSettings(variant), std::invalid_argument);
}

TEST(Exp2Corridor, GateClearancesWideOutsideNarrowInside) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  const std::vector<double> clearances = mpc::gateClearances(ref, cfg);
  ASSERT_EQ(clearances.size(), ref.points.size());
  // clearance = halfwidth + robot_radius + corridor_margin
  // wide: 0.35 + 0.25 + 0.05 = 0.65; gate: 0.08 + 0.25 + 0.05 = 0.38.
  EXPECT_NEAR(clearances.front(), 0.65, 1e-12);
  EXPECT_NEAR(clearances.back(), 0.65, 1e-12);
  bool saw_gate = false;
  for (std::size_t i = 0; i < ref.points.size(); ++i) {
    if (ref.points[i].s >= 4.0 && ref.points[i].s <= 6.0) {
      EXPECT_NEAR(clearances[i], 0.38, 1e-12);
      saw_gate = true;
    }
  }
  EXPECT_TRUE(saw_gate);
}

TEST(Exp2Corridor, GateMetricReadsSamplesInWindow) {
  mpc::EpisodeResult result;
  mpc::EpisodeSample a;
  a.s = 3.0;
  a.lateral_error = 0.30;
  mpc::EpisodeSample b;
  b.s = 5.0;
  b.lateral_error = -0.07;
  mpc::EpisodeSample c;
  c.s = 5.5;
  c.lateral_error = 0.04;
  result.samples = {a, b, c};
  EXPECT_NEAR(mpc::maxAbsLateralInGate(result, 4.0, 6.0), 0.07, 1e-12);
  EXPECT_NEAR(mpc::maxAbsLateralInGate(result, 8.0, 9.0), -1.0, 1e-12);
  EXPECT_THROW(mpc::maxAbsLateralInGate(result, 6.0, 4.0),
               std::invalid_argument);
}

TEST(Exp2Variants, ShortHorizonAndCorridorControllersRun) {
  const mpc::ReferencePath ref = straightReference();
  mpc::EpisodeSettings episode;
  episode.max_steps = 5;
  mpc::State x0;
  x0 << 0.0, 0.1, 0.0, 0.6, 0.0;

  mpc::SweepVariant short_horizon;
  short_horizon.name = "n10_q10";
  short_horizon.horizon_N = 10;
  short_horizon.lateral_weight = 10.0;
  mpc::MpcTrackingController controller_a(
      mpc::makeVariantSettings(short_horizon));
  const mpc::EpisodeResult result_a =
      mpc::runEpisode(controller_a, ref, x0, episode);
  EXPECT_EQ(result_a.steps, 5);
  EXPECT_TRUE(result_a.failure_reason.empty());

  mpc::ReferencePath corridor_ref = ref;
  mpc::applyCorridor(corridor_ref, mpc::gateClearances(ref, episode.cfg),
                     episode.cfg);
  mpc::SweepVariant corridor;
  corridor.name = "n20_q10_corridor";
  corridor.corridor = true;
  mpc::MpcTrackingController controller_b(
      mpc::makeVariantSettings(corridor));
  const mpc::EpisodeResult result_b =
      mpc::runEpisode(controller_b, corridor_ref, x0, episode);
  EXPECT_EQ(result_b.steps, 5);
  EXPECT_TRUE(result_b.failure_reason.empty());
}

TEST(Exp2Corridor, GateClearancesNarrowGateParameter) {
  const mpc::ReferencePath ref = straightReference();
  const mpc::MpcConfig cfg;
  const std::vector<double> clearances =
      mpc::gateClearances(ref, cfg, 4.0, 6.0, 0.015);
  ASSERT_EQ(clearances.size(), ref.points.size());
  EXPECT_NEAR(clearances.front(), 0.65, 1e-12);
  bool saw_gate = false;
  for (std::size_t i = 0; i < ref.points.size(); ++i) {
    if (ref.points[i].s >= 4.0 && ref.points[i].s <= 6.0) {
      EXPECT_NEAR(clearances[i], 0.315, 1e-12);
      saw_gate = true;
    }
  }
  EXPECT_TRUE(saw_gate);
  EXPECT_THROW(mpc::gateClearances(ref, cfg, 4.0, 6.0, 0.0),
               std::invalid_argument);
}
