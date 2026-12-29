// D17 acceptance tests: Exp.6 trigger variants.
// Save as tests/test_exp6.cpp. Interfaces per 20-1_D17_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/config.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"
#include "mpc/trigger_policy.hpp"
#include "mpc/types.hpp"

namespace {

const mpc::TriggerVariant& findVariant(
    const std::vector<mpc::TriggerVariant>& variants,
    const std::string& name) {
  for (const mpc::TriggerVariant& variant : variants) {
    if (variant.name == name) {
      return variant;
    }
  }
  throw std::runtime_error("variant not found: " + name);
}

}  // namespace

TEST(Exp6Variants, SevenVariantsUniqueNames) {
  const std::vector<mpc::TriggerVariant> variants =
      mpc::exp6Variants();
  ASSERT_EQ(variants.size(), 7u);
  std::set<std::string> names;
  for (const mpc::TriggerVariant& variant : variants) {
    names.insert(variant.name);
    EXPECT_EQ(variant.max_interval, 10);
  }
  EXPECT_EQ(names.size(), 7u);
}

TEST(Exp6Variants, PeriodicBaselineAndThresholds) {
  const std::vector<mpc::TriggerVariant> variants =
      mpc::exp6Variants();
  EXPECT_EQ(findVariant(variants, "periodic").mode,
            mpc::TriggerMode::kPeriodic);
  EXPECT_EQ(findVariant(variants, "static_0p05").mode,
            mpc::TriggerMode::kStatic);
  EXPECT_NEAR(findVariant(variants, "static_0p02").static_threshold,
              0.02, 1e-12);
  EXPECT_NEAR(findVariant(variants, "static_0p10").static_threshold,
              0.10, 1e-12);
  EXPECT_EQ(findVariant(variants, "dynamic_0p50").mode,
            mpc::TriggerMode::kDynamic);
  EXPECT_NEAR(findVariant(variants, "dynamic_1p00").sigma, 1.0,
              1e-12);
}

TEST(Exp6Variants, MakeSettingsAppliesVariant) {
  const std::vector<mpc::TriggerVariant> variants =
      mpc::exp6Variants();
  const mpc::MpcControllerSettings settings =
      mpc::makeTriggerControllerSettings(
          findVariant(variants, "dynamic_0p25"));
  EXPECT_FALSE(settings.enable_corridor);
  EXPECT_EQ(settings.trigger.mode, mpc::TriggerMode::kDynamic);
  EXPECT_NEAR(settings.trigger.sigma, 0.25, 1e-12);
  EXPECT_EQ(settings.trigger.max_interval, 10);
}

TEST(Exp6Variants, MakeSettingsRejectsInvalidVariant) {
  mpc::TriggerVariant bad;
  bad.name = "bad";
  bad.static_threshold = -0.1;
  EXPECT_THROW(mpc::makeTriggerControllerSettings(bad),
               std::invalid_argument);
  bad.static_threshold = 0.05;
  bad.max_interval = 0;
  EXPECT_THROW(mpc::makeTriggerControllerSettings(bad),
               std::invalid_argument);
}

TEST(Exp6Variants, TriggeredControllerSkipsSolves) {
  const std::vector<mpc::TriggerVariant> variants =
      mpc::exp6Variants();
  const mpc::MpcConfig cfg;
  const mpc::ReferencePath ref = mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {12.0, 0.0}}, cfg);
  mpc::EpisodeSettings episode;
  episode.max_steps = 100;
  mpc::State x0;
  x0 << 0.0, 0.1, 0.0, 0.6, 0.0;

  mpc::MpcTrackingController periodic(
      mpc::makeTriggerControllerSettings(
          findVariant(variants, "periodic")));
  int periodic_solves = 0;
  const mpc::EpisodeResult periodic_result = mpc::runEpisode(
      periodic, ref, x0, episode,
      [&](int, const mpc::State&, const mpc::Control&) {
        if (periodic.lastOutput().resolved) {
          periodic_solves += 1;
        }
      });
  EXPECT_TRUE(periodic_result.failure_reason.empty());
  EXPECT_EQ(periodic_solves, 100);

  mpc::MpcTrackingController triggered(
      mpc::makeTriggerControllerSettings(
          findVariant(variants, "static_0p10")));
  int triggered_solves = 0;
  const mpc::EpisodeResult triggered_result = mpc::runEpisode(
      triggered, ref, x0, episode,
      [&](int, const mpc::State&, const mpc::Control&) {
        if (triggered.lastOutput().resolved) {
          triggered_solves += 1;
        }
      });
  EXPECT_TRUE(triggered_result.failure_reason.empty());
  EXPECT_LT(triggered_solves, periodic_solves);
  EXPECT_TRUE(std::isfinite(triggered_result.lateral_rms));
}
