// D16 acceptance tests: Exp.3 robustness variants.
// Save as tests/test_exp3.cpp. Interfaces per 19-1_D16_Guide.md sec. 4.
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
#include "mpc/types.hpp"

namespace {

const mpc::RobustnessVariant& findVariant(
    const std::vector<mpc::RobustnessVariant>& variants,
    const std::string& name) {
  for (const mpc::RobustnessVariant& variant : variants) {
    if (variant.name == name) {
      return variant;
    }
  }
  throw std::runtime_error("variant not found: " + name);
}

}  // namespace

TEST(Exp3Variants, EightVariantsUniqueNames) {
  const std::vector<mpc::RobustnessVariant> variants =
      mpc::exp3Variants();
  ASSERT_EQ(variants.size(), 8u);
  std::set<std::string> names;
  for (const mpc::RobustnessVariant& variant : variants) {
    names.insert(variant.name);
  }
  EXPECT_EQ(names.size(), 8u);
}

TEST(Exp3Variants, NominalPlantMatchesDefaults) {
  const std::vector<mpc::RobustnessVariant> variants =
      mpc::exp3Variants();
  const mpc::RobustnessVariant& nominal =
      findVariant(variants, "mpc_nominal");
  EXPECT_EQ(nominal.kind, mpc::ControllerKind::kMpc);
  EXPECT_NEAR(nominal.plant.tau, 0.08, 1e-12);
  EXPECT_NEAR(nominal.plant.gain, 1.0, 1e-12);
  EXPECT_NEAR(nominal.plant.lateral_drift, 0.0, 1e-12);
  EXPECT_TRUE(nominal.delay_compensation);
}

TEST(Exp3Variants, TauMismatchDelayPair) {
  const std::vector<mpc::RobustnessVariant> variants =
      mpc::exp3Variants();
  const mpc::RobustnessVariant& on =
      findVariant(variants, "mpc_tau_delay_on");
  const mpc::RobustnessVariant& off =
      findVariant(variants, "mpc_tau_delay_off");
  EXPECT_NEAR(on.plant.tau, 0.15, 1e-12);
  EXPECT_NEAR(off.plant.tau, 0.15, 1e-12);
  EXPECT_TRUE(on.delay_compensation);
  EXPECT_FALSE(off.delay_compensation);
}

TEST(Exp3Variants, CombinedPlantAndControllerKinds) {
  const std::vector<mpc::RobustnessVariant> variants =
      mpc::exp3Variants();
  const mpc::RobustnessVariant& combined =
      findVariant(variants, "mpc_combined");
  EXPECT_NEAR(combined.plant.tau, 0.15, 1e-12);
  EXPECT_NEAR(combined.plant.gain, 0.7, 1e-12);
  EXPECT_NEAR(combined.plant.lateral_drift, 0.05, 1e-12);
  EXPECT_EQ(findVariant(variants, "pp_combined").kind,
            mpc::ControllerKind::kPurePursuit);
  EXPECT_EQ(findVariant(variants, "pid_combined").kind,
            mpc::ControllerKind::kPid);
}

TEST(Exp3Variants, ControllerSettingsAndMismatchRun) {
  const std::vector<mpc::RobustnessVariant> variants =
      mpc::exp3Variants();
  const mpc::RobustnessVariant& off =
      findVariant(variants, "mpc_tau_delay_off");
  const mpc::MpcControllerSettings settings =
      mpc::makeRobustnessControllerSettings(off);
  EXPECT_FALSE(settings.enable_corridor);
  EXPECT_FALSE(settings.delay_compensation);

  const mpc::MpcConfig cfg;
  const mpc::ReferencePath ref = mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {12.0, 0.0}}, cfg);
  mpc::EpisodeSettings episode;
  episode.max_steps = 20;
  episode.plant = findVariant(variants, "mpc_combined").plant;
  mpc::State x0;
  x0 << 0.0, 0.1, 0.0, 0.6, 0.0;
  mpc::MpcTrackingController controller(
      mpc::makeRobustnessControllerSettings(
          findVariant(variants, "mpc_combined")));
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, episode);
  EXPECT_EQ(result.steps, 20);
  EXPECT_TRUE(result.failure_reason.empty());
  EXPECT_TRUE(std::isfinite(result.lateral_rms));
}
