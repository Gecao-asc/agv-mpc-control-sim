// D15 acceptance tests: timing statistics and solver-backend switch.
// Save as tests/test_exp5.cpp. Interfaces per 18-1_D15_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/qp_solver.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

TEST(TimingStats, NearestRankPercentilesHandComputed) {
  std::vector<double> samples;
  for (int i = 100; i >= 1; --i) {
    samples.push_back(static_cast<double>(i));  // unsorted on purpose
  }
  const mpc::TimingStats stats = mpc::summarizeTimings(samples);
  EXPECT_EQ(stats.count, 100);
  EXPECT_NEAR(stats.mean_ms, 50.5, 1e-12);
  EXPECT_NEAR(stats.p50_ms, 50.0, 1e-12);
  EXPECT_NEAR(stats.p95_ms, 95.0, 1e-12);
  EXPECT_NEAR(stats.p99_ms, 99.0, 1e-12);
  EXPECT_NEAR(stats.max_ms, 100.0, 1e-12);
  EXPECT_EQ(stats.deadline_misses, 50);  // values 51..100 exceed 50 ms
}

TEST(TimingStats, SingleSampleAndCustomDeadline) {
  const mpc::TimingStats stats = mpc::summarizeTimings({0.4}, 1.0);
  EXPECT_EQ(stats.count, 1);
  EXPECT_NEAR(stats.mean_ms, 0.4, 1e-12);
  EXPECT_NEAR(stats.p50_ms, 0.4, 1e-12);
  EXPECT_NEAR(stats.p99_ms, 0.4, 1e-12);
  EXPECT_NEAR(stats.max_ms, 0.4, 1e-12);
  EXPECT_EQ(stats.deadline_misses, 0);
}

TEST(TimingStats, RejectsInvalidInput) {
  EXPECT_THROW(mpc::summarizeTimings({}), std::invalid_argument);
  EXPECT_THROW(mpc::summarizeTimings({-0.1}), std::invalid_argument);
  EXPECT_THROW(
      mpc::summarizeTimings(
          {std::numeric_limits<double>::quiet_NaN()}),
      std::invalid_argument);
  EXPECT_THROW(mpc::summarizeTimings({0.1}, 0.0),
               std::invalid_argument);
}

TEST(SolverBackend, ProjectedGradientControllerRuns) {
  const mpc::MpcConfig cfg;
  const mpc::ReferencePath ref = mpc::buildReference(
      std::vector<mpc::PathPoint>{{0.0, 0.0}, {12.0, 0.0}}, cfg);
  mpc::EpisodeSettings episode;
  episode.max_steps = 5;
  mpc::State x0;
  x0 << 0.0, 0.1, 0.0, 0.6, 0.0;

  mpc::MpcControllerSettings settings;
  EXPECT_EQ(settings.solver.backend, mpc::QpBackend::kOsqp);
  settings.enable_corridor = false;
  settings.solver.backend = mpc::QpBackend::kProjectedGradient;
  mpc::MpcTrackingController controller(settings);
  const mpc::EpisodeResult result =
      mpc::runEpisode(controller, ref, x0, episode);
  EXPECT_EQ(result.steps, 5);
  EXPECT_TRUE(result.failure_reason.empty());
  EXPECT_TRUE(std::isfinite(result.lateral_rms));
}
