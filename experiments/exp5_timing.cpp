// Exp.5: steady-state step timing by solver variant (default,
// cold start, no polishing, projected-gradient backend),
// 4 variants x 20 paired seeds, summary CSV only.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/qp_solver.hpp"
#include "mpc/reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace mpc;

namespace {

struct TimingVariant {
  std::string name;
  MpcControllerSettings settings;
};

std::vector<TimingVariant> timingVariants() {
  MpcControllerSettings base;
  base.enable_corridor = false;  // same protocol as Exp.1

  MpcControllerSettings cold = base;
  cold.solver.warm_start = false;

  MpcControllerSettings no_polish = base;
  no_polish.solver.polish = false;

  MpcControllerSettings pg = base;
  pg.solver.backend = QpBackend::kProjectedGradient;

  return {{"osqp_warm_polish", base},
          {"osqp_cold", cold},
          {"osqp_no_polish", no_polish},
          {"projected_gradient", pg}};
}

}  // namespace

int main() {
  const MpcConfig cfg;
  const ReferencePath ref =
      buildReference(loadPathCsv("data/reference_path.csv"), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);
  const EpisodeSettings episode;
  const std::vector<TimingVariant> variants = timingVariants();

  std::ofstream summary("results/exp5_summary.csv");
  if (!summary) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  summary << std::fixed << std::setprecision(10);
  summary << "variant,cycles,prepare_mean_ms,prepare_p95_ms,"
             "prepare_max_ms,feedback_mean_ms,feedback_p95_ms,"
             "feedback_max_ms,total_mean_ms,total_p50_ms,"
             "total_p95_ms,total_p99_ms,total_max_ms,"
             "deadline_misses,resolved_cycles,fallback_cycles,"
             "primal_violation_max,dual_residual_max,"
             "lateral_rms_mean,success_count,wall_ms_per_episode\n";

  int failures = 0;
  for (const TimingVariant& variant : variants) {
    std::vector<double> prepare_samples;
    std::vector<double> feedback_samples;
    std::vector<double> total_samples;
    int resolved_total = 0;
    int fallback_total = 0;
    double primal_max = 0.0;
    double dual_max = 0.0;
    double lateral_sum = 0.0;
    int success_count = 0;

    const auto wall_t0 = std::chrono::steady_clock::now();
    for (const InitialOffset& offset : offsets) {
      MpcTrackingController controller(variant.settings);
      EpisodeObserver observer =
          [&](int step, const State&, const Control&) {
            if (step < 5) {
              return;  // warmup cycles are not recorded
            }
            const MpcOutput& out = controller.lastOutput();
            prepare_samples.push_back(out.prepare_ms);
            feedback_samples.push_back(out.feedback_ms);
            total_samples.push_back(out.prepare_ms +
                                    out.feedback_ms);
            if (out.resolved) {
              resolved_total += 1;
            }
            if (out.fallback_level != FallbackLevel::kNone) {
              fallback_total += 1;
            }
            primal_max =
                std::max(primal_max, out.primal_violation);
            dual_max = std::max(dual_max, out.dual_residual);
          };
      const State x0 =
          makeInitialState(ref, offset, episode.initial_speed);
      const EpisodeResult result =
          runEpisode(controller, ref, x0, episode, observer);
      if (!result.failure_reason.empty()) {
        failures += 1;
      }
      if (result.success) {
        success_count += 1;
      }
      lateral_sum += result.lateral_rms;
    }
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double wall_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0)
            .count() /
        20.0;

    const TimingStats prepare_stats =
        summarizeTimings(prepare_samples);
    const TimingStats feedback_stats =
        summarizeTimings(feedback_samples);
    const TimingStats total_stats = summarizeTimings(total_samples);

    summary << variant.name << ',' << total_stats.count << ','
            << prepare_stats.mean_ms << ',' << prepare_stats.p95_ms
            << ',' << prepare_stats.max_ms << ','
            << feedback_stats.mean_ms << ','
            << feedback_stats.p95_ms << ','
            << feedback_stats.max_ms << ',' << total_stats.mean_ms
            << ',' << total_stats.p50_ms << ','
            << total_stats.p95_ms << ',' << total_stats.p99_ms
            << ',' << total_stats.max_ms << ','
            << total_stats.deadline_misses << ',' << resolved_total
            << ',' << fallback_total << ',' << primal_max << ','
            << dual_max << ',' << lateral_sum / 20.0 << ','
            << success_count << ',' << wall_ms << '\n';
    std::cout << variant.name << " total_mean "
              << total_stats.mean_ms << " p95 " << total_stats.p95_ms
              << " max " << total_stats.max_ms << " misses "
              << total_stats.deadline_misses << " fallback "
              << fallback_total << '\n';
  }
  std::cout << "wrote results/exp5_summary.csv\n";
  return failures == 0 ? 0 : 1;
}