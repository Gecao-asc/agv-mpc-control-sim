// Exp.6: event-triggered re-optimization tradeoff, periodic
// baseline vs static/dynamic thresholds, 7 variants x 20
// paired seeds, summary CSV only. Shifted cycles are
// non-triggered cycles executing the shifted previous sequence.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace mpc;

namespace {

std::string sanitize(const std::string& text) {
  std::string out = text;
  for (char& c : out) {
    if (c == ',' || c == '\n' || c == '\r') {
      c = ';';
    }
  }
  return out;
}

}  // namespace

int main() {
  const MpcConfig cfg;
  const ReferencePath ref =
      buildReference(loadPathCsv("data/reference_path.csv"), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);
  const std::vector<TriggerVariant> variants = exp6Variants();

  std::ofstream summary("results/exp6_summary.csv");
  if (!summary) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  summary << std::fixed << std::setprecision(10);
  summary << "variant,seed,success,arrival_time,"
             "lateral_rms_until_arrival,arrival_lateral_abs,"
             "heading_rms,command_violation_cycles,"
             "state_violation_cycles,mpc_resolved_cycles,"
             "mpc_guard_cycles,mpc_shifted_cycles,failure_reason\n";

  int failures = 0;
  for (const TriggerVariant& variant : variants) {
    int success_count = 0;
    double lateral_until_sum = 0.0;
    double arrival_abs_sum = 0.0;
    int resolved_total = 0;
    int shifted_total = 0;
    const EpisodeSettings episode;
    for (const InitialOffset& offset : offsets) {
      MpcTrackingController controller(
          makeTriggerControllerSettings(variant));
      int mpc_resolved = 0;
      int mpc_guard = 0;
      int mpc_shifted = 0;
      EpisodeObserver observer =
          [&](int, const State&, const Control&) {
            const MpcOutput& out = controller.lastOutput();
            if (out.resolved) {
              mpc_resolved += 1;
            }
            if (out.guard_triggered) {
              mpc_guard += 1;
            }
            if (out.fallback_level != FallbackLevel::kNone) {
              mpc_shifted += 1;
            }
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
      double arrival_lateral_abs = -1.0;
      double until_sum = 0.0;
      int until_count = 0;
      for (const EpisodeSample& sample : result.samples) {
        if (result.arrival_time >= 0.0 &&
            sample.time > result.arrival_time) {
          break;
        }
        until_sum += sample.lateral_error * sample.lateral_error;
        until_count += 1;
        arrival_lateral_abs = std::abs(sample.lateral_error);
      }
      const double lateral_rms_until_arrival =
          until_count > 0 ? std::sqrt(until_sum / until_count)
                          : result.lateral_rms;
      lateral_until_sum += lateral_rms_until_arrival;
      arrival_abs_sum += arrival_lateral_abs;
      resolved_total += mpc_resolved;
      shifted_total += mpc_shifted;
      summary << variant.name << ',' << offset.seed << ','
              << (result.success ? 1 : 0) << ','
              << result.arrival_time << ','
              << lateral_rms_until_arrival << ','
              << arrival_lateral_abs << ',' << result.heading_rms
              << ',' << result.command_violation_cycles << ','
              << result.state_violation_cycles << ','
              << mpc_resolved << ',' << mpc_guard << ','
              << mpc_shifted << ','
              << sanitize(result.failure_reason) << '\n';
    }
    std::cout << variant.name << " success " << success_count
              << "/20 solve_rate " << resolved_total / 10000.0
              << " lateral_until " << lateral_until_sum / 20.0
              << " shifted " << shifted_total << '\n';
  }
  std::cout << "wrote results/exp6_summary.csv\n";
  return failures == 0 ? 0 : 1;
}