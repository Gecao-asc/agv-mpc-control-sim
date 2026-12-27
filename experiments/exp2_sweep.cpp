// Exp.2: horizon / lateral-weight sweep plus corridor gate on/off,
// 10 variants x 20 paired seeds, summary CSV only.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"

#include <chrono>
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
  ReferencePath corridor_ref = ref;
  applyCorridor(corridor_ref, gateClearances(ref, cfg), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);
  const EpisodeSettings episode;
  const std::vector<SweepVariant> variants = exp2Variants();

  std::ofstream summary("results/exp2_summary.csv");
  if (!summary) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  summary << std::fixed << std::setprecision(10);
  summary << "variant,horizon_N,lateral_weight,corridor,seed,"
             "success,reached_goal,steps,arrival_time,lateral_rms,"
             "lateral_max_abs,heading_rms,speed_rms,"
             "delta_a_variance,delta_alpha_variance,"
             "command_violation_cycles,state_violation_cycles,"
             "saturation_cycles,gate_max_abs,final_gap,final_speed,"
             "mpc_resolved_cycles,mpc_guard_cycles,"
             "mpc_fallback_cycles,episode_wall_ms,failure_reason\n";

  int failures = 0;
  for (const SweepVariant& variant : variants) {
    int success_count = 0;
    double lateral_sum = 0.0;
    double gate_sum = 0.0;
    double wall_sum = 0.0;
    int fallback_total = 0;
    for (const InitialOffset& offset : offsets) {
      MpcTrackingController controller(makeVariantSettings(variant));
      int mpc_resolved = 0;
      int mpc_guard = 0;
      int mpc_fallback = 0;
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
              mpc_fallback += 1;
            }
          };
      const State x0 =
          makeInitialState(ref, offset, episode.initial_speed);
      const ReferencePath& active_ref =
          variant.corridor ? corridor_ref : ref;
      const auto t0 = std::chrono::steady_clock::now();
      const EpisodeResult result =
          runEpisode(controller, active_ref, x0, episode, observer);
      const auto t1 = std::chrono::steady_clock::now();
      const double wall_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double gate_max = maxAbsLateralInGate(result, 4.0, 6.0);

      if (!result.failure_reason.empty()) {
        failures += 1;
      }
      if (result.success) {
        success_count += 1;
      }
      lateral_sum += result.lateral_rms;
      gate_sum += gate_max;
      wall_sum += wall_ms;
      fallback_total += mpc_fallback;

      summary << variant.name << ',' << variant.horizon_N << ','
              << variant.lateral_weight << ','
              << (variant.corridor ? 1 : 0) << ',' << offset.seed
              << ',' << (result.success ? 1 : 0) << ','
              << (result.reached_goal ? 1 : 0) << ','
              << result.steps << ',' << result.arrival_time << ','
              << result.lateral_rms << ',' << result.lateral_max_abs
              << ',' << result.heading_rms << ',' << result.speed_rms
              << ',' << result.delta_a_variance << ','
              << result.delta_alpha_variance << ','
              << result.command_violation_cycles << ','
              << result.state_violation_cycles << ','
              << result.saturation_cycles << ',' << gate_max << ','
              << result.final_gap << ',' << result.final_speed << ','
              << mpc_resolved << ',' << mpc_guard << ','
              << mpc_fallback << ',' << wall_ms << ','
              << sanitize(result.failure_reason) << '\n';
    }
    std::cout << variant.name << " success " << success_count << "/20"
              << " lateral_rms " << lateral_sum / 20.0
              << " gate_max " << gate_sum / 20.0
              << " fallback " << fallback_total
              << " wall_ms " << wall_sum / 20.0 << '\n';
  }
  std::cout << "wrote results/exp2_summary.csv\n";
  return failures == 0 ? 0 : 1;
}