// Exp.3: plant-mismatch robustness (tau / gain / drift, single
// and combined) plus delay-compensation ablation under tau
// mismatch, 8 variants x 20 paired seeds, summary CSV only.
// Arrival-window metrics avoid the fixed-horizon tail, where a
// stopped vehicle keeps being pushed by constant lateral drift.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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

std::unique_ptr<TrackingController> makeController(
    const RobustnessVariant& variant, const MpcConfig& cfg) {
  switch (variant.kind) {
    case ControllerKind::kMpc:
      return std::make_unique<MpcTrackingController>(
          makeRobustnessControllerSettings(variant));
    case ControllerKind::kPurePursuit: {
      PurePursuitSettings pp_settings;
      pp_settings.cfg = cfg;
      return std::make_unique<PurePursuitController>(pp_settings);
    }
    case ControllerKind::kPid: {
      PidSettings pid_settings;
      pid_settings.cfg = cfg;
      return std::make_unique<PidController>(pid_settings);
    }
  }
  return nullptr;  // unreachable, silences the warning
}

}  // namespace

int main() {
  const MpcConfig cfg;
  const ReferencePath ref =
      buildReference(loadPathCsv("data/reference_path.csv"), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);
  const std::vector<RobustnessVariant> variants = exp3Variants();

  std::ofstream summary("results/exp3_summary.csv");
  if (!summary) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  summary << std::fixed << std::setprecision(10);
  summary << "variant,seed,success,reached_goal,steps,arrival_time,"
             "lateral_rms,lateral_max_abs,heading_rms,speed_rms,"
             "final_lateral_error,final_gap,final_speed,"
             "command_violation_cycles,state_violation_cycles,"
             "saturation_cycles,mpc_resolved_cycles,mpc_guard_cycles,"
             "mpc_fallback_cycles,arrival_lateral_abs,"
             "lateral_rms_until_arrival,failure_reason\n";

  int failures = 0;
  for (const RobustnessVariant& variant : variants) {
    int success_count = 0;
    double lateral_until_sum = 0.0;
    double arrival_abs_sum = 0.0;
    int fallback_total = 0;
    EpisodeSettings episode;
    episode.plant = variant.plant;
    for (const InitialOffset& offset : offsets) {
      std::unique_ptr<TrackingController> controller =
          makeController(variant, cfg);
      int mpc_resolved = 0;
      int mpc_guard = 0;
      int mpc_fallback = 0;
      EpisodeObserver observer =
          [&](int, const State&, const Control&) {
            auto* mpc = dynamic_cast<MpcTrackingController*>(
                controller.get());
            if (mpc == nullptr) {
              return;
            }
            const MpcOutput& out = mpc->lastOutput();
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
      const EpisodeResult result =
          runEpisode(*controller, ref, x0, episode, observer);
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
      fallback_total += mpc_fallback;
      summary << variant.name << ',' << offset.seed << ','
              << (result.success ? 1 : 0) << ','
              << (result.reached_goal ? 1 : 0) << ',' << result.steps
              << ',' << result.arrival_time << ','
              << result.lateral_rms << ',' << result.lateral_max_abs
              << ',' << result.heading_rms << ',' << result.speed_rms
              << ',' << result.final_lateral_error << ','
              << result.final_gap << ',' << result.final_speed << ','
              << result.command_violation_cycles << ','
              << result.state_violation_cycles << ','
              << result.saturation_cycles << ',' << mpc_resolved
              << ',' << mpc_guard << ',' << mpc_fallback << ','
              << arrival_lateral_abs << ','
              << lateral_rms_until_arrival << ','
              << sanitize(result.failure_reason) << '\n';
    }
    std::cout << variant.name << " success " << success_count
              << "/20 lateral_rms_until " << lateral_until_sum / 20.0
              << " arrival_abs " << arrival_abs_sum / 20.0
              << " fallback " << fallback_total << '\n';
  }
  std::cout << "wrote results/exp3_summary.csv\n";
  return failures == 0 ? 0 : 1;
}