// Exp.4: localization error replay, truth vs correlated
// MCL-scale pose noise vs kidnapped transient, with and
// without pose low-pass filtering, 5 variants x 20 seeds.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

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

// Forwards a perturbed (and optionally low-pass filtered)
// pose to the inner MPC controller; the plant sees truth.
class NoisyPoseController final : public TrackingController {
 public:
  NoisyPoseController(
      std::unique_ptr<MpcTrackingController> inner,
      std::vector<PoseError> errors, double filter_alpha)
      : inner_(std::move(inner)),
        errors_(std::move(errors)),
        filter_alpha_(filter_alpha) {}

  Control step(const ReferencePath& ref, const State& x) override {
    PoseError error;
    if (step_index_ < errors_.size()) {
      error = errors_[step_index_];
    }
    step_index_ += 1;
    State measured = applyPoseError(x, error);
    if (filter_alpha_ > 0.0) {
      if (!has_filtered_) {
        filtered_ = measured;
        has_filtered_ = true;
      } else {
        filtered_[kPx] +=
            filter_alpha_ * (measured[kPx] - filtered_[kPx]);
        filtered_[kPy] +=
            filter_alpha_ * (measured[kPy] - filtered_[kPy]);
        filtered_[kTheta] = wrapAngle(
            filtered_[kTheta] +
            filter_alpha_ *
                wrapAngle(measured[kTheta] - filtered_[kTheta]));
        filtered_[kV] = measured[kV];
        filtered_[kOmega] = measured[kOmega];
      }
      measured = filtered_;
    }
    return inner_->step(ref, measured);
  }

  void reset() override {
    inner_->reset();
    step_index_ = 0;
    has_filtered_ = false;
  }

  const MpcOutput& lastOutput() const {
    return inner_->lastOutput();
  }

 private:
  std::unique_ptr<MpcTrackingController> inner_;
  std::vector<PoseError> errors_;
  double filter_alpha_;
  std::size_t step_index_ = 0;
  bool has_filtered_ = false;
  State filtered_ = State::Zero();
};

struct LocalizationVariant {
  std::string name;
  bool use_noise;
  bool kidnapped;
  double filter_alpha;
};

}  // namespace

int main() {
  const MpcConfig cfg;
  const ReferencePath ref =
      buildReference(loadPathCsv("data/reference_path.csv"), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);
  const std::vector<LocalizationVariant> variants = {
      {"truth", false, false, 0.0},
      {"mcl_noise", true, false, 0.0},
      {"mcl_noise_filtered", true, false, 0.3},
      {"kidnapped", true, true, 0.0},
      {"kidnapped_filtered", true, true, 0.3},
  };

  std::ofstream summary("results/exp4_summary.csv");
  if (!summary) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  summary << std::fixed << std::setprecision(10);
  summary << "variant,seed,success,arrival_time,"
             "lateral_rms_until_arrival,arrival_lateral_abs,"
             "lateral_max_abs,heading_rms,command_violation_cycles,"
             "state_violation_cycles,mpc_resolved_cycles,"
             "mpc_guard_cycles,mpc_shifted_cycles,failure_reason\n";

  int failures = 0;
  for (const LocalizationVariant& variant : variants) {
    int success_count = 0;
    double lateral_until_sum = 0.0;
    double lateral_max_sum = 0.0;
    int guard_total = 0;
    const EpisodeSettings episode;
    for (const InitialOffset& offset : offsets) {
      std::vector<PoseError> errors;
      if (variant.use_noise) {
        errors = generatePoseErrors(episode.max_steps, offset.seed,
                                    variant.kidnapped);
      }
      MpcControllerSettings settings;
      settings.enable_corridor = false;
      NoisyPoseController controller(
          std::make_unique<MpcTrackingController>(settings),
          std::move(errors), variant.filter_alpha);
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
      lateral_max_sum += result.lateral_max_abs;
      guard_total += mpc_guard;
      summary << variant.name << ',' << offset.seed << ','
              << (result.success ? 1 : 0) << ','
              << result.arrival_time << ','
              << lateral_rms_until_arrival << ','
              << arrival_lateral_abs << ','
              << result.lateral_max_abs << ',' << result.heading_rms
              << ',' << result.command_violation_cycles << ','
              << result.state_violation_cycles << ','
              << mpc_resolved << ',' << mpc_guard << ','
              << mpc_shifted << ','
              << sanitize(result.failure_reason) << '\n';
    }
    std::cout << variant.name << " success " << success_count
              << "/20 lateral_until " << lateral_until_sum / 20.0
              << " lateral_max " << lateral_max_sum / 20.0
              << " guard " << guard_total << '\n';
  }
  std::cout << "wrote results/exp4_summary.csv\n";
  return failures == 0 ? 0 : 1;
}