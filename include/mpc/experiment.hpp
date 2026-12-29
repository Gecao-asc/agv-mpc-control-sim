#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/controller.hpp" 
#include "mpc/config.hpp"
#include "mpc/reference.hpp"
#include "mpc/simulator.hpp"
#include "mpc/types.hpp"
#include "mpc/trigger_policy.hpp"

namespace mpc {
// One paired initial condition for Exp.1. lateral_offset is ey0
// (left positive), heading_offset is e_theta0.
    struct InitialOffset {
        int seed = 0;
        double lateral_offset = 0.0; // m, in [-0.3, 0.3)
        double heading_offset = 0.0; // rad, in [-0.2, 0.2)
    };

    struct EpisodeSettings {MpcConfig cfg;
    PlantSettings plant;
        int max_steps = 500; // fixed 25 s horizon
        double initial_speed = 0.6; // m/s, rolling start
        double goal_s_margin = 0.25; // reached when s >= L - margin
        double success_lateral_limit = 0.15; // m, final |ey| budget
    };

    struct EpisodeSample {
        int step = 0;
        double time = 0.0;
        double s = 0.0;
        double lateral_error = 0.0;
        double heading_error = 0.0;
        double speed_error = 0.0;
        State state = State::Zero();
        Control command = Control::Zero(); // command issued at this sample
    };

    struct EpisodeResult {
        bool success = false;
        bool reached_goal = false;
        int steps = 0; // executed control cycles
        double arrival_time = -1.0; // s, -1 when goal never reached
        double lateral_rms = 0.0;
        double lateral_max_abs = 0.0;
        double heading_rms = 0.0;
        double heading_max_abs = 0.0;
        double speed_rms = 0.0;
        double delta_a_variance = 0.0;
        double delta_alpha_variance = 0.0;
        int command_violation_cycles = 0;
        int state_violation_cycles = 0;
        int saturation_cycles = 0;
        double final_s = 0.0;
        double final_gap = 0.0;
        double final_lateral_error = 0.0;
        double final_speed = 0.0;
        std::string failure_reason; // empty when the episode ran clean
        std::vector<EpisodeSample> samples; // steps + 1 entries
    };
// Called after controller.step and before the plant step, so the
// caller can read controller-specific diagnostics for that cycle.
    using EpisodeObserver = std::function<void(int, const State&, const Control&)>;
    std::vector<InitialOffset> generateInitialOffsets(int count);
    State makeInitialState(const ReferencePath& ref,
    const InitialOffset& offset, double initial_speed);
    EpisodeResult runEpisode(TrackingController& controller,
        const ReferencePath& ref, const State& initial_state,
        const EpisodeSettings& settings = {}, const EpisodeObserver& observer = {});

// One Exp.2 configuration: prediction horizon, lateral Q weight,
// and whether corridor rows are enabled.
    struct SweepVariant {
        std::string name;
        int horizon_N = 20;
        double lateral_weight = 10.0;
        bool corridor = false;
    };
// The 9-point N x Qey grid plus the corridor-on twin of the default.
    std::vector<SweepVariant> exp2Variants();
    MpcControllerSettings makeVariantSettings(const SweepVariant& variant);
// Clearances for the synthetic gate: halfwidth 0.35 m outside
// s in [gate_begin, gate_end], 0.08 m inside. Feed to applyCorridor.
    std::vector<double> gateClearances(const ReferencePath& ref,
                                   const MpcConfig& cfg,
                                   double gate_begin = 4.0,
                                   double gate_end = 6.0,
                                   double gate_halfwidth = 0.08);
// Max |lateral_error| over samples with s in [gate_begin, gate_end];
// -1 when no sample falls inside.
    double maxAbsLateralInGate(const EpisodeResult& result,
    double gate_begin, double gate_end);

    struct TimingStats {
        int count = 0;
        double mean_ms = 0.0;
        double p50_ms = 0.0;
        double p95_ms = 0.0;
        double p99_ms = 0.0;
        double max_ms = 0.0;
        int deadline_misses = 0;
    };

// Nearest-rank percentiles; throws on empty input, negative or
// non-finite samples, or a non-positive deadline.
    TimingStats summarizeTimings(std::vector<double> samples_ms,
    double deadline_ms = 50.0);

    enum class ControllerKind {
        kMpc,
        kPurePursuit,
        kPid,
    };
// One Exp.3 configuration: controller, true plant, and whether
// delay compensation is on (MPC only).
    struct RobustnessVariant {
        std::string name;
        ControllerKind kind = ControllerKind::kMpc;
        PlantSettings plant;
        bool delay_compensation = true;
    };
// Nominal, three single mismatches, tau-mismatch delay on/off,
// combined mismatch for all three controllers.
    std::vector<RobustnessVariant> exp3Variants();
    MpcControllerSettings makeRobustnessControllerSettings(const RobustnessVariant& variant);
    // One Exp.6 configuration: trigger mode and its threshold.
    struct TriggerVariant {
        std::string name;
        TriggerMode mode = TriggerMode::kPeriodic;
        double static_threshold = 0.05;
        double sigma = 0.5;
        int max_interval = 10;
    };
// Periodic baseline, three static thresholds, three dynamic
// gains; max_interval fixed at 10 for all.
    std::vector<TriggerVariant> exp6Variants();
    MpcControllerSettings makeTriggerControllerSettings(const TriggerVariant& variant);
    // One step of localization error added to the true pose.
    struct PoseError {
        double dx = 0.0;
        double dy = 0.0;
        double dtheta = 0.0;
    };
// Deterministic correlated pose-error replay: AR(1) noise
// (rho=0.9, sigma_xy=0.05 m, sigma_theta=0.02 rad); with
// kidnapped=true a 0.5 m lateral offset decays from step 200.
    std::vector<PoseError> generatePoseErrors(int steps, int seed,bool kidnapped);
    State applyPoseError(const State& x, const PoseError& error);
} // namespace mpc