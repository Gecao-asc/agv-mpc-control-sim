#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"

using namespace mpc;

namespace {

    struct ControllerSpec {
    std::string name;
    std::function<std::unique_ptr<TrackingController>()> make;
    };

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
    const EpisodeSettings settings;

    std::vector<ControllerSpec> specs;
    specs.push_back({"mpc", [] {
                        return std::make_unique<MpcTrackingController>();
                    }});
    specs.push_back({"pure_pursuit", [] {
                        return std::make_unique<PurePursuitController>();
                    }});
    specs.push_back({"pid", [] {
                        return std::make_unique<PidController>();
                    }});

    std::ofstream summary("results/exp1_summary.csv");
    std::ofstream traj("results/exp1_trajectories.csv");
    if (!summary || !traj) {
        std::cerr << "cannot open results CSV for writing\n";
        return 1;
    }
    summary << std::fixed << std::setprecision(10);
    traj << std::fixed << std::setprecision(10);
    summary << "controller,seed,initial_lateral_offset,"
                "initial_heading_offset,success,reached_goal,steps,"
                "arrival_time,lateral_rms,lateral_max_abs,heading_rms,"
                "heading_max_abs,speed_rms,delta_a_variance,"
                "delta_alpha_variance,command_violation_cycles,"
                "state_violation_cycles,saturation_cycles,final_s,"
                "final_gap,final_lateral_error,final_speed,"
                "mpc_resolved_cycles,mpc_guard_cycles,"
                "mpc_fallback_cycles,failure_reason\n";
    traj << "controller,seed,step,time,s,lateral_error,heading_error,"
            "speed_error,px,py,theta,v,omega,a_cmd,alpha_cmd\n";

    int failures = 0;
    for (const ControllerSpec& spec : specs) {
        int success_count = 0;
        double lateral_sum = 0.0;
        double heading_sum = 0.0;
        double arrival_sum = 0.0;
        int arrival_count = 0;
        int command_violations = 0;

        for (const InitialOffset& offset : offsets) {
        std::unique_ptr<TrackingController> controller = spec.make();
        int mpc_resolved = 0;
        int mpc_guard = 0;
        int mpc_fallback = 0;
        EpisodeObserver observer;
        if (spec.name == "mpc") {
            observer = [&](int, const State&, const Control&) {
            const MpcOutput& out =
                dynamic_cast<MpcTrackingController*>(controller.get())
                    ->lastOutput();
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
        }

        const State x0 =
            makeInitialState(ref, offset, settings.initial_speed);
        const EpisodeResult result =
            runEpisode(*controller, ref, x0, settings, observer);

        if (!result.failure_reason.empty()) {
            failures += 1;
        }
        if (result.success) {
            success_count += 1;
        }
        lateral_sum += result.lateral_rms;
        heading_sum += result.heading_rms;
        if (result.arrival_time >= 0.0) {
            arrival_sum += result.arrival_time;
            arrival_count += 1;
        }
        command_violations += result.command_violation_cycles;

        summary << spec.name << ',' << offset.seed << ','
                << offset.lateral_offset << ','
                << offset.heading_offset << ','
                << (result.success ? 1 : 0) << ','
                << (result.reached_goal ? 1 : 0) << ','
                << result.steps << ',' << result.arrival_time << ','
                << result.lateral_rms << ',' << result.lateral_max_abs
                << ',' << result.heading_rms << ','
                << result.heading_max_abs << ',' << result.speed_rms
                << ',' << result.delta_a_variance << ','
                << result.delta_alpha_variance << ','
                << result.command_violation_cycles << ','
                << result.state_violation_cycles << ','
                << result.saturation_cycles << ',' << result.final_s
                << ',' << result.final_gap << ','
                << result.final_lateral_error << ','
                << result.final_speed << ',' << mpc_resolved << ','
                << mpc_guard << ',' << mpc_fallback << ','
                << sanitize(result.failure_reason) << '\n';

        for (const EpisodeSample& sample : result.samples) {
            traj << spec.name << ',' << offset.seed << ','
                << sample.step << ',' << sample.time << ','
                << sample.s << ',' << sample.lateral_error << ','
                << sample.heading_error << ',' << sample.speed_error
                << ',' << sample.state[kPx] << ',' << sample.state[kPy]
                << ',' << sample.state[kTheta] << ','
                << sample.state[kV] << ',' << sample.state[kOmega]
                << ',' << sample.command[kA] << ','
                << sample.command[kAlpha] << '\n';
        }
        }

        std::cout << spec.name << " success " << success_count << "/20"
                << " lateral_rms " << lateral_sum / 20.0
                << " heading_rms " << heading_sum / 20.0
                << " arrival "
                << (arrival_count > 0 ? arrival_sum / arrival_count : -1.0)
                << " command_violations " << command_violations << '\n';
    }

    std::cout << "wrote results/exp1_summary.csv and "
                "results/exp1_trajectories.csv\n";
    return failures == 0 ? 0 : 1;
}