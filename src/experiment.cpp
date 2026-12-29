#include "mpc/experiment.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mpc{
    namespace{
        bool finitePositive(double value){
            return std::isfinite(value) && value > 0.0;
        }

        double nextUnit(std::uint64_t& state){
            state += 0x9E3779B97F4A7C15ULL;
            std::uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        }

        EpisodeSample makeSample(int step, const ReferencePath& ref,
        const State& x, double dt){
            const Projection projection = project(ref, x[kPx], x[kPy], x[kTheta]);
            EpisodeSample sample;
            sample.step = step;
            sample.time = step * dt;
            sample.s = projection.s;
            sample.lateral_error = projection.ey;
            sample.heading_error = projection.e_theta;
            sample.speed_error = x[kV] - projection.closest.v_ref;
            sample.state = x;
            sample.command = Control::Zero();
            return sample;
        }

        double populationVariance(const std::vector<double>& values) {
            if (values.empty()) {
                return 0.0;
            }
            double mean = 0.0;
            for (double value : values) {
                mean += value;
            }
            mean /= static_cast<double>(values.size());

            double squared = 0.0;
            for (double value : values) {
                squared += (value - mean) * (value - mean);
            }
            return squared / static_cast<double>(values.size());
        }
    }

    std::vector<InitialOffset> generateInitialOffsets(int count){
        if(count <= 0){
            throw std::invalid_argument("generateInitialOffsets: count must be positive");
        }
        std::vector<InitialOffset> offsets;
        offsets.reserve(static_cast<std::size_t>(count));
        for (int seed = 0; seed < count; ++seed) {
            std::uint64_t state = static_cast<std::uint64_t>(seed);
            InitialOffset offset;
            offset.seed = seed;
            offset.lateral_offset = -0.3 + 0.6 * nextUnit(state);
            offset.heading_offset = -0.2 + 0.4 * nextUnit(state);
            offsets.push_back(offset);
        }
        return offsets;
    }

    State makeInitialState(const ReferencePath& ref,
        const InitialOffset& offset, double initial_speed){
            if (ref.points.size() < 2 || !finitePositive(ref.length) ||
                !std::isfinite(offset.lateral_offset) || 
                !std::isfinite(offset.heading_offset) ||
                !std::isfinite(initial_speed) || initial_speed < 0.0){
                throw std::invalid_argument("makeInitialState: invalid input");
            }

        const RefPoint start = pointAt(ref, 0.0);
        State x;
        x[kPx] = start.x - std::sin(start.theta) * offset.lateral_offset;
        x[kPy] = start.y + std::cos(start.theta) * offset.lateral_offset;
        x[kTheta] = wrapAngle(start.theta + offset.heading_offset);
        x[kV] = initial_speed;
        x[kOmega] = 0.0;
        return x;
    }

    EpisodeResult runEpisode(TrackingController& controller,
        const ReferencePath& ref, const State& initial_state,
        const EpisodeSettings& settings, const EpisodeObserver& observer){
        if(ref.points.size() < 2 || !finitePositive(ref.length)
            || !initial_state.allFinite()
            || !finitePositive(settings.cfg.dt)
            || !finitePositive(settings.cfg.v_max)
            || !finitePositive(settings.cfg.omega_max)
            || !finitePositive(settings.cfg.a_max)
            || !finitePositive(settings.cfg.alpha_max)
            || !validateConfig(settings.cfg)
            || settings.max_steps <= 0
            || !std::isfinite(settings.initial_speed)
            || settings.initial_speed < 0.0
            || !std::isfinite(settings.goal_s_margin)
            || settings.goal_s_margin < 0.0
            || settings.goal_s_margin >= ref.length
            || !std::isfinite(settings.success_lateral_limit)
            || settings.success_lateral_limit < 0.0){
            throw std::invalid_argument("runEpisode: invalid input");
        }

        Simulator sim(settings.plant); // plant 参数⾮法在这⾥抛
        controller.reset();
        EpisodeResult result;
        State x = initial_state;
        result.samples.push_back(makeSample(0, ref, x, settings.cfg.dt));
        std::vector<double> delta_a;
        std::vector<double> delta_alpha;
        bool has_prev_command = false;
        Control prev_command = Control::Zero();
        for(int step = 0; step < settings.max_steps; ++step){
            Control u;
            try{u = controller.step(ref, x);}
            catch (const std::exception& e){
                result.failure_reason = e.what();
                break;
            }
            if(!u.allFinite()){
                result.failure_reason = "non-finite command";
                break;
            }
            result.samples.back().command = u;
            if (observer) {
            observer(step, x, u);
            }
            if (std::abs(u[kA]) > settings.cfg.a_max + 1e-9 ||
                std::abs(u[kAlpha]) > settings.cfg.alpha_max + 1e-9) {
            result.command_violation_cycles += 1;
            }
            if (std::abs(u[kA]) >= settings.cfg.a_max - 1e-12 ||
                std::abs(u[kAlpha]) >= settings.cfg.alpha_max - 1e-12) {
            result.saturation_cycles += 1;
            }
            if (has_prev_command) {
            delta_a.push_back(u[kA] - prev_command[kA]);
            delta_alpha.push_back(u[kAlpha] - prev_command[kAlpha]);
            }
            prev_command = u;
            has_prev_command = true;

            try{x = sim.step(x, u, settings.cfg.dt);}
            catch (const std::exception& e){
                result.failure_reason = e.what();
                break;
            }
            if(!x.allFinite()){
                result.failure_reason = "non-finite state";
                break;
            }
            result.steps = step + 1;
            result.samples.push_back(makeSample(step + 1, ref, x, settings.cfg.dt));
            if(!result.reached_goal && result.samples.back().s >= ref.length - settings.goal_s_margin){
                result.reached_goal = true;
                result.arrival_time = (step + 1) * settings.cfg.dt;
            }
        }



        double lateral_squared = 0.0;
        double heading_squared = 0.0;
        double speed_squared = 0.0;
        for (const EpisodeSample& sample : result.samples) {
            lateral_squared += sample.lateral_error * sample.lateral_error;
            heading_squared += sample.heading_error * sample.heading_error;
            speed_squared += sample.speed_error * sample.speed_error;
            result.lateral_max_abs = std::max(result.lateral_max_abs,
                                    std::abs(sample.lateral_error));
            result.heading_max_abs = std::max(result.heading_max_abs,
                            std::abs(sample.heading_error));
            if(sample.state[kV] < -1e-9
                || sample.state[kV] > settings.cfg.v_max + 1e-9
                || std::abs(sample.state[kOmega]) > settings.cfg.omega_max + 1e-9){
                    result.state_violation_cycles += 1;
            }
        }
       
        const double sample_count = static_cast<double>(result.samples.size());
        result.lateral_rms = std::sqrt(lateral_squared / sample_count);
        result.heading_rms = std::sqrt(heading_squared / sample_count);
        result.speed_rms = std::sqrt(speed_squared / sample_count);
        result.delta_a_variance = populationVariance(delta_a);
        result.delta_alpha_variance = populationVariance(delta_alpha);
        const EpisodeSample& final_sample = result.samples.back();
        result.final_s = final_sample.s;
        result.final_gap = std::max(0.0, ref.length - final_sample.s);
        result.final_lateral_error = final_sample.lateral_error;
        result.final_speed = final_sample.state[kV];
        result.success = result.failure_reason.empty()
                        && result.reached_goal
                        && std::abs(result.final_lateral_error)
                            <= settings.success_lateral_limit;
        return result;
    }

    std::vector<SweepVariant> exp2Variants(){
        std::vector<SweepVariant> variants;
        variants.push_back({"n10_q2p5", 10, 2.5, false});
        variants.push_back({"n10_q10", 10, 10.0, false});
        variants.push_back({"n10_q40", 10, 40.0, false});
        variants.push_back({"n20_q2p5", 20, 2.5, false});
        variants.push_back({"n20_q10", 20, 10.0, false});
        variants.push_back({"n20_q40", 20, 40.0, false});
        variants.push_back({"n30_q2p5", 30, 2.5, false});
        variants.push_back({"n30_q10", 30, 10.0, false});
        variants.push_back({"n30_q40", 30, 40.0, false});
        variants.push_back({"n20_q10_corridor", 20, 10.0, true});
        return variants;
    }

    MpcControllerSettings makeVariantSettings(const SweepVariant& variant){
        MpcControllerSettings settings;
        if(variant.horizon_N < settings.cfg.control_M
            || !finitePositive(variant.lateral_weight)) {
            throw std::invalid_argument("makeVariantSettings: invalid variant");
        }
        settings.cfg.horizon_N = variant.horizon_N;
        settings.weights.Q(kPy, kPy) = variant.lateral_weight;
        settings.enable_corridor = variant.corridor;
        return settings;
    }

    std::vector<double> gateClearances(const ReferencePath& ref,
    const MpcConfig& cfg, double gate_begin, double gate_end,
    double gate_halfwidth){
        if(ref.points.size() < 2 || !std::isfinite(gate_begin)
            || !std::isfinite(gate_end) || gate_begin < 0.0
            || gate_end <= gate_begin || gate_end > ref.length
            || !finitePositive(gate_halfwidth)){
            throw std::invalid_argument("gateClearances: invalid input");
        }

        std::vector<double> clearances;
        clearances.reserve(ref.points.size());
        for (const RefPoint& point : ref.points) {
            const double halfwidth =
                (point.s >= gate_begin && point.s <= gate_end)
                    ? gate_halfwidth : 0.35;
            clearances.push_back(halfwidth + cfg.robot_radius +
                                cfg.corridor_margin);
        }
        return clearances;
    }

    double maxAbsLateralInGate(const EpisodeResult& result,
        double gate_begin, double gate_end){
        if(!std::isfinite(gate_begin) || !std::isfinite(gate_end)
            || gate_end < gate_begin){
            throw std::invalid_argument("maxAbsLateralInGate: invalid gate");
        }
        double best = -1.0;
        for (const EpisodeSample& sample : result.samples) {
            if (sample.s >= gate_begin && sample.s <= gate_end) {
                best = std::max(best, std::abs(sample.lateral_error));
            }
        }
        return best;
    }

    TimingStats summarizeTimings(std::vector<double> samples_ms, double deadline_ms){
        if (samples_ms.empty() || !finitePositive(deadline_ms)) {
            throw std::invalid_argument("summarizeTimings: invalid input");
        }
        for(double value : samples_ms){
            if(!std::isfinite(value) || value < 0.0){
                throw std::invalid_argument("summarizeTimings: invalid sample");
            }
        }
        std::sort(samples_ms.begin(), samples_ms.end());
        TimingStats stats;
        stats.count = static_cast<int>(samples_ms.size());
        double sum = 0.0;
        for(double value : samples_ms){
            sum += value;
            if(value > deadline_ms) stats.deadline_misses += 1;
        }
        stats.mean_ms = sum / stats.count;
        stats.max_ms = samples_ms.back();
        auto percentile = [&](double p) {
            int rank = static_cast<int>(std::ceil(p / 100.0 * stats.count));
            rank = std::max(1, std::min(rank, stats.count));
            return samples_ms[rank - 1];
        };
        stats.p50_ms = percentile(50.0);
        stats.p95_ms = percentile(95.0);
        stats.p99_ms = percentile(99.0);
        return stats;
    }

    std::vector<RobustnessVariant> exp3Variants(){
        std::vector<RobustnessVariant> variants;
        variants.push_back({"mpc_nominal", ControllerKind::kMpc,
        {0.08, 1.0, 0.0}, true});
        variants.push_back({"mpc_tau_delay_on", ControllerKind::kMpc,
        {0.15, 1.0, 0.0}, true});
        variants.push_back({"mpc_tau_delay_off", ControllerKind::kMpc,
        {0.15, 1.0, 0.0}, false});
        variants.push_back({"mpc_gain", ControllerKind::kMpc,
        {0.08, 0.7, 0.0}, true});
        variants.push_back({"mpc_drift", ControllerKind::kMpc,
        {0.08, 1.0, 0.05}, true});
        variants.push_back({"mpc_combined", ControllerKind::kMpc,
        {0.15, 0.7, 0.05}, true});
        variants.push_back({"pp_combined",
        ControllerKind::kPurePursuit,
        {0.15, 0.7, 0.05}, true});
        variants.push_back({"pid_combined", ControllerKind::kPid,
        {0.15, 0.7, 0.05}, true});
        return variants;
    }

    MpcControllerSettings makeRobustnessControllerSettings(
        const RobustnessVariant& variant){
        MpcControllerSettings settings;
        settings.enable_corridor = false;
        settings.delay_compensation = variant.delay_compensation;
        return settings;
    }

    std::vector<TriggerVariant> exp6Variants(){
        std::vector<TriggerVariant> variants;
        variants.push_back({"periodic", TriggerMode::kPeriodic,
        0.05, 0.5, 10});
        variants.push_back({"static_0p02", TriggerMode::kStatic,
        0.02, 0.5, 10});
        variants.push_back({"static_0p05", TriggerMode::kStatic,
        0.05, 0.5, 10});
        variants.push_back({"static_0p10", TriggerMode::kStatic,
        0.10, 0.5, 10});
        variants.push_back({"dynamic_0p25", TriggerMode::kDynamic,
        0.05, 0.25, 10});
        variants.push_back({"dynamic_0p50", TriggerMode::kDynamic,
        0.05, 0.50, 10});
        variants.push_back({"dynamic_1p00", TriggerMode::kDynamic,
        0.05, 1.00, 10});
        return variants;
    }

    MpcControllerSettings makeTriggerControllerSettings(const TriggerVariant& variant){
       if (!std::isfinite(variant.static_threshold) ||
            variant.static_threshold < 0.0 ||
            !std::isfinite(variant.sigma) || variant.sigma < 0.0 ||
            variant.max_interval < 1) {
                throw std::invalid_argument("makeTriggerControllerSettings: invalid variant");
        }
        MpcControllerSettings settings;
        settings.enable_corridor = false;
        settings.trigger.mode = variant.mode;
        settings.trigger.static_threshold = variant.static_threshold;
        settings.trigger.sigma = variant.sigma;
        settings.trigger.max_interval = variant.max_interval;
        return settings;
    }

    std::vector<PoseError> generatePoseErrors(int steps, int seed, bool kidnapped){
        if(steps <= 0) throw std::invalid_argument("generatePoseErrors: steps must be positive");
        std::uint64_t state = static_cast<std::uint64_t>(seed) + 1000;
        auto gauss = [&]() {
        // Box-Muller: two uniforms -> one normal sample
        double u1 = std::max(nextUnit(state), 1e-12);
        double u2 = nextUnit(state);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
        };
        const double rho = 0.9;
        const double innov = std::sqrt(1.0 - rho * rho);
        PoseError current;
        std::vector<PoseError> errors;
        errors.reserve(steps);
        for (int step = 0; step < steps; ++step) {
            current.dx = rho * current.dx + innov * 0.05 * gauss();
            current.dy = rho * current.dy + innov * 0.05 * gauss();
            current.dtheta = rho * current.dtheta + innov * 0.02 * gauss();
            PoseError sample = current;
            if (kidnapped && step >= 200) {
                double t_since = (step - 200) * 0.05;
                sample.dy += 0.5 * std::exp(-t_since / 1.0);
            } 
            errors.push_back(sample);
        } 
            return errors;
    }

    State applyPoseError(const State& x, const PoseError& error){
        State y = x;
        y[kPx] += error.dx;
        y[kPy] += error.dy;
        y[kTheta] = wrapAngle(y[kTheta] + error.dtheta);
        return y;
    }


}