#pragma once
#include "mpc/config.hpp"
#include "mpc/controller.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace mpc {
    // Common experiment-loop interface: one step in, one command out.
    class TrackingController {
        public:
            virtual ~TrackingController() = default;
            virtual Control step(const ReferencePath& ref, const State& x) = 0;
            virtual void reset() = 0;
        protected:
            TrackingController() = default;
            TrackingController(const TrackingController&) = delete;
            TrackingController& operator=(const TrackingController&) = delete;
            TrackingController(TrackingController&&) = delete;
            TrackingController& operator=(TrackingController&&) = delete;
    };

    struct PurePursuitSettings {
        MpcConfig cfg;
        double lookahead_base = 0.35;
        double lookahead_gain = 0.45;
        double lookahead_min = 0.35;
        double lookahead_max = 1.00;
        double speed_gain = 1.5;
        double yaw_rate_gain = 4.0;
    };

    class PurePursuitController final : public TrackingController {
        public:
            explicit PurePursuitController(PurePursuitSettings settings = {});
            Control step(const ReferencePath& ref, const State& x) override;
            void reset() override;
        private:
            PurePursuitSettings settings_;
    };

    struct PidSettings {
        MpcConfig cfg;
        double lateral_gain = 0.8; // heading offset per ey
        double speed_kp = 1.8;
        double speed_ki = 0.08;
        double speed_kd = 0.02;
        double heading_kp = 2.6;
        double heading_ki = 0.08;
        double heading_kd = 0.35;
        double yaw_rate_gain = 4.0; // 1/s
        double integral_speed_limit = 2.0;
        double integral_heading_limit = 2.0;
    };

    class PidController final : public TrackingController {
        public:
            explicit PidController(PidSettings settings = {});
            Control step(const ReferencePath& ref, const State& x) override;
            void reset() override;
            double integralSpeed() const { return integral_speed_; }
            double integralHeading() const { return integral_heading_; }
        private:
            PidSettings settings_;
            double integral_speed_ = 0.0;
            double integral_heading_ = 0.0;
            double prev_speed_error_ = 0.0;
            double prev_heading_error_ = 0.0;
            bool has_prev_ = false;
    };
// Adapter: exposes MpcController through TrackingController while
// keeping the full MpcOutput available for experiment diagnostics.
    class MpcTrackingController final : public TrackingController {
        public:
            explicit MpcTrackingController(MpcControllerSettings settings = {});
            Control step(const ReferencePath& ref, const State& x) override;
            void reset() override;
            const MpcOutput& lastOutput() const { return last_output_; }
            private:
                MpcController controller_;
                MpcOutput last_output_;
    };
    
} // namespace mpc