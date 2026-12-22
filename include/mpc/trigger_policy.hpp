#pragma once

namespace mpc {
    enum class TriggerMode { kPeriodic, kStatic, kDynamic };

    struct TriggerSettings {
        TriggerMode mode = TriggerMode::kPeriodic;
        double static_threshold = 0.05; // delta, static mode
        double sigma = 0.5; // dynamic threshold gain
        double alpha = 1.0; // eta decay rate (1/s)
        int max_interval = 10; // max skipped cycles in a row
    };

    struct TriggerDecision {
        bool resolve = true;
        double deviation = 0.0;
        double threshold = 0.0;
        double eta = 0.0;
        int steps_since_solve = 0; // skipped cycles before this call
    };

    class TriggerPolicy {
        public:
            explicit TriggerPolicy(TriggerSettings settings = {});
            TriggerDecision decide(double deviation, double error_q_norm, double dt);
            void reset();
            double eta() const { return eta_; }
            int stepsSinceSolve() const { return steps_since_solve_; }
        private:
            TriggerSettings settings_;
            double eta_ = 0.0;
            int steps_since_solve_ = 0;
    };
} // namespace mpc