#pragma once
#include "mpc/config.hpp"
#include "mpc/types.hpp"

namespace mpc {
    enum class FallbackLevel { kNone, kShiftedSequence, kSafeStop };

    struct GuardSettings {
        bool enabled = true;
        double max_position_error = 1.5; // m, sqrt(ex^2 + ey^2)
        double max_heading_error = 1.0; // rad, |e_theta|
    };

    bool guardViolated(const State& e0, const GuardSettings& guard);
    Control clampCommand(Control u, const MpcConfig& cfg);
    Control safeStopCommand(const State& x, const MpcConfig& cfg);
} // namespace mpc