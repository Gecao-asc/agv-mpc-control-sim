#pragma once

#include <Eigen/Core>
#include <vector>

#include "mpc/config.hpp"
#include "mpc/reference.hpp"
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

    struct CorridorValidation {
        bool ok = true;
        double max_ratio = 0.0; // max |ey_k| / corridor_k
        int worst_stage = -1; // 1-based stage of max_ratio, -1 if none
    };

    CorridorValidation validatePredictedCorridor(const Eigen::VectorXd& predicted_errors,
         const std::vector<RefPoint>& refs);
} // namespace mpc