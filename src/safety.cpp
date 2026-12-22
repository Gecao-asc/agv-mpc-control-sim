#include "mpc/safety.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mpc{
    bool guardViolated(const State& e0, const GuardSettings& guard){
        if (!guard.enabled) return false;
        double pos = std::sqrt(e0[kPx] * e0[kPx] + e0[kPy] * e0[kPy]);
        return pos > guard.max_position_error || std::abs(e0[kTheta]) > guard.max_heading_error;
    }

    Control clampCommand(Control u, const MpcConfig& cfg){
        u[kA] = std::clamp(u[kA], -cfg.a_max, cfg.a_max);
        u[kAlpha] = std::clamp(u[kAlpha], -cfg.alpha_max, cfg.alpha_max);
        return u;
    }
    
    Control safeStopCommand(const State& x, const MpcConfig& cfg){
        if (!validateConfig(cfg)){
            throw std::invalid_argument("safeStoCommand: config invalid");
        }
        Control u;
        u << std::clamp(-x[kV]/cfg.dt, -cfg.a_max, cfg.a_max), 
             std::clamp(-x[kOmega]/cfg.dt, -cfg.alpha_max, cfg.alpha_max);
        
        return u;
    }
}