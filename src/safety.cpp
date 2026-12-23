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
    
    CorridorValidation validatePredictedCorridor(const Eigen::VectorXd& predicted_errors,
        const std::vector<RefPoint>& refs){
            if(predicted_errors.size() % kNx != 0 || refs.size() != predicted_errors.size() / kNx + 1)
            {
                throw std::invalid_argument("validatePredictedCorridor: size mismatch");
            }
            CorridorValidation result;
            const int stages = predicted_errors.size() / kNx;
            for(int k = 1; k <= stages; ++k){
                double corridor = refs[k].corridor;
                if(corridor <= 0) continue;
                double ey = predicted_errors[kNx * (k-1) + kPy];
                double ratio = std::abs(ey)/corridor;
                if(ratio > result.max_ratio){
                    result.max_ratio = ratio;
                    result.worst_stage = k;
                }
            }
            result.ok = result.max_ratio <= 1.0;
            return result;

    }
}