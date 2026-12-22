#include "mpc/trigger_policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mpc{
    TriggerPolicy::TriggerPolicy(TriggerSettings settings)
    : settings_(settings),
      steps_since_solve_(settings.max_interval) {
        if (!std::isfinite(settings_.static_threshold) ||
            settings_.static_threshold < 0.0 ||
            !std::isfinite(settings_.sigma) || settings_.sigma < 0.0 ||
            !std::isfinite(settings_.alpha) || settings_.alpha < 0.0 ||
            settings_.max_interval < 1) {
                throw std::invalid_argument("invalid trigger settings");
        }
    }

    void TriggerPolicy::reset(){
        eta_ = 0.0;
        steps_since_solve_ = settings_.max_interval;
    }
    
    TriggerDecision TriggerPolicy::decide(double deviation, double error_q_norm, double dt){
        if (!std::isfinite(deviation) || !std::isfinite(error_q_norm) || deviation < 0.0
             || error_q_norm < 0.0 || dt <= 0.0 || !std::isfinite(dt)){
                throw std::invalid_argument("decide: invalid trigger inputs");
        }
        TriggerDecision decision;
        decision.deviation = deviation;
        decision.steps_since_solve = steps_since_solve_;
        if(settings_.mode == TriggerMode::kPeriodic){
            decision.resolve = true;
            steps_since_solve_ = 0;
            decision.steps_since_solve = 0;
            decision.eta = eta_;
            return decision;
        }
        if(settings_.mode == TriggerMode::kStatic){
            decision.threshold = settings_.static_threshold;
        }
        if(settings_.mode == TriggerMode::kDynamic){
            eta_ = std::max(0.0, (1-settings_.alpha*dt)*eta_
                        + dt*(settings_.sigma*error_q_norm-deviation));
            decision.threshold = settings_.sigma * error_q_norm + eta_; 
        }

        decision.eta = eta_;
        decision.resolve = steps_since_solve_ >= settings_.max_interval 
                            || deviation > decision.threshold;

        if (decision.resolve) {
        steps_since_solve_ = 0;
        } else {
        ++steps_since_solve_;
        }

        return decision;

    }
}