#include "mpc/simulator.hpp"

#include <cmath>
#include <stdexcept>

#include "mpc/kinematics.hpp"

namespace mpc{
    Simulator::Simulator(PlantSettings settings)
    : settings_(settings) {
        if (!std::isfinite(settings_.tau) || settings_.tau < 0.0 ||
            !std::isfinite(settings_.gain) || settings_.gain <= 0.0 ||
            !std::isfinite(settings_.lateral_drift)) {
            throw std::invalid_argument("invalid plant settings");
        }
    }

    void Simulator::reset(){
        actuator_ = Control::Zero();
    }

    State Simulator::step(const State& x, const Control& u_cmd, double dt){
        if(!std::isfinite(dt) || dt <= 0 || !x.allFinite() || !u_cmd.allFinite()){
            throw std::invalid_argument("step: invalid config");
        }
        
        double alpha = (settings_.tau > 0.0)
                   ? 1.0 - std::exp(-dt / settings_.tau)
                   : 1.0;
        actuator_ = actuator_ + alpha * (settings_.gain * u_cmd - actuator_);
        State y = stepExact(x, actuator_, dt);
        y[kPx] = y[kPx] - std::sin(x[kTheta]) * settings_.lateral_drift * dt;
        y[kPy] = y[kPy] + std::cos(x[kTheta]) * settings_.lateral_drift * dt;

        return y;

    }

} //namespace