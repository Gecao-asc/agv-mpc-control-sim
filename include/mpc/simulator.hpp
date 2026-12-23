#pragma once

#include "mpc/types.hpp"

#pragma once
#include "mpc/types.hpp"

namespace mpc {
    struct PlantSettings {
        double tau = 0.08; // actuator lag time constant (s)
        double gain = 1.0; // actuator gain
        double lateral_drift = 0.0; // body-frame lateral drift (m/s)
    };

    class Simulator {
        public:
            explicit Simulator(PlantSettings settings = {});
            State step(const State& x, const Control& u_cmd, double dt);
            void reset();
            Control actuator() const { return actuator_; }
        private:
            PlantSettings settings_;
            Control actuator_ = Control::Zero();
    };
} // namespace mpc