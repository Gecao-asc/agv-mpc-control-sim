#include "mpc/linearization.hpp"
#include "mpc/kinematics.hpp"

#include <cmath>
#include <stdexcept>

namespace mpc{
    State errorState(const State& x, const RefPoint& ref){
        const double dx = x[kPx] - ref.x;
        const double dy = x[kPy] - ref.y;
        const double c = std::cos(ref.theta);
        const double s = std::sin(ref.theta);

        State e;
        e[kPx] = c * dx + s * dy;
        e[kPy] = -s * dx + c * dy;
        e[kTheta] = wrapAngle(x[kTheta] - ref.theta);
        e[kV] = x[kV] - ref.v_ref;
        e[kOmega] = x[kOmega] - ref.omega_ref;

        return e;
    }

    State stateFromError(const State& e, const RefPoint& ref){
        const double c = std::cos(ref.theta);
        const double s = std::sin(ref.theta);

        State x;
        x[kPx] = ref.x + c * e[kPx] - s * e[kPy];
        x[kPy] = ref.y + c * e[kPy] + s * e[kPx];
        x[kTheta] = wrapAngle(ref.theta + e[kTheta]);
        x[kV] = e[kV] + ref.v_ref;
        x[kOmega] = e[kOmega] + ref.omega_ref;

        return x;
    }

    State stepErrorEuler(const State& e, const Control& du, const RefPoint& ref, const RefPoint& ref_next,
    const Control& u_ref, double dt){
        if (dt <= 0){
            throw std::invalid_argument("stepErrorEuler: dt must be positive");
        }

        const State x = stateFromError(e, ref);
        const Control u = u_ref + du;
        const State x_next = stepEuler(x, u, dt);
        
        return errorState(x_next, ref_next);
    }

    Linearization linearizeError(const RefPoint& ref, const RefPoint& ref_next,const Control& u_ref, double dt){
        if (dt <= 0){
            throw std::invalid_argument("linearizeError: dt must be positive");
        }
        const double delta = wrapAngle(ref_next.theta - ref.theta);
        const double c = std::cos(delta);
        const double s = std::sin(delta);
        const double vr = ref.v_ref;

        MatrixA A = MatrixA::Zero();
        A(0, 0) = c;
        A(0, 1) = s;
        A(0, 2) = vr * dt * s;
        A(0, 3) = dt * c;
        A(1, 0) = -s;
        A(1, 1) = c;
        A(1, 2) = vr * dt * c;
        A(1, 3) = -dt * s;
        A(2, 2) = 1.0;
        A(2, 4) = dt;
        A(3, 3) = 1.0;
        A(4, 4) = 1.0;

        MatrixB B = MatrixB::Zero();
        B(3, 0) = dt;
        B(4, 1) = dt;
        
        State g = stepErrorEuler(State::Zero(), Control::Zero(), ref, ref_next, u_ref, dt); 

        return {A, B, g};
    }

}