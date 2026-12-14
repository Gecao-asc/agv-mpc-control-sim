#pragma once

#include "mpc/types.hpp"
#include "mpc/reference.hpp"

namespace mpc { 
    using MatrixA = Eigen::Matrix<double, kNx, kNx>;
    using MatrixB = Eigen::Matrix<double, kNx, kNu>;
    struct Linearization {
        MatrixA A;
        MatrixB B;
        State g;
    };
    State errorState(const State& x, const RefPoint& ref);
    State stateFromError(const State& e, const RefPoint& ref);
    State stepErrorEuler(const State& e, const Control& du, const RefPoint& ref, const RefPoint& ref_next,
    const Control& u_ref, double dt);
    Linearization linearizeError(const RefPoint& ref, const RefPoint& ref_next,const Control& u_ref, double dt);
 } //namespace mpc