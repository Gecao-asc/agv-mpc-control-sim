#include "mpc/kinematics.hpp"

#include <cmath>

namespace mpc {

State stepEuler(const State& x, const Control& u, double dt) {
  State x_copy = x;
  
  x_copy[kPx] = x[kPx] + x[kV] * std::cos(x[kTheta]) * dt;
  x_copy[kPy] = x[kPy] + x[kV] * std::sin(x[kTheta]) * dt;
  x_copy[kTheta] = wrapAngle(x[kTheta] + x[kOmega] * dt);
  x_copy[kV] = x[kV] + u[kA] * dt;
  x_copy[kOmega] = x[kOmega] + u[kAlpha] * dt;

  return x_copy;
}

State stepExact(const State& x, const Control& u, double dt) {
  double theta_new;
  State x_copy = x;
  theta_new = x[kTheta] + x[kOmega] * dt;
  if(std::abs(x[kOmega]) < 1e-6){
     x_copy[kPx] = x[kPx] + x[kV] * std::cos(x[kTheta]) * dt;
     x_copy[kPy] = x[kPy] + x[kV] * std::sin(x[kTheta]) * dt;
  }
  else{
     x_copy[kPx] = x[kPx] + (x[kV] / x[kOmega]) * (std::sin(theta_new) - std::sin(x[kTheta]));
     x_copy[kPy] = x[kPy] + (x[kV] / x[kOmega]) * (std::cos(x[kTheta]) - std::cos(theta_new));
  }
  x_copy[kTheta] = wrapAngle(theta_new);
  x_copy[kV] = x[kV] + u[kA] * dt;
  x_copy[kOmega] = x[kOmega] + u[kAlpha] * dt;

  return x_copy;
}

}  // namespace mpc