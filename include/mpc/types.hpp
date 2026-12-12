#pragma once

#include <cmath>

#include <Eigen/Dense>

namespace mpc {

// 状态维度与控制维度（x 5 维，u 2 维）
inline constexpr int kNx = 5;
inline constexpr int kNu = 2;

// 状态 x = [px, py, theta, v, omega]，控制 u = [a, alpha]
using State = Eigen::Matrix<double, kNx, 1>;
using Control = Eigen::Matrix<double, kNu, 1>;

// 状态/控制分量索引：以后写 x[kTheta]，不写 x[2]
inline constexpr int kPx = 0;
inline constexpr int kPy = 1;
inline constexpr int kTheta = 2;
inline constexpr int kV = 3;
inline constexpr int kOmega = 4;
inline constexpr int kA = 0;
inline constexpr int kAlpha = 1;

inline constexpr double kPi = 3.14159265358979323846;

// 把角度包到 (-pi, pi]：+pi 保留，-pi 映射到 +pi
inline double wrapAngle(double angle) {
  double a = std::fmod(angle + kPi, 2.0 * kPi);
  if (a <= 0.0) {
    a += 2.0 * kPi;
  }
  return a - kPi;
}

}  // namespace mpc;

