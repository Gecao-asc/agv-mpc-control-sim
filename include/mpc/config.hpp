#pragma once

#include "mpc/types.hpp"

namespace mpc {

struct MpcConfig {
    double dt = 0.05; // 控制周期 20 Hz
    int horizon_N = 20; // 预测时域 20 步 = 1.0 s
    int control_M = 5; // 自由控制步数，之后保持末值
    double v_max = 1.0; // m/s
    double omega_max = 1.5; // rad/s
    double a_max = 0.8; // m/s^2
    double alpha_max = 3.0; // rad/s^2
    double tau = 0.08; // 执行器一阶滞后时间常数 (s)
    double ds_ref = 0.05; // 弧长重采样间距 (m)
    double a_lat_max = 0.5; // 曲率限速的横向加速度上限 (m/s^2)
    double robot_radius = 0.25; // AGV 外接圆半径 (m)
    double corridor_margin = 0.05; // 走廊界安全裕度 (m)
    double corridor_min = 0.02; // 走廊半宽下限 (m)
};

inline bool validateConfig(const MpcConfig& cfg) {
  if (cfg.dt <= 0.0) return false;
  if (cfg.control_M < 1) return false;
  if (cfg.horizon_N < cfg.control_M) return false;
  if (cfg.v_max <= 0.0 || cfg.omega_max <= 0.0 || cfg.a_max <= 0.0 || cfg.alpha_max <= 0.0) {
    return false;
  }
  if (cfg.tau < 0.0) return false;
  if (cfg.ds_ref <= 0.0) return false;
  if (cfg.a_lat_max <= 0.0) return false;
  if (cfg.robot_radius < 0.0) return false;
  if (cfg.corridor_margin < 0.0) return false;
  if (cfg.corridor_min <= 0.0) return false;
  return true;
}
}