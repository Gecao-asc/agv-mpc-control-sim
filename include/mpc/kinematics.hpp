#pragma once

#include "mpc/types.hpp"

namespace mpc {

// Euler 步进：位姿用步首 v/omega 推进，速度在步末更新
State stepEuler(const State& x, const Control& u, double dt);

// 精确弧积分步进：匀速圆弧的解析解，仿真真值用它
State stepExact(const State& x, const Control& u, double dt);

}  // namespace mpc