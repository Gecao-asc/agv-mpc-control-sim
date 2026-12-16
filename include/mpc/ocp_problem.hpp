#pragma once

#include "mpc/types.hpp"          // State/Control/kNx/kNu
#include "mpc/linearization.hpp"  // Linearization（A/B/g）
#include "mpc/dare.hpp"           // StageWeights（Q/R）
#include "mpc/reference.hpp"      // RefPoint
#include <Eigen/Core>             // 动态尺寸矩阵 MatrixXd/VectorXd
#include <vector>                 // std::vector 存各阶段数据

namespace mpc {
    struct OcpProblem {
        std::vector<Linearization> stages; // size N
        std::vector<Control> u_ref; // size N
        std::vector<RefPoint> refs; // size N + 1
        StageWeights weights;
        MatrixA terminal_P;
        int control_M = 5;
    };
    struct CondensedOcp {
        int horizon_N = 0;
        int control_M = 0;
        Eigen::MatrixXd Phi; // 5N x 5
        Eigen::MatrixXd S; // 5N x 2MEigen::VectorXd d; // 5N
        Eigen::VectorXd d;          // 5N
        Eigen::MatrixXd H; // 2M x 2M, J = 0.5 U^T H U + f^T U + c
        Eigen::MatrixXd grad_map; // 2M x 5, f = grad_map * e0 + grad_const
        Eigen::VectorXd grad_const; // 2M
        MatrixA const_quad; // c = e0^T const_quad e0 + const_lin^T e0 + const0
        State const_lin;
        double const0 = 0.0;
        std::vector<Control> u_ref; // kept for D7 bound assembly
        std::vector<RefPoint> refs; // kept for D7 bound assembly
    };
    CondensedOcp condenseOcp(const OcpProblem& prob);
    Eigen::VectorXd predictStacked(const CondensedOcp& cond,const State& e0,const Eigen::VectorXd& U);
    Eigen::VectorXd qpGradient(const CondensedOcp& cond, const State& e0);
    double qpCost(const CondensedOcp& cond, const State& e0,const Eigen::VectorXd& U);
    Eigen::VectorXd solveUnconstrained(const CondensedOcp& cond,const State& e0);
    Control expandControl(const CondensedOcp& cond,const Eigen::VectorXd& U, int k);
}