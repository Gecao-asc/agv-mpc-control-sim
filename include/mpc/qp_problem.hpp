#pragma once
#include "mpc/types.hpp"        // State/kNx
#include "mpc/config.hpp"       // MpcConfig（限值参数）
#include "mpc/ocp_problem.hpp"  // CondensedOcp（D6 的凝聚结果）
#include <Eigen/Core>           // MatrixXd/VectorXd

namespace mpc{
    struct QpConstraints {
        Eigen::MatrixXd A; // rows x 2M, l <= A U <= u
        Eigen::VectorXd lower_const; // rows
        Eigen::VectorXd upper_const; // rows
        Eigen::MatrixXd lower_map; // rows x kNx, lower = const + map e0
        Eigen::MatrixXd upper_map; // rows x kNx
        int input_rows = 0;
        int velocity_rows = 0;
        int corridor_rows = 0;
    };

    struct QpBounds {
        Eigen::VectorXd lower;
        Eigen::VectorXd upper;
    };

    struct ScaledQp {
        Eigen::MatrixXd H; // D H D, unit diagonal
        Eigen::VectorXd f; // D f
        Eigen::MatrixXd A; // A D
        Eigen::VectorXd lower; // unchanged
        Eigen::VectorXd upper; // unchanged
        Eigen::VectorXd scale; // s, U = s .* z
    };

    QpConstraints assembleConstraints(const CondensedOcp& cond,
        const MpcConfig& cfg,bool enable_corridor = true);

    QpBounds evaluateBounds(const QpConstraints& cons, const State& e0);

    double maxConstraintViolation(const Eigen::MatrixXd& A,const Eigen::VectorXd& U,
        const Eigen::VectorXd& lower,const Eigen::VectorXd& upper);

    ScaledQp scaleQp(const Eigen::MatrixXd& H, const Eigen::VectorXd& f,const Eigen::MatrixXd& A,
        const Eigen::VectorXd& lower,const Eigen::VectorXd& upper);

    Eigen::VectorXd unscaleSolution(const ScaledQp& scaled,const Eigen::VectorXd& z);

    Eigen::VectorXd solveUnconstrainedQp(const Eigen::MatrixXd& H,const Eigen::VectorXd& f);
    
    double hessianCondition(const Eigen::MatrixXd& H);
}