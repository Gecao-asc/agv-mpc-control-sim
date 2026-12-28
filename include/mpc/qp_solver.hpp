#pragma once
#include <Eigen/Core>            // MatrixXd/VectorXd
#include <OsqpEigen/OsqpEigen.h> // OsqpEigen::Solver（类成员要用）
#include <optional>              // std::optional，可选热启动

namespace mpc{
    enum class QpStatus {
        kSolved,
        kSolvedInaccurate,
        kPrimalInfeasible,
        kDualInfeasible,
        kMaxIterReached,
        kSolverError,
    };

    enum class QpBackend {
        kOsqp,
        kProjectedGradient,
    };

    struct QpSolverSettings {
        QpBackend backend = QpBackend::kOsqp;
        double eps_abs = 1e-7;
        double eps_rel = 1e-7;
        int max_iter = 4000;
        bool polish = true;
        bool warm_start = true;
        int pg_max_iter = 5000;
        double pg_tol = 1e-9;
    };

    struct QpResult {
            Eigen::VectorXd x;
            Eigen::VectorXd y;
            QpStatus status = QpStatus::kSolverError;
            int iterations = -1; // -1: backend does not expose it (OSQP)
            double objective = 0.0;
            double primal_violation = 0.0;
            double dual_residual = 0.0;
            bool warm_started = false;
    };

    class OsqpQpSolver {
        public:
            explicit OsqpQpSolver(QpSolverSettings settings = {});
            OsqpQpSolver(const OsqpQpSolver&) = delete;
            OsqpQpSolver& operator=(const OsqpQpSolver&) = delete;
            OsqpQpSolver(OsqpQpSolver&&) = delete;
            OsqpQpSolver& operator=(OsqpQpSolver&&) = delete;
            QpResult solve(const Eigen::MatrixXd& H, const Eigen::VectorXd& f,
            const Eigen::MatrixXd& A,const Eigen::VectorXd& lower,
            const Eigen::VectorXd& upper,const std::optional<Eigen::VectorXd>& warm_start_x = std::nullopt);
            void reset();
        private:
            QpSolverSettings settings_;
            OsqpEigen::Solver solver_;
            bool initialized_ = false;
            int num_vars_ = 0;
            int num_constraints_ = 0;
            Eigen::VectorXd f_; // owned copies: osqp-eigen stores
            Eigen::VectorXd lower_; // pointers into these on update
            Eigen::VectorXd upper_;
            Eigen::VectorXd prev_x_;
            Eigen::VectorXd prev_y_;
    };
    QpResult solveProjectedGradient(
        const Eigen::MatrixXd& H, const Eigen::VectorXd& f,
        const Eigen::MatrixXd& A, const Eigen::VectorXd& lower,
        const Eigen::VectorXd& upper,
        const QpSolverSettings& settings = {});

    Eigen::VectorXd shiftControlSequence(const Eigen::VectorXd& U,
        int control_blocks);
}