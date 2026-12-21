#include "mpc/qp_solver.hpp"
#include "mpc/qp_problem.hpp"    // maxConstraintViolation，量残差
#include <Eigen/Cholesky>        // ldlt
#include <Eigen/Eigenvalues>     // SelfAdjointEigenSolver，求步长 L
#include <Eigen/Sparse>          // 稀疏 triplet，喂 OSQP
#include <algorithm>             // std::clamp/max
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mpc{
    OsqpQpSolver::OsqpQpSolver(QpSolverSettings settings)
    : settings_(settings) {
        if (settings_.eps_abs <= 0.0 || settings_.eps_rel <= 0.0 ||
            settings_.max_iter <= 0 || settings_.pg_max_iter <= 0 ||
            settings_.pg_tol <= 0.0) {
            throw std::invalid_argument("OsqpQpSolver: invalid settings");
        }
    }

    void OsqpQpSolver::reset() {
        solver_.clearSolver();
        solver_.data()->clearHessianMatrix();
        solver_.data()->clearLinearConstraintsMatrix();
        initialized_ = false;
        num_vars_ = 0;
        num_constraints_ = 0;
        prev_x_.resize(0);
        prev_y_.resize(0);
    }

    QpResult OsqpQpSolver::solve(const Eigen::MatrixXd& H, const Eigen::VectorXd& f,
            const Eigen::MatrixXd& A,const Eigen::VectorXd& lower,
            const Eigen::VectorXd& upper,
            const std::optional<Eigen::VectorXd>& warm_start_x){

        const int n = static_cast<int>(H.rows());
        const int m = static_cast<int>(A.rows());
        if (H.cols() != n || f.size() != n || A.cols() != n ||
            lower.size() != m || upper.size() != m ||
            (warm_start_x.has_value() &&
            warm_start_x->size() != n)) {
            throw std::invalid_argument("OsqpQpSolver::solve: size mismatch");
        }
        
        f_ = f;
        lower_ = lower;
        upper_ = upper;
        for (int i = 0; i < m; ++i) {
            lower_(i) = std::max(lower_(i), -1e30);
            upper_(i) = std::min(upper_(i), 1e30);
        }

        std::vector<Eigen::Triplet<double>> h_triplets;
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                h_triplets.emplace_back(i, j, H(i, j));
            }
        }
        Eigen::SparseMatrix<double> h_sparse(n, n);
        h_sparse.setFromTriplets(h_triplets.begin(), h_triplets.end());

        std::vector<Eigen::Triplet<double>> a_triplets;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                a_triplets.emplace_back(i, j, A(i, j));
            }
        }
        Eigen::SparseMatrix<double> a_sparse(m, n);
        a_sparse.setFromTriplets(a_triplets.begin(), a_triplets.end());
        if (!initialized_ || n != num_vars_ || m != num_constraints_) {
            if (initialized_) {
                solver_.clearSolver();
            }
            solver_.settings()->setVerbosity(false);
            solver_.settings()->setWarmStart(settings_.warm_start);
            solver_.settings()->setPolish(settings_.polish);
            solver_.settings()->setAbsoluteTolerance(settings_.eps_abs);
            solver_.settings()->setRelativeTolerance(settings_.eps_rel);
            solver_.settings()->setMaxIteration(settings_.max_iter);

            solver_.data()->setNumberOfVariables(n);
            solver_.data()->setNumberOfConstraints(m);
            bool ok = solver_.data()->setHessianMatrix(h_sparse) &&
                    solver_.data()->setGradient(f_) &&
                    solver_.data()->setLinearConstraintsMatrix(a_sparse) &&
                    solver_.data()->setLowerBound(lower_) &&
                    solver_.data()->setUpperBound(upper_);
            if (!ok || !solver_.initSolver()) {
                QpResult result;
                result.status = QpStatus::kSolverError;
                return result;
            }
            initialized_ = true;
            num_vars_ = n;
            num_constraints_ = m;
            prev_x_.resize(0);
            prev_y_.resize(0);
        } else {
            if (!solver_.updateHessianMatrix(h_sparse) ||
                !solver_.updateGradient(f_) ||
                !solver_.updateLinearConstraintsMatrix(a_sparse) ||
                !solver_.updateBounds(lower_, upper_)) {
                QpResult result;
                result.status = QpStatus::kSolverError;
                return result;
            }
        }
        bool warm_started = false;
        if (settings_.warm_start) {
            if (warm_start_x.has_value()) {
                solver_.setPrimalVariable(*warm_start_x);
                if (prev_y_.size() == m) {
                    solver_.setDualVariable(prev_y_);
                }
                warm_started = true;
            } else if (prev_x_.size() == n && prev_y_.size() == m) {
                solver_.setWarmStart(prev_x_, prev_y_);
                warm_started = true;
            }
        }

        if (solver_.solveProblem() != OsqpEigen::ErrorExitFlag::NoError) {
            QpResult result;
            result.status = QpStatus::kSolverError;
            return result;
        }

        Eigen::VectorXd x = solver_.getSolution();
        Eigen::VectorXd y = solver_.getDualSolution();

        QpStatus status = QpStatus::kSolverError;
        switch (solver_.getStatus()) {
            case OsqpEigen::Status::Solved:
                status = QpStatus::kSolved;
                break;
            case OsqpEigen::Status::SolvedInaccurate:
                status = QpStatus::kSolvedInaccurate;
                break;
            case OsqpEigen::Status::PrimalInfeasible:
                status = QpStatus::kPrimalInfeasible;
                break;
            case OsqpEigen::Status::DualInfeasible:
                status = QpStatus::kDualInfeasible;
                break;
            case OsqpEigen::Status::MaxIterReached:
                status = QpStatus::kMaxIterReached;
                break;
            default:
                status = QpStatus::kSolverError;
                break;
        }

        if (status == QpStatus::kSolved ||
            status == QpStatus::kSolvedInaccurate ||
            status == QpStatus::kMaxIterReached) {
            prev_x_ = x;
            prev_y_ = y;
        }

        QpResult result;
        result.x = x;
        result.y = y;
        result.status = status;
        result.iterations = -1;
        result.objective = 0.5 * x.dot(H * x) + f.dot(x);
        result.primal_violation = maxConstraintViolation(A, x, lower, upper);
        Eigen::VectorXd dual_residual_vec = H * x + f + A.transpose() * y;
        result.dual_residual = dual_residual_vec.lpNorm<Eigen::Infinity>();
        result.warm_started = warm_started;
        return result;
        }
    
    QpResult solveProjectedGradient(
        const Eigen::MatrixXd& H, const Eigen::VectorXd& f,
        const Eigen::MatrixXd& A, const Eigen::VectorXd& lower,
        const Eigen::VectorXd& upper, const QpSolverSettings& settings){

        const int n = static_cast<int>(H.rows());
        const int m = static_cast<int>(A.rows());
        if (H.cols() != n || f.size() != n || A.cols() != n ||
            lower.size() != m || upper.size() != m) {
            throw std::invalid_argument(
                "solveProjectedGradient: size mismatch");
        }
        if (settings.eps_abs <= 0.0 || settings.eps_rel <= 0.0 ||
            settings.max_iter <= 0 || settings.pg_max_iter <= 0 ||
            settings.pg_tol <= 0.0) {
            throw std::invalid_argument(
                "solveProjectedGradient: invalid settings");
        }

        const auto ldlt = H.ldlt();
        if (!ldlt.isPositive()){
            throw std::runtime_error("solverProjectedGradient: H is not positive definite");
        } 
        Eigen::MatrixXd W = ldlt.solve(A.transpose());

        Eigen::MatrixXd Mmat = A * W;
        Mmat = 0.5 * (Mmat + Mmat.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(
            Mmat.selfadjointView<Eigen::Lower>());
        if (eig.info() != Eigen::Success) {
            throw std::runtime_error(
                "solveProjectedGradient: eigenvalue solver failed");
        }
        double L = eig.eigenvalues().maxCoeff();
        if (L <= 0.0) {
            L = 1.0;
        }
        const double step = 1.0 / L;
        Eigen::VectorXd y = Eigen::VectorXd::Zero(m);
        Eigen::VectorXd w = y;
        double t = 1.0;
        QpStatus status = QpStatus::kMaxIterReached;
        int iterations = 0;

        for (int iter = 1; iter <= settings.pg_max_iter; ++iter) {
            iterations = iter;
            Eigen::VectorXd x_w = -ldlt.solve(f + A.transpose() * w);
            Eigen::VectorXd v = w + step * (A * x_w);
            Eigen::VectorXd clamped =
                (v / step).cwiseMax(lower).cwiseMin(upper);
            Eigen::VectorXd y_new = v - step * clamped;

            Eigen::VectorXd diff = w - y_new;
            const double grad_map_norm =
                diff.lpNorm<Eigen::Infinity>() / step;

            const double t_new = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
            Eigen::VectorXd w_new = y_new + ((t - 1.0) / t_new) * (y_new - y);
            bool restarted = false;
            if ((w_new - y_new).dot(y_new - y) > 0.0) {
                w_new = y_new;
                restarted = true;
            }
            y = y_new;
            w = w_new;
            t = restarted ? 1.0 : t_new;

            if (grad_map_norm < settings.pg_tol) {
                status = QpStatus::kSolved;
                break;
            }
        }

        Eigen::VectorXd x = -ldlt.solve(f + A.transpose() * y);

        QpResult result;
        result.x = x;
        result.y = y;
        result.status = status;
        result.iterations = iterations;
        result.objective = 0.5 * x.dot(H * x) + f.dot(x);
        result.primal_violation = maxConstraintViolation(A, x, lower, upper);
        Eigen::VectorXd dual_residual_vec = H * x + f + A.transpose() * y;
        result.dual_residual = dual_residual_vec.lpNorm<Eigen::Infinity>();
        result.warm_started = false;
        return result;

    }

    Eigen::VectorXd shiftControlSequence(const Eigen::VectorXd& U, int control_blocks){

        if (control_blocks < 1 || U.size() != 2 * control_blocks){
            throw std::invalid_argument("shiftControlSequence: size mismatch");
        }
        Eigen::VectorXd out = Eigen::VectorXd::Zero(U.size());
        for (int j = 0; j < control_blocks; j++){
            int src = std::min(j+1, control_blocks-1);
            out.segment<2>(2*j) = U.segment<2>(2*src);
        }
        return out;
    }


}