#include "mpc/qp_problem.hpp"
#include <Eigen/Cholesky>       // ldlt，缩放后无约束解
#include <Eigen/Eigenvalues>    // SelfAdjointEigenSolver，条件数
#include <algorithm>            // std::min/max
#include <cmath>                // std::sqrt，缩放开方
#include <stdexcept>
#include <limits>

namespace mpc{
    QpConstraints assembleConstraints(const CondensedOcp& cond,
        const MpcConfig& cfg,bool enable_corridor){
            const int N = cond.horizon_N;
            const int M = cond.control_M;
            if(N < 1 || M < 1 || M > N){
                throw std::invalid_argument("assembleConstraints:M and N is out of range");
            }
            if(cond.u_ref.size() != N || cond.refs.size() != N + 1){
                throw std::invalid_argument("assembleConstraints:u_ref and refs is out of range");
            }
            if(cfg.v_max <= 0 || cfg.omega_max <= 0 || cfg.a_max <= 0
              || cfg.alpha_max <= 0){
                throw std::invalid_argument("assembleConstraints:parameter invald");
            }

            int corridor_rows = 0;
            if (enable_corridor) {
                for (int k = 1; k <= N; ++k) {
                    if (cond.refs[k].corridor < 0.0) {
                        throw std::invalid_argument("assembleConstraints: negative corridor");
                    }
                    if (cond.refs[k].corridor > 0.0) {
                        ++corridor_rows;
                    }
                }
            }
            const int R = 2*N + 2*N + corridor_rows;
            Eigen::MatrixXd A = Eigen::MatrixXd::Zero(R, kNu * M);
            Eigen::VectorXd lower_const = Eigen::VectorXd::Zero(R);
            Eigen::VectorXd upper_const = Eigen::VectorXd::Zero(R);
            Eigen::MatrixXd lower_map = Eigen::MatrixXd::Zero(R, kNx);
            Eigen::MatrixXd upper_map = Eigen::MatrixXd::Zero(R, kNx);

            int r = 0;
            for (int k = 0; k < N; ++k) {
                const int j = std::min(k, M - 1);
                const double lims[kNu] = {cfg.a_max, cfg.alpha_max};
                for (int comp = 0; comp < kNu; ++comp) {
                    A(r, kNu * j + comp) = 1.0;
                    lower_const(r) = -lims[comp] - cond.u_ref[k][comp];
                    upper_const(r) =  lims[comp] - cond.u_ref[k][comp];
                    ++r;
                }
            }

            auto addStateRow = [&](int c, int k, double ref, double lim) {
                const int sr = kNx * (k - 1) + c;
                A.row(r) = cond.S.row(sr);
                lower_const(r) = -lim - ref - cond.d[sr];
                upper_const(r) =  lim - ref - cond.d[sr];
                lower_map.row(r) = -cond.Phi.row(sr);
                upper_map.row(r) = -cond.Phi.row(sr);
                ++r;
            };

            for (int k = 1; k <= N; ++k) {
                addStateRow(kV, k, cond.refs[k].v_ref, cfg.v_max);
            }
            for (int k = 1; k <= N; ++k) {
                addStateRow(kOmega, k, cond.refs[k].omega_ref, cfg.omega_max);
            }
            if (enable_corridor) {
                for (int k = 1; k <= N; ++k) {
                    if (cond.refs[k].corridor > 0.0) {
                        addStateRow(kPy, k, 0.0, cond.refs[k].corridor);
                    }
                }
            }

        QpConstraints m;
        m.A = A; 
        m.lower_const = lower_const; 
        m.upper_const = upper_const; 
        m.lower_map = lower_map; 
        m.upper_map = upper_map; 
        m.input_rows = 2*N;
        m.velocity_rows = 2*N;
        m.corridor_rows = corridor_rows;

        return m;

    }

    QpBounds evaluateBounds(const QpConstraints& cons, const State& e0){
        Eigen::VectorXd lower = cons.lower_const + cons.lower_map * e0;
        Eigen::VectorXd upper = cons.upper_const + cons.upper_map * e0;
        return {lower, upper};
    }

    double maxConstraintViolation(const Eigen::MatrixXd& A,
                                  const Eigen::VectorXd& U,
                                  const Eigen::VectorXd& lower,
                                  const Eigen::VectorXd& upper) {
        if (A.cols() != U.size() || lower.size() != A.rows() ||
            upper.size() != A.rows()) {
            throw std::invalid_argument("maxConstraintViolation: size mismatch");
        }
        const Eigen::VectorXd AU = A * U;
        double violation = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < A.rows(); ++i) {
            violation = std::max(violation, lower[i] - AU[i]);
            violation = std::max(violation, AU[i] - upper[i]);
        }
        return violation;
    }

    ScaledQp scaleQp(const Eigen::MatrixXd& H, const Eigen::VectorXd& f,
                 const Eigen::MatrixXd& A,
                 const Eigen::VectorXd& lower,
                 const Eigen::VectorXd& upper) {
        const int n = static_cast<int>(H.rows());
        if (H.cols() != n || f.size() != n || A.cols() != n ||
            lower.size() != A.rows() || upper.size() != A.rows()) {
            throw std::invalid_argument("scaleQp: size mismatch");
        }
        Eigen::VectorXd s(n);
        for (int i = 0; i < n; ++i) {
            if (H(i, i) <= 0.0) {
                throw std::invalid_argument("scaleQp: H diagonal must be positive");
            }
            s[i] = 1.0 / std::sqrt(H(i, i));
        }
        ScaledQp scaled;
        scaled.H = s.asDiagonal() * H * s.asDiagonal();
        scaled.f = s.cwiseProduct(f);
        scaled.A = A * s.asDiagonal();
        scaled.lower = lower;
        scaled.upper = upper;
        scaled.scale = s;
        return scaled;
    }

    Eigen::VectorXd unscaleSolution(const ScaledQp& scaled,
                                    const Eigen::VectorXd& z) {
        if (z.size() != scaled.scale.size()) {
            throw std::invalid_argument("unscaleSolution: size mismatch");
        }
        return scaled.scale.cwiseProduct(z);
    }

    Eigen::VectorXd solveUnconstrainedQp(const Eigen::MatrixXd& H,const Eigen::VectorXd& f){
        const int n = static_cast<int>(H.rows());
        if (H.cols() != n || f.size() != n) {
            throw std::invalid_argument("solveUnconstrainedQp: size mismatch");
        }
        const auto ldlt = H.ldlt();
        if(!ldlt.isPositive()){
            throw std::runtime_error("solveUnconstrained: H is not positive definite");
        }
        return ldlt.solve(-f);
    }
    
    double hessianCondition(const Eigen::MatrixXd& H){
        const int n = static_cast<int>(H.rows());
        if (H.cols() != n){
            throw std::invalid_argument("hessianCondition: size mismatch");
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
        H.selfadjointView<Eigen::Lower>());
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("hessianCondition: eigenvalue solver failed");
        }

        const Eigen::VectorXd evals = solver.eigenvalues();
        const double lambda_min = evals.minCoeff();
        const double lambda_max = evals.maxCoeff();
        if (lambda_min <= 0.0) {
            throw std::runtime_error("hessianCondition: H is not positive definite");
        }

        return lambda_max / lambda_min;
    }
}