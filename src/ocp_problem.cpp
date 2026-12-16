#include "mpc/ocp_problem.hpp"
#include <Eigen/Cholesky>   // ldlt，无约束解用
#include <algorithm>        // std::min，hold 规则取 min(k, M-1)
#include <stdexcept>        // invalid_argument / runtime_error

namespace mpc{
     CondensedOcp condenseOcp(const OcpProblem& prob){
        const int N = static_cast<int>(prob.stages.size());
        if (N < 1 || prob.control_M > N || prob.control_M < 1){
            throw std::invalid_argument("condenseOcp: N < 1 or control_M < 1 or control_M > N ");
        }
        if (static_cast<int>(prob.u_ref.size()) != N || static_cast<int>(prob.refs.size()) != N + 1){
            throw std::invalid_argument("condenseOcp:the size of u_ref and refs are wrong");
        }
        const int M = prob.control_M;
        Eigen::MatrixXd Phi = Eigen::MatrixXd::Zero(kNx * N, kNx);
        Eigen::MatrixXd S = Eigen::MatrixXd::Zero(kNx * N, kNu * M);
        Eigen::VectorXd d = Eigen::VectorXd::Zero(kNx * N);

        MatrixA Phi_cur = MatrixA::Identity();
        Eigen::MatrixXd S_cur = Eigen::MatrixXd::Zero(kNx, kNu * M);
        State d_cur = State::Zero();

        for (int k = 0; k < N; k++){
            const MatrixA Phi_next = prob.stages[k].A * Phi_cur;
            Eigen::MatrixXd S_next = prob.stages[k].A * S_cur;
            const int j = std::min(k, M - 1);
            S_next.block(0, kNu * j, kNx, kNu) += prob.stages[k].B;
            const State d_next = prob.stages[k].A * d_cur + prob.stages[k].g;

            Phi.block(kNx * k, 0, kNx, kNx) = Phi_next;
            S.block(kNx * k, 0, kNx, kNu * M) = S_next;
            d.segment<kNx>(kNx * k) = d_next;

            Phi_cur = Phi_next;
            S_cur = S_next;
            d_cur = d_next;
        }

        Eigen::MatrixXd Qbar = Eigen::MatrixXd::Zero(kNx * N, kNx * N);
        for (int i = 0; i < N; ++i) {
            Qbar.block(kNx * i, kNx * i, kNx, kNx) =
                (i == N - 1 ? prob.terminal_P : prob.weights.Q);
        }

        Eigen::MatrixXd Rbar = Eigen::MatrixXd::Zero(kNu * M, kNu * M);
        for (int j = 0; j < M; ++j) {
            const int count = (j == M - 1 ? N - M + 1 : 1);
            Rbar.block(kNu * j, kNu * j, kNu, kNu) = count * prob.weights.R;
        }

        Eigen::MatrixXd H = 2.0 * (S.transpose() * Qbar * S + Rbar);
        H = 0.5 * (H + H.transpose());
        Eigen::MatrixXd grad_map   = 2.0 * S.transpose() * Qbar * Phi;
        Eigen::VectorXd grad_const = 2.0 * S.transpose() * Qbar * d;

        MatrixA const_quad = prob.weights.Q + Phi.transpose() * Qbar * Phi;
        const_quad = 0.5 * (const_quad + const_quad.transpose());
        State const_lin = 2.0 * Phi.transpose() * Qbar * d;
        double const0 = d.dot(Qbar * d);

        CondensedOcp cond;
        cond.horizon_N = N;
        cond.control_M = M;
        cond.Phi = Phi;
        cond.S = S;
        cond.d = d;
        cond.H = H;
        cond.grad_map = grad_map;
        cond.grad_const = grad_const;
        cond.const_quad = const_quad;
        cond.const_lin = const_lin;
        cond.const0 = const0;
        cond.u_ref = prob.u_ref;
        cond.refs = prob.refs;
        return cond;
     }

    Eigen::VectorXd predictStacked(const CondensedOcp& cond,const State& e0,const Eigen::VectorXd& U) {
        if (U.size() != kNu * cond.control_M) {
            throw std::invalid_argument("predictStacked: U size mismatch");
        }
        return cond.Phi * e0 + cond.S * U + cond.d;
    }

    Eigen::VectorXd qpGradient(const CondensedOcp& cond, const State& e0) {
        return cond.grad_map * e0 + cond.grad_const;
    }

    double qpCost(const CondensedOcp& cond, const State& e0,
                const Eigen::VectorXd& U) {
        if (U.size() != kNu * cond.control_M) {
            throw std::invalid_argument("qpCost: U size mismatch");
        }
        const Eigen::VectorXd f = qpGradient(cond, e0);
        const double c = e0.dot(cond.const_quad * e0) + cond.const_lin.dot(e0) + cond.const0;
        return 0.5 * U.dot(cond.H * U) + f.dot(U) + c;
    }

    Eigen::VectorXd solveUnconstrained(const CondensedOcp& cond,const State& e0){
        const Eigen::VectorXd f = qpGradient(cond, e0);
        const auto ldlt = cond.H.ldlt();
        if (!ldlt.isPositive()) {
            throw std::runtime_error("solveUnconstrained: H is not positive definite");
        }
    return ldlt.solve(-f);
    }

    Control expandControl(const CondensedOcp& cond,const Eigen::VectorXd& U, int k){
        if (U.size() != kNu * cond.control_M){
            throw std::invalid_argument("expandControl: U size mismatch");
        }
        if (k < 0 || k >= cond.horizon_N){
            throw std::invalid_argument("expandControl:the range of k is wrong");
        }
        return U.segment<kNu>(kNu * std::min(k, cond.control_M - 1));
    }
}