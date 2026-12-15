#include "mpc/dare.hpp"
#include <Eigen/Cholesky>   // ldlt() 在这里，光 Eigen/Core 不够
#include <algorithm>        // std::max（相对收敛判据）
#include <stdexcept>        // invalid_argument / runtime_error

namespace mpc{

    namespace {
         MatrixA riccatiStep(const MatrixA& A, const MatrixB& B,
                    const MatrixA& Q, const MatrixR& R,
                    const MatrixA& P) {
            const MatrixR S = R + B.transpose() * P * B;
            const MatrixK X = S.ldlt().solve(B.transpose() * P * A);
            const MatrixA P_next = Q + A.transpose() * P * A
                                    - A.transpose() * P * B * X;
            return 0.5 * (P_next + P_next.transpose());
    }}


    StageWeights defaultStageWeights(){

        StageWeights w;
        w.Q = MatrixA::Zero();
        w.Q.diagonal() << 1.0, 10.0, 3.0, 0.2, 0.1;

        w.R = MatrixR::Zero();
        w.R.diagonal() << 0.05, 0.02;

        return w;
    }

    MatrixK lqrGain(const MatrixA& A, const MatrixB& B,
        const MatrixA& P, const MatrixR& R){

        const MatrixR S = R + B.transpose() * P * B;
        const auto ldlt = S.ldlt();
        if (!ldlt.isPositive()) {
            throw std::invalid_argument("lqrGain: R + B^T P B is not positive definite");
        }
        return ldlt.solve(B.transpose() * P * A);
    }

    DareResult solveDare(const MatrixA& A, const MatrixB& B,
    const MatrixA& Q, const MatrixR& R, double tol, int max_iter){
        if (tol <= 0 || max_iter <= 0){
            throw std::invalid_argument("solveDare: tol and max_inter must be positive");
        }
        const auto R_decompose = R.ldlt();
        if(!R_decompose.isPositive()){
            throw std::invalid_argument("solveDare: R is not positive ");
        } 
        MatrixA P = Q;
        for (int it = 1; it <= max_iter; ++it) {
            const MatrixA P_next = riccatiStep(A, B, Q, R, P);
            const double diff = (P_next - P).norm();
            P = P_next;
            if (diff <= tol * std::max(1.0, P.norm())) {
                const double residual = (P - riccatiStep(A, B, Q, R, P)).norm();
                return {P, lqrGain(A, B, P, R), it, residual};
            }
        }
        throw std::runtime_error("solveDare: Riccati iteration did not converge");
    }
}
