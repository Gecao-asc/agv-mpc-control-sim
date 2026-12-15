#pragma once

#include "mpc/linearization.hpp"   // MatrixA / MatrixB
#include "mpc/types.hpp"           // kNx / kNu

namespace mpc {

    using MatrixR = Eigen::Matrix<double, kNu, kNu>;
    using MatrixK = Eigen::Matrix<double, kNu, kNx>;

    struct StageWeights {
        MatrixA Q;
        MatrixR R;};

    StageWeights defaultStageWeights();

    struct DareResult {
        MatrixA P;
        MatrixK K;
        int iterations;
        double residual;
    };

    DareResult solveDare(const MatrixA& A, const MatrixB& B,
    const MatrixA& Q, const MatrixR& R,
    double tol = 1e-10, int max_iter = 10000);

    MatrixK lqrGain(const MatrixA& A, const MatrixB& B,
    const MatrixA& P, const MatrixR& R);

}  // namespace mpc