// D1 smoke tests: Eigen solves a known system, fixed-size matrices
// behave, and OSQP (via osqp-eigen) solves a tiny QP with a known
// answer. If these three pass, the whole toolchain is healthy.

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <OsqpEigen/OsqpEigen.h>
#include <gtest/gtest.h>

TEST(Smoke, EigenSolvesKnownSystem) {
  Eigen::Matrix2d a;
  a << 2.0, 1.0,
       1.0, 3.0;
  Eigen::Vector2d b(5.0, 10.0);
  Eigen::Vector2d x = a.colPivHouseholderQr().solve(b);
  EXPECT_NEAR(x(0), 1.0, 1e-9);
  EXPECT_NEAR(x(1), 3.0, 1e-9);
}

TEST(Smoke, EigenFixedSizeStateVector) {
  // The MPC state is 5-dimensional: [px, py, theta, v, omega].
  Eigen::Matrix<double, 5, 1> state;
  state << 1.0, 2.0, 0.5, 0.8, -0.3;
  Eigen::Matrix<double, 5, 5> identity =
      Eigen::Matrix<double, 5, 5>::Identity();
  Eigen::Matrix<double, 5, 1> same = identity * state;
  EXPECT_NEAR(same(2), 0.5, 1e-12);
  EXPECT_NEAR(same(4), -0.3, 1e-12);
}

TEST(Smoke, OsqpEigenSolvesTinyQp) {
  // min  0.5 * (x0^2 + x1^2) - x0 - x1
  // s.t. 0.5 <= xi <= 2.0
  // Unconstrained optimum is (1, 1), inside the bounds -> answer (1, 1).
  OsqpEigen::Solver solver;
  solver.settings()->setVerbosity(false);
  solver.settings()->setWarmStart(true);

  solver.data()->setNumberOfVariables(2);
  solver.data()->setNumberOfConstraints(2);

  Eigen::SparseMatrix<double> hessian(2, 2);
  hessian.insert(0, 0) = 1.0;
  hessian.insert(1, 1) = 1.0;
  Eigen::VectorXd gradient(2);
  gradient << -1.0, -1.0;

  Eigen::SparseMatrix<double> constraints(2, 2);
  constraints.insert(0, 0) = 1.0;
  constraints.insert(1, 1) = 1.0;
  Eigen::VectorXd lower(2);
  lower << 0.5, 0.5;
  Eigen::VectorXd upper(2);
  upper << 2.0, 2.0;

  ASSERT_TRUE(solver.data()->setHessianMatrix(hessian));
  ASSERT_TRUE(solver.data()->setGradient(gradient));
  ASSERT_TRUE(solver.data()->setLinearConstraintsMatrix(constraints));
  ASSERT_TRUE(solver.data()->setLowerBound(lower));
  ASSERT_TRUE(solver.data()->setUpperBound(upper));
  ASSERT_TRUE(solver.initSolver());

  ASSERT_EQ(solver.solveProblem(), OsqpEigen::ErrorExitFlag::NoError);
  Eigen::VectorXd solution = solver.getSolution();
  EXPECT_NEAR(solution(0), 1.0, 1e-4);
  EXPECT_NEAR(solution(1), 1.0, 1e-4);
}
