// D6 acceptance tests: stage-wise OCP assembly + condensing to a dense QP
//   J(U) = 0.5 * U^T H U + f(e0)^T U + c(e0),
// checked against the stage-wise rollout / stage-cost sum (the definition),
// finite-difference gradients, and the D5 LQR gain.
// Save as tests/test_condensing.cpp. Interfaces per 9-1_D6_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "mpc/dare.hpp"
#include "mpc/kinematics.hpp"
#include "mpc/linearization.hpp"
#include "mpc/ocp_problem.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

const double kDt = 0.05;

mpc::RefPoint makeRef(double x, double y, double theta, double v,
                      double omega) {
  mpc::RefPoint r;
  r.x = x;
  r.y = y;
  r.theta = theta;
  r.v_ref = v;
  r.omega_ref = omega;
  return r;
}

mpc::RefPoint consistentNext(const mpc::RefPoint& r,
                             const mpc::Control& u_ref, double dt) {
  mpc::State xr;
  xr << r.x, r.y, r.theta, r.v_ref, r.omega_ref;
  const mpc::State xn = mpc::stepEuler(xr, u_ref, dt);
  return makeRef(xn[mpc::kPx], xn[mpc::kPy], xn[mpc::kTheta], xn[mpc::kV],
                 xn[mpc::kOmega]);
}

// Straight driving, consistent reference (g = 0 at every stage).
mpc::OcpProblem straightProblem(int n, int m) {
  mpc::OcpProblem prob;
  prob.control_M = m;
  prob.weights = mpc::defaultStageWeights();
  prob.refs.push_back(makeRef(0.0, 0.0, 0.0, 0.6, 0.0));
  for (int k = 0; k < n; ++k) {
    prob.u_ref.push_back(mpc::Control::Zero());
    prob.refs.push_back(
        consistentNext(prob.refs.back(), mpc::Control::Zero(), kDt));
    prob.stages.push_back(mpc::linearizeError(
        prob.refs[k], prob.refs[k + 1], mpc::Control::Zero(), kDt));
  }
  const auto dare = mpc::solveDare(prob.stages[0].A, prob.stages[0].B,
                                   prob.weights.Q, prob.weights.R);
  prob.terminal_P = dare.P;
  return prob;
}

// Varying reference with nonzero u_ref and inconsistent steps (g != 0),
// so the affine term is genuinely exercised.
mpc::OcpProblem varyingProblem(int n, int m) {
  mpc::OcpProblem prob;
  prob.control_M = m;
  prob.weights = mpc::defaultStageWeights();
  for (int k = 0; k <= n; ++k) {
    prob.refs.push_back(makeRef(0.03 * k, 0.001 * k * k, 0.01 * k,
                                0.6 - 0.01 * k, 0.02 * k));
  }
  for (int k = 0; k < n; ++k) {
    mpc::Control u_ref;
    u_ref << -0.01 * k, 0.02;
    prob.u_ref.push_back(u_ref);
    prob.stages.push_back(
        mpc::linearizeError(prob.refs[k], prob.refs[k + 1], u_ref, kDt));
  }
  const auto straight = straightProblem(1, 1);
  prob.terminal_P = straight.terminal_P;
  return prob;
}

mpc::State sampleE0() {
  mpc::State e0;
  e0 << 0.2, -0.15, 0.1, 0.05, -0.03;
  return e0;
}

Eigen::VectorXd sampleU(int m) {
  Eigen::VectorXd u(2 * m);
  for (int i = 0; i < 2 * m; ++i) {
    u[i] = 0.1 * std::sin(1.7 * i) - 0.05 * i;
  }
  return u;
}

// Stage-wise definition: rollout with the hold-last rule.
std::vector<mpc::State> manualRollout(const mpc::OcpProblem& prob,
                                      const mpc::State& e0,
                                      const Eigen::VectorXd& u) {
  const int n = static_cast<int>(prob.stages.size());
  std::vector<mpc::State> errors;
  mpc::State e = e0;
  for (int k = 0; k < n; ++k) {
    const int j = std::min(k, prob.control_M - 1);
    const mpc::Control du = u.segment<2>(2 * j);
    e = prob.stages[k].A * e + prob.stages[k].B * du + prob.stages[k].g;
    errors.push_back(e);
  }
  return errors;
}

double manualStageCost(const mpc::OcpProblem& prob, const mpc::State& e0,
                       const Eigen::VectorXd& u) {
  const int n = static_cast<int>(prob.stages.size());
  double cost = e0.dot(prob.weights.Q * e0);
  mpc::State e = e0;
  for (int k = 0; k < n; ++k) {
    const int j = std::min(k, prob.control_M - 1);
    const mpc::Control du = u.segment<2>(2 * j);
    cost += du.dot(prob.weights.R * du);
    e = prob.stages[k].A * e + prob.stages[k].B * du + prob.stages[k].g;
    if (k + 1 < n) {
      cost += e.dot(prob.weights.Q * e);
    }
  }
  cost += e.dot(prob.terminal_P * e);
  return cost;
}

}  // namespace

TEST(Condensing, SizesForDefaultHorizon) {
  const auto prob = straightProblem(20, 5);
  const auto cond = mpc::condenseOcp(prob);
  EXPECT_EQ(cond.horizon_N, 20);
  EXPECT_EQ(cond.control_M, 5);
  EXPECT_EQ(cond.Phi.rows(), 100);
  EXPECT_EQ(cond.Phi.cols(), mpc::kNx);
  EXPECT_EQ(cond.S.rows(), 100);
  EXPECT_EQ(cond.S.cols(), 10);
  EXPECT_EQ(cond.d.size(), 100);
  EXPECT_EQ(cond.H.rows(), 10);
  EXPECT_EQ(cond.H.cols(), 10);
  EXPECT_EQ(cond.grad_map.rows(), 10);
  EXPECT_EQ(cond.grad_map.cols(), mpc::kNx);
  EXPECT_EQ(cond.grad_const.size(), 10);
}

TEST(Condensing, PredictMatchesStageRollout) {
  const auto prob = varyingProblem(20, 5);
  const auto cond = mpc::condenseOcp(prob);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u = sampleU(5);
  const Eigen::VectorXd stacked = mpc::predictStacked(cond, e0, u);
  const auto errors = manualRollout(prob, e0, u);
  for (int k = 0; k < 20; ++k) {
    const mpc::State predicted = stacked.segment<mpc::kNx>(mpc::kNx * k);
    EXPECT_LT((predicted - errors[k]).cwiseAbs().maxCoeff(), 1e-12)
        << "stage " << k;
  }
}

TEST(Condensing, CostMatchesStageSum) {
  const auto prob = varyingProblem(20, 5);
  const auto cond = mpc::condenseOcp(prob);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u = sampleU(5);
  EXPECT_NEAR(mpc::qpCost(cond, e0, u), manualStageCost(prob, e0, u),
              1e-9);
  const Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(10);
  EXPECT_NEAR(mpc::qpCost(cond, e0, u_zero),
              manualStageCost(prob, e0, u_zero), 1e-9);
}

TEST(Condensing, ExpandControlHoldsLast) {
  const auto prob = straightProblem(20, 5);
  const auto cond = mpc::condenseOcp(prob);
  const Eigen::VectorXd u = sampleU(5);
  for (int k = 0; k < 20; ++k) {
    const int j = std::min(k, 4);
    const mpc::Control expected = u.segment<2>(2 * j);
    EXPECT_LT((mpc::expandControl(cond, u, k) - expected)
                  .cwiseAbs()
                  .maxCoeff(),
              1e-12)
        << "stage " << k;
  }
}

TEST(Condensing, HeldControlPaysEveryStage) {
  // Synthetic zero dynamics: only the R terms survive. The last free
  // control is applied at stages M-1..N-1, i.e. N-M+1 = 16 times.
  mpc::OcpProblem prob;
  prob.control_M = 5;
  prob.weights = mpc::defaultStageWeights();
  prob.terminal_P = mpc::MatrixA::Zero();
  for (int k = 0; k <= 20; ++k) {
    prob.refs.push_back(makeRef(0.0, 0.0, 0.0, 0.6, 0.0));
  }
  for (int k = 0; k < 20; ++k) {
    prob.u_ref.push_back(mpc::Control::Zero());
    mpc::Linearization stage;
    stage.A = mpc::MatrixA::Zero();
    stage.B = mpc::MatrixB::Zero();
    stage.g = mpc::State::Zero();
    prob.stages.push_back(stage);
  }
  const auto cond = mpc::condenseOcp(prob);
  Eigen::VectorXd u = Eigen::VectorXd::Zero(10);
  u[8] = 0.4;
  u[9] = -1.0;
  const mpc::Control du_last = u.segment<2>(8);
  const double expected =
      16.0 * du_last.dot(prob.weights.R * du_last);
  EXPECT_NEAR(mpc::qpCost(cond, mpc::State::Zero(), u), expected, 1e-12);
}

TEST(Condensing, HessianSymmetricPositiveDefinite) {
  const auto cond = mpc::condenseOcp(varyingProblem(20, 5));
  EXPECT_LT((cond.H - cond.H.transpose()).cwiseAbs().maxCoeff(), 1e-12);
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(cond.H);
  ASSERT_EQ(solver.info(), Eigen::Success);
  EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}

TEST(Condensing, GradientMatchesFiniteDifference) {
  const auto cond = mpc::condenseOcp(varyingProblem(20, 5));
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u = sampleU(5);
  const Eigen::VectorXd grad = cond.H * u + mpc::qpGradient(cond, e0);
  const double h = 1e-6;
  for (int i = 0; i < u.size(); ++i) {
    Eigen::VectorXd up = u;
    Eigen::VectorXd um = u;
    up[i] += h;
    um[i] -= h;
    const double fd =
        (mpc::qpCost(cond, e0, up) - mpc::qpCost(cond, e0, um)) / (2 * h);
    EXPECT_NEAR(grad[i], fd, 1e-5) << "component " << i;
  }
}

TEST(Condensing, UnconstrainedSolutionIsStationary) {
  const auto cond = mpc::condenseOcp(varyingProblem(20, 5));
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u_star = mpc::solveUnconstrained(cond, e0);
  const Eigen::VectorXd grad = cond.H * u_star + mpc::qpGradient(cond, e0);
  const Eigen::VectorXd grad_abs = grad.cwiseAbs();
  EXPECT_LT(grad_abs.maxCoeff(), 1e-9);
  EXPECT_LT(mpc::qpCost(cond, e0, u_star),
            mpc::qpCost(cond, e0, Eigen::VectorXd::Zero(10)));
}

TEST(Condensing, UnconstrainedMatchesLqrWithoutHold) {
  // M = N (no hold), constant A/B, g = 0, terminal P from DARE:
  // dynamic programming says every step is du_k = -K e_k exactly.
  const auto prob = straightProblem(8, 8);
  const auto cond = mpc::condenseOcp(prob);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u_star = mpc::solveUnconstrained(cond, e0);
  const auto dare = mpc::solveDare(prob.stages[0].A, prob.stages[0].B,
                                   prob.weights.Q, prob.weights.R);
  mpc::State e = e0;
  for (int k = 0; k < 8; ++k) {
    const mpc::Control expected = -dare.K * e;
    const mpc::Control actual = u_star.segment<2>(2 * k);
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(), 1e-8)
        << "stage " << k;
    e = prob.stages[0].A * e + prob.stages[0].B * expected;
  }
}

TEST(Condensing, DefaultHorizonFirstStepNearLqr) {
  // N = 20, M = 5 with hold: first step is close to -K e0 but not
  // equal (sandbox mirror: max component difference about 0.11).
  const auto prob = straightProblem(20, 5);
  const auto cond = mpc::condenseOcp(prob);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u_star = mpc::solveUnconstrained(cond, e0);
  const auto dare = mpc::solveDare(prob.stages[0].A, prob.stages[0].B,
                                   prob.weights.Q, prob.weights.R);
  const mpc::Control lqr_first = -dare.K * e0;
  const mpc::Control qp_first = u_star.segment<2>(0);
  EXPECT_LT((qp_first - lqr_first).cwiseAbs().maxCoeff(), 0.15);
}

TEST(Condensing, AffineTermShiftsPredictionAndSolution) {
  auto prob = straightProblem(20, 5);
  const auto cond_zero_g = mpc::condenseOcp(prob);
  for (auto& stage : prob.stages) {
    stage.g[mpc::kPy] += 0.01;
  }
  const auto cond_g = mpc::condenseOcp(prob);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd u = sampleU(5);
  const double pred_shift =
      (mpc::predictStacked(cond_g, e0, u) -
       mpc::predictStacked(cond_zero_g, e0, u))
          .norm();
  EXPECT_GT(pred_shift, 1e-3);
  const double sol_shift =
      (mpc::solveUnconstrained(cond_g, e0) -
       mpc::solveUnconstrained(cond_zero_g, e0))
          .norm();
  EXPECT_GT(sol_shift, 1e-3);
}

TEST(Condensing, GradientAffineInInitialError) {
  const auto cond = mpc::condenseOcp(varyingProblem(20, 5));
  mpc::State ea;
  ea << 0.1, 0.0, -0.05, 0.02, 0.0;
  mpc::State eb;
  eb << 0.0, -0.2, 0.03, 0.0, 0.04;
  const Eigen::VectorXd lhs = mpc::qpGradient(cond, ea + eb);
  const Eigen::VectorXd rhs = mpc::qpGradient(cond, ea) +
                              mpc::qpGradient(cond, eb) -
                              mpc::qpGradient(cond, mpc::State::Zero());
  EXPECT_LT((lhs - rhs).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Condensing, SingleStageHandComputed) {
  // N = M = 1: E = e1, terminal weight P only (no Q on e1),
  // H = 2 (B^T P B + R), f = 2 B^T P (A e0 + g).
  auto prob = varyingProblem(1, 1);
  const auto cond = mpc::condenseOcp(prob);
  const auto& stage = prob.stages[0];
  const Eigen::MatrixXd h_expected =
      2.0 * (stage.B.transpose() * prob.terminal_P * stage.B +
             prob.weights.R);
  EXPECT_LT((cond.H - h_expected).cwiseAbs().maxCoeff(), 1e-12);
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd f_expected =
      2.0 * stage.B.transpose() * prob.terminal_P * (stage.A * e0 + stage.g);
  EXPECT_LT((mpc::qpGradient(cond, e0) - f_expected).cwiseAbs().maxCoeff(),
            1e-12);
  const Eigen::MatrixXd phi_diff = cond.Phi - stage.A;
  const Eigen::MatrixXd s_diff = cond.S - stage.B;
  const Eigen::VectorXd d_diff = cond.d - stage.g;
  EXPECT_LT(phi_diff.cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT(s_diff.cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT(d_diff.lpNorm<Eigen::Infinity>(), 1e-12);
}

TEST(Condensing, RejectsBadProblemSizes) {
  auto prob = straightProblem(20, 5);
  prob.control_M = 0;
  EXPECT_THROW(mpc::condenseOcp(prob), std::invalid_argument);
  prob.control_M = 21;
  EXPECT_THROW(mpc::condenseOcp(prob), std::invalid_argument);
  prob = straightProblem(20, 5);
  prob.u_ref.pop_back();
  EXPECT_THROW(mpc::condenseOcp(prob), std::invalid_argument);
  prob = straightProblem(20, 5);
  prob.refs.pop_back();
  EXPECT_THROW(mpc::condenseOcp(prob), std::invalid_argument);
  mpc::OcpProblem empty;
  empty.control_M = 1;
  EXPECT_THROW(mpc::condenseOcp(empty), std::invalid_argument);
}

TEST(Condensing, RejectsWrongDecisionSizeAndStageIndex) {
  const auto cond = mpc::condenseOcp(straightProblem(20, 5));
  const mpc::State e0 = sampleE0();
  const Eigen::VectorXd bad_u = Eigen::VectorXd::Zero(8);
  EXPECT_THROW(mpc::predictStacked(cond, e0, bad_u),
               std::invalid_argument);
  EXPECT_THROW(mpc::qpCost(cond, e0, bad_u), std::invalid_argument);
  const Eigen::VectorXd u = sampleU(5);
  EXPECT_THROW(mpc::expandControl(cond, u, -1), std::invalid_argument);
  EXPECT_THROW(mpc::expandControl(cond, u, 20), std::invalid_argument);
}
