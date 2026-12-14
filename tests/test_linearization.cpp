// D4 acceptance tests: error-state linearization (analytic A/B/g checked
// against central-difference numerical Jacobians of the nonlinear error map).
// Save as tests/test_linearization.cpp. Interfaces per 7-1_D4_Guide.md sec. 4.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "mpc/kinematics.hpp"
#include "mpc/linearization.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

namespace {

const double kPi = 3.14159265358979323846;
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

// Reference point one Euler step ahead of `r` under feedforward u_ref:
// by construction this pair is "consistent", so g must vanish.
mpc::RefPoint consistentNext(const mpc::RefPoint& r,
                             const mpc::Control& u_ref, double dt) {
  mpc::State xr;
  xr << r.x, r.y, r.theta, r.v_ref, r.omega_ref;
  const mpc::State xn = mpc::stepEuler(xr, u_ref, dt);
  return makeRef(xn[mpc::kPx], xn[mpc::kPy], xn[mpc::kTheta], xn[mpc::kV],
                 xn[mpc::kOmega]);
}

void expectStateNear(const mpc::State& a, const mpc::State& b, double tol) {
  for (int i = 0; i < mpc::kNx; ++i) EXPECT_NEAR(a[i], b[i], tol) << "i=" << i;
}

// Central-difference Jacobian of stepErrorEuler at e=0, du=0.
// h=1e-6: truncation O(h^2) ~ 1e-12, roundoff ~ eps/h ~ 1e-10,
// so agreement with the analytic Jacobian should be far below 1e-6.
void expectJacobianMatches(const mpc::RefPoint& r, const mpc::RefPoint& rn,
                           const mpc::Control& u_ref) {
  const auto lin = mpc::linearizeError(r, rn, u_ref, kDt);
  const double h = 1e-6;
  const mpc::State e0 = mpc::State::Zero();
  const mpc::Control du0 = mpc::Control::Zero();
  for (int j = 0; j < mpc::kNx; ++j) {
    mpc::State ep = e0, em = e0;
    ep[j] = h;
    em[j] = -h;
    const mpc::State fp = mpc::stepErrorEuler(ep, du0, r, rn, u_ref, kDt);
    const mpc::State fm = mpc::stepErrorEuler(em, du0, r, rn, u_ref, kDt);
    for (int i = 0; i < mpc::kNx; ++i) {
      EXPECT_NEAR(lin.A(i, j), (fp[i] - fm[i]) / (2.0 * h), 1e-6)
          << "A(" << i << "," << j << ")";
    }
  }
  for (int j = 0; j < mpc::kNu; ++j) {
    mpc::Control dp = du0, dm = du0;
    dp[j] = h;
    dm[j] = -h;
    const mpc::State fp = mpc::stepErrorEuler(e0, dp, r, rn, u_ref, kDt);
    const mpc::State fm = mpc::stepErrorEuler(e0, dm, r, rn, u_ref, kDt);
    for (int i = 0; i < mpc::kNx; ++i) {
      EXPECT_NEAR(lin.B(i, j), (fp[i] - fm[i]) / (2.0 * h), 1e-6)
          << "B(" << i << "," << j << ")";
    }
  }
}

}  // namespace

TEST(ErrorState, ZeroOnReference) {
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  mpc::State x;
  x << 1.0, 2.0, 0.3, 0.8, 0.5;
  expectStateNear(mpc::errorState(x, r), mpc::State::Zero(), 1e-12);
}

TEST(ErrorState, AheadAndLeftInReferenceFrame) {
  // Reference heading +y (theta=pi/2): "ahead" is +y, "left" is -x.
  const auto r = makeRef(0.0, 0.0, kPi / 2, 0.5, 0.0);
  mpc::State x;
  x << -0.3, 0.4, kPi / 2, 0.7, 0.1;  // 0.4 ahead, 0.3 left of reference
  const mpc::State e = mpc::errorState(x, r);
  EXPECT_NEAR(e[mpc::kPx], 0.4, 1e-12);     // ex
  EXPECT_NEAR(e[mpc::kPy], 0.3, 1e-12);     // ey, left positive (as D3)
  EXPECT_NEAR(e[mpc::kTheta], 0.0, 1e-12);
  EXPECT_NEAR(e[mpc::kV], 0.2, 1e-12);
  EXPECT_NEAR(e[mpc::kOmega], 0.1, 1e-12);
}

TEST(ErrorState, HeadingWrapsAcrossPi) {
  const auto r = makeRef(0.0, 0.0, kPi - 0.02, 0.5, 0.0);
  mpc::State x;
  x << 0.0, 0.0, -kPi + 0.03, 0.5, 0.0;  // really +0.05 ahead in heading
  EXPECT_NEAR(mpc::errorState(x, r)[mpc::kTheta], 0.05, 1e-12);
}

TEST(ErrorState, RoundTripThroughStateFromError) {
  const auto r = makeRef(1.0, -2.0, -2.9, 0.6, -0.4);
  mpc::State e;
  e << 0.12, -0.07, 0.2, -0.15, 0.3;
  const mpc::State x = mpc::stateFromError(e, r);
  expectStateNear(mpc::errorState(x, r), e, 1e-12);
}

TEST(StepError, ConsistentReferenceKeepsZeroError) {
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  const mpc::Control u_ref(0.2, -0.4);
  const auto rn = consistentNext(r, u_ref, kDt);
  expectStateNear(mpc::stepErrorEuler(mpc::State::Zero(),
                                      mpc::Control::Zero(), r, rn, u_ref,
                                      kDt),
                  mpc::State::Zero(), 1e-12);
}

TEST(StepError, StraightLineHandComputed) {
  // Straight reference at 1 m/s; car 0.1 m left, heading +0.1 rad,
  // same speed. After one Euler step (dt=0.05):
  //   ex' = 0.05*cos(0.1) - 0.05 = -0.00024979... (reference pulls ahead
  //         because the car's velocity is not aligned with the path)
  //   ey' = 0.1 + 0.05*sin(0.1) = 0.10499168...
  const auto r = makeRef(0.0, 0.0, 0.0, 1.0, 0.0);
  const auto rn = makeRef(0.05, 0.0, 0.0, 1.0, 0.0);
  mpc::State e;
  e << 0.0, 0.1, 0.1, 0.0, 0.0;
  const mpc::State en = mpc::stepErrorEuler(
      e, mpc::Control::Zero(), r, rn, mpc::Control::Zero(), kDt);
  EXPECT_NEAR(en[mpc::kPx], 0.05 * std::cos(0.1) - 0.05, 1e-12);
  EXPECT_NEAR(en[mpc::kPy], 0.1 + 0.05 * std::sin(0.1), 1e-12);
  EXPECT_NEAR(en[mpc::kTheta], 0.1, 1e-12);
}

TEST(Linearize, StraightLineAEntries) {
  const auto r = makeRef(0.0, 0.0, 0.0, 1.0, 0.0);
  const auto rn = makeRef(0.05, 0.0, 0.0, 1.0, 0.0);
  const auto lin = mpc::linearizeError(r, rn, mpc::Control::Zero(), kDt);
  // Delta=0, v_r=1: A = [[1,0,0,dt,0],[0,1,dt,0,0],[0,0,1,0,dt],
  //                       [0,0,0,1,0],[0,0,0,0,1]]
  EXPECT_NEAR(lin.A(0, 0), 1.0, 1e-12);
  EXPECT_NEAR(lin.A(0, 3), kDt, 1e-12);   // ev -> ex
  EXPECT_NEAR(lin.A(1, 2), kDt, 1e-12);   // e_theta -> ey (v_r*dt)
  EXPECT_NEAR(lin.A(2, 4), kDt, 1e-12);   // e_omega -> e_theta
  EXPECT_NEAR(lin.A(0, 2), 0.0, 1e-12);   // no first-order ex from heading
  EXPECT_NEAR(lin.A(1, 3), 0.0, 1e-12);
  expectStateNear(lin.g, mpc::State::Zero(), 1e-12);
}

TEST(Linearize, BIsSparseBecauseControlActsAtStepEnd) {
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  const mpc::Control u_ref(0.2, -0.4);
  const auto rn = consistentNext(r, u_ref, kDt);
  const auto lin = mpc::linearizeError(r, rn, u_ref, kDt);
  // D2 order convention: pose uses step-start v/omega, control updates
  // velocities at step end. So du cannot move pose/heading in one step.
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < mpc::kNu; ++j) EXPECT_NEAR(lin.B(i, j), 0.0, 1e-12);
  EXPECT_NEAR(lin.B(3, 0), kDt, 1e-12);
  EXPECT_NEAR(lin.B(4, 1), kDt, 1e-12);
  EXPECT_NEAR(lin.B(3, 1), 0.0, 1e-12);
  EXPECT_NEAR(lin.B(4, 0), 0.0, 1e-12);
}

TEST(Linearize, TurningAEntriesHandComputed) {
  // theta_r=0.3, v_r=0.8, omega_r=0.5, dt=0.05 -> Delta = 0.025 rad.
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  const mpc::Control u_ref(0.2, -0.4);
  const auto rn = consistentNext(r, u_ref, kDt);
  const auto lin = mpc::linearizeError(r, rn, u_ref, kDt);
  const double d = 0.025;
  EXPECT_NEAR(lin.A(0, 0), std::cos(d), 1e-12);
  EXPECT_NEAR(lin.A(0, 1), std::sin(d), 1e-12);
  EXPECT_NEAR(lin.A(1, 0), -std::sin(d), 1e-12);
  EXPECT_NEAR(lin.A(1, 1), std::cos(d), 1e-12);
  EXPECT_NEAR(lin.A(0, 2), 0.8 * kDt * std::sin(d), 1e-12);
  EXPECT_NEAR(lin.A(1, 2), 0.8 * kDt * std::cos(d), 1e-12);
  EXPECT_NEAR(lin.A(0, 3), kDt * std::cos(d), 1e-12);
  EXPECT_NEAR(lin.A(1, 3), -kDt * std::sin(d), 1e-12);
  expectStateNear(lin.g, mpc::State::Zero(), 1e-12);
}

TEST(Linearize, GAbsorbsReferenceInconsistency) {
  // Reference speed jumps 0.5 -> 0.9 in one step but feedforward a_r=0:
  // the nominal error after one step must show ev = 0.5 - 0.9 = -0.4.
  const auto r = makeRef(0.0, 0.0, 0.0, 0.5, 0.0);
  const auto rn = makeRef(0.025, 0.0, 0.0, 0.9, 0.0);
  const auto lin = mpc::linearizeError(r, rn, mpc::Control::Zero(), kDt);
  EXPECT_NEAR(lin.g[mpc::kV], -0.4, 1e-12);
  EXPECT_NEAR(lin.g[mpc::kPx], 0.0, 1e-12);
  // And g is exactly the nonlinear map at zero error (affine model is
  // exact at the linearization point, not just tangent there).
  expectStateNear(lin.g,
                  mpc::stepErrorEuler(mpc::State::Zero(),
                                      mpc::Control::Zero(), r, rn,
                                      mpc::Control::Zero(), kDt),
                  1e-12);
}

TEST(Linearize, MatchesNumericalJacobianStraight) {
  const auto r = makeRef(0.0, 0.0, 0.0, 1.0, 0.0);
  const auto rn = makeRef(0.05, 0.0, 0.0, 1.0, 0.0);
  expectJacobianMatches(r, rn, mpc::Control::Zero());
}

TEST(Linearize, MatchesNumericalJacobianTurning) {
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  const mpc::Control u_ref(0.2, -0.4);
  expectJacobianMatches(r, consistentNext(r, u_ref, kDt), u_ref);
}

TEST(Linearize, MatchesNumericalJacobianNearPiWrap) {
  // Reference heading crosses +pi during the step; Delta must be the
  // wrapped +0.025, not -2pi+0.025.
  const auto r = makeRef(0.0, 0.0, kPi - 0.01, 0.7, 0.5);
  const mpc::Control u_ref(0.0, 0.0);
  const auto rn = consistentNext(r, u_ref, kDt);
  EXPECT_LT(rn.theta, 0.0);  // indeed wrapped to negative side
  expectJacobianMatches(r, rn, u_ref);
}

TEST(Linearize, MatchesNumericalJacobianInconsistentReference) {
  // A/B do not depend on how inconsistent the reference pair is;
  // only g does. Jacobian check must still pass with a jumping reference.
  const auto r = makeRef(0.5, -1.0, -1.2, 0.4, -0.8);
  const auto rn = makeRef(0.53, -1.04, -1.15, 0.9, 0.3);
  expectJacobianMatches(r, rn, mpc::Control(0.1, 0.2));
}

TEST(Linearize, AffineErrorIsSecondOrder) {
  const auto r = makeRef(1.0, 2.0, 0.3, 0.8, 0.5);
  const mpc::Control u_ref(0.2, -0.4);
  const auto rn = consistentNext(r, u_ref, kDt);
  const auto lin = mpc::linearizeError(r, rn, u_ref, kDt);
  mpc::State e;
  e << 0.02, -0.03, 0.04, 0.05, -0.06;
  const mpc::Control du(0.1, -0.2);
  auto affineErr = [&](const mpc::State& ee, const mpc::Control& dd) {
    const mpc::State exact = mpc::stepErrorEuler(ee, dd, r, rn, u_ref, kDt);
    const mpc::State approx = lin.A * ee + lin.B * dd + lin.g;
    return (exact - approx).cwiseAbs().maxCoeff();
  };
  const double err1 = affineErr(e, du);
  const double err2 = affineErr(0.5 * e, 0.5 * du);
  EXPECT_LT(err1, 1e-3);
  // Halving the deviation quarters a second-order remainder.
  EXPECT_GT(err1 / err2, 3.0);
  EXPECT_LT(err1 / err2, 5.0);
}

TEST(Linearize, RejectsNonPositiveDt) {
  const auto r = makeRef(0.0, 0.0, 0.0, 1.0, 0.0);
  EXPECT_THROW(mpc::linearizeError(r, r, mpc::Control::Zero(), 0.0),
               std::invalid_argument);
  EXPECT_THROW(mpc::stepErrorEuler(mpc::State::Zero(), mpc::Control::Zero(),
                                   r, r, mpc::Control::Zero(), -0.05),
               std::invalid_argument);
}
