#pragma once

#include <Eigen/Core>
#include <vector>

#include "mpc/config.hpp"      // MpcConfig
#include "mpc/dare.hpp"        // StageWeights, MatrixA, defaultStageWeights
#include "mpc/ocp_problem.hpp" // CondensedOcp
#include "mpc/qp_problem.hpp"  // QpConstraints, ScaledQp
#include "mpc/qp_solver.hpp"   // OsqpQpSolver, QpResult, QpStatus
#include "mpc/reference.hpp"   // ReferencePath, RefPoint
#include "mpc/types.hpp"       // State, Control

namespace mpc {

    struct MpcControllerSettings {
        MpcConfig cfg;
        StageWeights weights = defaultStageWeights();
        QpSolverSettings solver;
        bool enable_corridor = true;
        bool delay_compensation = true;
    };

    struct ReferenceWindow {
        std::vector<RefPoint> refs; // size N + 1
        std::vector<Control> u_ref; // size N
        double s_start = 0.0; // arc length of refs[0]
    };

    struct CostDiagnostics {
        double longitudinal = 0.0; // ex stage sum
        double lateral = 0.0; // ey stage sum
        double heading = 0.0; // e_theta stage sum
        double velocity = 0.0; // ev + e_omega stage sum
        double control = 0.0; // du^T R du sum (hold expanded)
        double terminal = 0.0; // e_N^T P e_N
        double total = 0.0; // sum of the six groups above
    };

    struct MpcOutput {
        Control u_cmd = Control::Zero(); // absolute, clamped to limits
        Eigen::VectorXd du_sequence; // size 2M, unscaled optimum
        Eigen::VectorXd predicted_errors; // size 5N, e_1..e_N stacked
        State e0 = State::Zero(); // error at optimization start
        RefPoint ref0; // reference at optimization start
        QpStatus status = QpStatus::kSolverError;
        double qp_objective = 0.0; // scaled QP objective, no const
        double primal_violation = 0.0;
        double dual_residual = 0.0;
        bool warm_started = false;
        bool delay_compensated = false;
        double delay_horizon = 0.0; // tau actually used (0 if off)
        CostDiagnostics costs;
        double prepare_ms = 0.0;
        double feedback_ms = 0.0;
    };

    ReferenceWindow buildReferenceWindow(const ReferencePath& ref, double s_start, const MpcConfig& cfg);

    State predictDelayedState(const State& x, const Control& u_pipeline, double tau, double dt);

    CostDiagnostics computeCostDiagnostics(const CondensedOcp& cond, const StageWeights& weights,
        const MatrixA& terminal_P, const State& e0, const Eigen::VectorXd& U);

    class MpcController {
        public:
            explicit MpcController(MpcControllerSettings settings = {});
            MpcController(const MpcController&) = delete;
            MpcController& operator=(const MpcController&) = delete;
            MpcController(MpcController&&) = delete;
            MpcController& operator=(MpcController&&) = delete;
            // s_start is the arc length at the optimization start (after the
            // delay horizon when compensation is on; step() computes it).
            void prepare(const ReferencePath& ref, double s_start);
            MpcOutput feedback(const State& x);
            MpcOutput step(const ReferencePath& ref, const State& x);
            void reset();
            bool prepared() const { return prepared_; }
            const MatrixA& terminalP() const { return terminal_P_; }
        private:
            MpcControllerSettings settings_;
            OsqpQpSolver solver_;
            MatrixA terminal_P_ = MatrixA::Zero();
            bool prepared_ = false;
            ReferenceWindow window_;
            CondensedOcp cond_;
            QpConstraints cons_;
            ScaledQp scaled_; // H/A/scale prepared; f/bounds per feedback
            Eigen::VectorXd prev_du_; // size 2M when valid
            Control last_u_cmd_ = Control::Zero();
            bool has_last_ = false;
            double prepare_ms_ = 0.0;
    };

}  // namespace mpc