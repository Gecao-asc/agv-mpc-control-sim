#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <vector>

#include "mpc/config.hpp"         // MpcConfig
#include "mpc/dare.hpp"           // StageWeights, MatrixA, defaultStageWeights
#include "mpc/linearization.hpp"  // Linearization
#include "mpc/ocp_problem.hpp"    // CondensedOcp
#include "mpc/qp_problem.hpp"     // QpConstraints, QpBounds, ScaledQp
#include "mpc/qp_solver.hpp"      // OsqpQpSolver, QpResult, QpStatus
#include "mpc/reference.hpp"      // ReferencePath, RefPoint
#include "mpc/safety.hpp"         // GuardSettings, FallbackLevel
#include "mpc/trigger_policy.hpp" // TriggerSettings, TriggerPolicy
#include "mpc/types.hpp"          // State, Control

namespace mpc {

    struct MpcControllerSettings {
        MpcConfig cfg;
        StageWeights weights = defaultStageWeights();
        QpSolverSettings solver;
        bool enable_corridor = true;
        bool delay_compensation = true;
        GuardSettings guard;
        TriggerSettings trigger;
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
        bool resolved = true; // QP actually solved this cycle
        bool guard_triggered = false;
        FallbackLevel fallback_level = FallbackLevel::kNone;
        double trigger_deviation = 0.0;
        double trigger_eta = 0.0;
        int steps_since_solve = 0;
        double feedback_ms = 0.0;
    };

    struct ControllerBufferStats {
        std::size_t stage_capacity = 0;
        std::size_t gradient_capacity = 0;
        std::size_t du_capacity = 0;
        std::size_t predicted_capacity = 0;
    };

    ReferenceWindow buildReferenceWindow(const ReferencePath& ref, double s_start, const MpcConfig& cfg);

    State predictDelayedState(const State& x, const Control& u_pipeline, double tau, double dt);

    CostDiagnostics computeCostDiagnostics(const CondensedOcp& cond, const StageWeights& weights,
        const MatrixA& terminal_P, const State& e0, const Eigen::VectorXd& U);

    class MpcController {
        public:
            ControllerBufferStats bufferStats() const;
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
            TriggerPolicy trigger_;
            State prev_predicted_e1_ = State::Zero();
            bool has_prev_prediction_ = false;
            std::vector<Linearization> stages_;
            Eigen::VectorXd f_;
            Eigen::VectorXd f_scaled_;
            Eigen::VectorXd shifted_;
            Eigen::VectorXd du_;
            Eigen::VectorXd predicted_;
            QpBounds bounds_;
    };

}  // namespace mpc