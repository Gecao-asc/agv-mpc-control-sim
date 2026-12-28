#include "mpc/controller.hpp"

#include <algorithm>  // std::clamp, std::min
#include <chrono>     // steady_clock 计时
#include <cmath>      // std::isfinite
#include <stdexcept>  // invalid_argument, logic_error

#include "mpc/kinematics.hpp"    // stepEuler
#include "mpc/linearization.hpp" // errorState, linearizeError

namespace mpc {
    namespace {

        MatrixA nominalTerminalP(const StageWeights& weights, double dt){
            RefPoint r0;
            r0.v_ref = 0.6;
            RefPoint r1;
            r1.x = 0.6 * dt;
            r1.v_ref = 0.6;
            Linearization lin = linearizeError(r0, r1, Control::Zero(), dt);
            return solveDare(lin.A, lin.B, weights.Q, weights.R).P;
        }

    }  // namespace

    MpcController::MpcController(MpcControllerSettings settings)
    : settings_(settings), solver_(settings.solver), trigger_(settings.trigger) {
        if (!validateConfig(settings_.cfg) ||
            !settings_.weights.Q.allFinite() ||
            !settings_.weights.R.allFinite() ||
            settings_.weights.Q.diagonal().minCoeff() <= 0.0 ||
            settings_.weights.R.diagonal().minCoeff() <= 0.0 ||
            settings_.solver.eps_abs <= 0.0 ||
            settings_.solver.eps_rel <= 0.0 ||
            settings_.solver.max_iter <= 0 ||
            settings_.solver.pg_max_iter <= 0 ||
            settings_.solver.pg_tol <= 0.0) {
            throw std::invalid_argument("MpcController: bad settings");
        }
        if (!std::isfinite(settings_.guard.max_position_error) ||
            settings_.guard.max_position_error <= 0.0 ||
            !std::isfinite(settings_.guard.max_heading_error) ||
            settings_.guard.max_heading_error <= 0.0) {
            throw std::invalid_argument("invalid guard settings");
        }
        terminal_P_ = nominalTerminalP(settings_.weights, settings_.cfg.dt);
        stages_.reserve(settings_.cfg.horizon_N);
        f_ = Eigen::VectorXd::Zero(2 * settings_.cfg.control_M);
        f_scaled_ = Eigen::VectorXd::Zero(2 * settings_.cfg.control_M);
        shifted_ = Eigen::VectorXd::Zero(2 * settings_.cfg.control_M);
        du_ = Eigen::VectorXd::Zero(2 * settings_.cfg.control_M);
        predicted_ = Eigen::VectorXd::Zero(5 * settings_.cfg.horizon_N);
    }

    void MpcController::reset() {
        solver_.reset();
        prepared_ = false;
        prev_du_.resize(0);
        has_last_ = false;
        last_u_cmd_ = Control::Zero();
        prepare_ms_ = 0.0;
        trigger_.reset();
        has_prev_prediction_ = false;
    }

    ControllerBufferStats MpcController::bufferStats() const {
        ControllerBufferStats stats;
        stats.stage_capacity = stages_.capacity();
        stats.gradient_capacity = static_cast<std::size_t>(f_.size());
        stats.du_capacity = static_cast<std::size_t>(du_.size());
        stats.predicted_capacity = static_cast<std::size_t>(predicted_.size());
        return stats;
    }

    ReferenceWindow buildReferenceWindow(const ReferencePath& ref, double s_start, const MpcConfig& cfg){
        if(!validateConfig(cfg) || ref.points.size() < 2 
           || ref.length <= 0.0 || !std::isfinite(s_start)){
            throw std::invalid_argument("buildReferenceWindow: bad input");
        }
        double s = std::clamp(s_start, 0.0, ref.length);
        ReferenceWindow window;
        window.s_start = s;
        for(int k =  0; k <= cfg.horizon_N; ++k){
            RefPoint r = pointAt(ref, s);
            window.refs.push_back(r);
            if(k == cfg.horizon_N) break;
            double v_probe = pointAt(ref, std::min(s+cfg.ds_ref, ref.length)).v_ref;
            double a_est = std::clamp((v_probe * v_probe - r.v_ref * r.v_ref) / (2.0 * cfg.ds_ref),
                                        -cfg.a_max, cfg.a_max);
            double ds_step = r.v_ref * cfg.dt + 0.5 * a_est * cfg.dt * cfg.dt;
            if(ds_step <= 0 && s < ref.length){
                ds_step =  0.5 * cfg.a_max * cfg.dt * cfg.dt;
            }
            s = std::min(s + ds_step, ref.length);
        }
        for (int k = 0; k < cfg.horizon_N; ++k) {
            double a = std::clamp(
                (window.refs[k + 1].v_ref - window.refs[k].v_ref) / cfg.dt,
                -cfg.a_max, cfg.a_max);
            double alpha = std::clamp(
                (window.refs[k + 1].omega_ref - window.refs[k].omega_ref) / cfg.dt,
                -cfg.alpha_max, cfg.alpha_max);
            Control u;
            u << a, alpha;
            window.u_ref.push_back(u);
        }

        return window;
    }

    State predictDelayedState(const State& x, const Control& u_pipeline, double tau, double dt){
        if (tau < 0.0 || dt <= 0.0){
            throw std::invalid_argument("predictDelayedState: wrong range");
        }
        State y = x;
        double remaining = tau;
        while(remaining > 1e-12){
            double h = std::min(dt, remaining);
            y = stepEuler(y, u_pipeline, h);
            remaining = remaining - h;
        }
        return y;
    }

    CostDiagnostics computeCostDiagnostics(const CondensedOcp& cond, const StageWeights& weights,
        const MatrixA& terminal_P, const State& e0, const Eigen::VectorXd& U){

        if(cond.horizon_N < 1 || U.size() != 2 * cond.control_M){
            throw std::invalid_argument("CostDiagnostics: size mismatch");
        }
        Eigen::VectorXd E = predictStacked(cond, e0, U);
        CostDiagnostics diag;
        for(int k = 0; k <= cond.horizon_N; ++k){
            State e = (k == 0) ? e0 : E.segment<kNx>(kNx * (k - 1));
            MatrixA W = (k == cond.horizon_N) ? terminal_P : weights.Q;
            State We = W * e;
            if(k < cond.horizon_N){
                diag.longitudinal += e[kPx] * We[kPx];
                diag.lateral += e[kPy] * We[kPy];
                diag.heading += e[kTheta] * We[kTheta];
                diag.velocity += e[kV] * We[kV] + e[kOmega] * We[kOmega];
            }
            else{
                diag.terminal = e.dot(We);
            }
        }

        for(int k = 0; k < cond.horizon_N; ++k){
            Control du = expandControl(cond, U, k);
            diag.control += du.dot(weights.R * du);
        }
        diag.total = diag.longitudinal + diag.lateral + diag.heading
           + diag.velocity + diag.control + diag.terminal;
        
           return diag;
    }

    void MpcController::prepare(const ReferencePath& ref, double s_start) {
        const auto t0 = std::chrono::steady_clock::now();
        const MpcConfig& cfg = settings_.cfg; 
        window_ = buildReferenceWindow(ref, s_start, cfg);
        stages_.clear();
        for(int k = 0; k < cfg.horizon_N; ++k){
            stages_.push_back(linearizeError(window_.refs[k], window_.refs[k+1],
                                window_.u_ref[k], cfg.dt));
        }
        OcpProblem prob;
        prob.stages = stages_;
        prob.u_ref = window_.u_ref;
        prob.refs = window_.refs;
        prob.weights = settings_.weights;
        prob.terminal_P = terminal_P_;
        prob.control_M = cfg.control_M;
        cond_ = condenseOcp(prob);
        cons_ = assembleConstraints(cond_, cfg, settings_.enable_corridor);
        scaled_ = scaleQp(cond_.H, cond_.grad_const, cons_.A, cons_.lower_const, cons_.upper_const);
        prepared_ = true;
        prepare_ms_ = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    }

    MpcOutput MpcController::feedback(const State& x) {
        if (!prepared_) {
            throw std::logic_error("feedback: feedback before prepare");
        }
        const auto t0 = std::chrono::steady_clock::now();
        const MpcConfig& cfg = settings_.cfg;
        Control u_pipeline = has_last_ ? last_u_cmd_ : window_.u_ref[0];
        double delay_horizon =
            settings_.delay_compensation ? cfg.tau : 0.0;
        State x_opt = (delay_horizon > 0.0)
                        ? predictDelayedState(x, u_pipeline,
                                                delay_horizon, cfg.dt)
                        : x;
        State e0 = errorState(x_opt, window_.refs[0]);

        double deviation = 0.0;
        if (has_prev_prediction_) {
            State diff = e0 - prev_predicted_e1_;
            deviation = std::sqrt(
                settings_.weights.Q.diagonal()
                    .cwiseProduct(diff)
                    .dot(diff));
        }
        double error_q_norm = std::sqrt(std::max(
            0.0, e0.dot(settings_.weights.Q * e0)));
        bool guard_triggered =
            guardViolated(e0, settings_.guard);

        TriggerDecision decision;
        if (!guard_triggered) {
            decision = trigger_.decide(deviation, error_q_norm,
                                    cfg.dt);
        }

        bool resolved = false;
        FallbackLevel fallback_level = FallbackLevel::kNone;
        Control u_cmd = Control::Zero();
        QpResult qp;

        auto apply_fallback = [&]() {
            if (prev_du_.size() == 2 * cfg.control_M) {
                du_ = shiftControlSequence(prev_du_, cfg.control_M);
                fallback_level = FallbackLevel::kShiftedSequence;
                u_cmd = clampCommand(
                    window_.u_ref[0] + du_.segment<2>(0), cfg);
            } else {
                du_ = Eigen::VectorXd::Zero(2 * cfg.control_M);
                fallback_level = FallbackLevel::kSafeStop;
                u_cmd = safeStopCommand(x_opt, cfg);
            }
        };

        if (guard_triggered || !decision.resolve) {
            apply_fallback();
        } else {
            f_ = qpGradient(cond_, e0);
            bounds_ = evaluateBounds(cons_, e0);
            f_scaled_ = scaled_.scale.cwiseProduct(f_);
            std::optional<Eigen::VectorXd> warm;
            if (prev_du_.size() == 2 * cfg.control_M) {
                shifted_ =
                    shiftControlSequence(prev_du_, cfg.control_M);
                warm = shifted_.cwiseQuotient(scaled_.scale);
            }
            if (settings_.solver.backend == QpBackend::kProjectedGradient) {
                qp = solveProjectedGradient(scaled_.H, f_scaled_, scaled_.A,
                bounds_.lower, bounds_.upper,
                settings_.solver);
            } 
            else{
                qp = solver_.solve(scaled_.H, f_scaled_, scaled_.A,
                bounds_.lower, bounds_.upper, warm);
            }
            if ((qp.status == QpStatus::kSolved ||
                qp.status == QpStatus::kSolvedInaccurate) &&
                qp.x.size() == 2 * cfg.control_M) {
                du_ = unscaleSolution(scaled_, qp.x);
                resolved = true;
                u_cmd = clampCommand(
                    window_.u_ref[0] + du_.segment<2>(0), cfg);
            } else {
                apply_fallback();
            }
        }

        predicted_ = predictStacked(cond_, e0, du_);
        if (fallback_level == FallbackLevel::kSafeStop) {
            prev_du_.resize(0);
            has_prev_prediction_ = false;
            trigger_.reset();
        } else {
            prev_du_ = du_;
            prev_predicted_e1_ = predicted_.segment<kNx>(0);
            has_prev_prediction_ = true;
        }
        last_u_cmd_ = u_cmd;
        has_last_ = true;

        MpcOutput out;
        out.u_cmd = u_cmd;
        out.du_sequence = du_;
        out.predicted_errors = predicted_;
        out.e0 = e0;
        out.ref0 = window_.refs[0];
        out.status = qp.status;
        out.qp_objective = qp.objective;
        out.primal_violation = qp.primal_violation;
        out.dual_residual = qp.dual_residual;
        out.warm_started = qp.warm_started;
        out.delay_compensated = delay_horizon > 0.0;
        out.delay_horizon = delay_horizon;
        out.costs = computeCostDiagnostics(
            cond_, settings_.weights, terminal_P_, e0, du_);
        out.prepare_ms = prepare_ms_;
        out.resolved = resolved;
        out.guard_triggered = guard_triggered;
        out.fallback_level = fallback_level;
        out.trigger_deviation = deviation;
        out.trigger_eta = decision.eta;
        out.steps_since_solve = decision.steps_since_solve;
        const auto t1 = std::chrono::steady_clock::now();
        out.feedback_ms =
            std::chrono::duration<double, std::milli>(t1 - t0)
                .count();
        return out;
    }

    MpcOutput MpcController::step(const ReferencePath& ref, const State& x){
       Projection proj = project(ref, x[kPx], x[kPy], x[kTheta]);
       const MpcConfig& cfg = settings_.cfg; 
       double s_opt = proj.s + (settings_.delay_compensation ? proj.closest.v_ref * cfg.tau : 0);
       prepare(ref, s_opt);
       return feedback(x);
    }

}  // namespace mpc