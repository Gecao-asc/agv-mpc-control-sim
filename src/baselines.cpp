#include "mpc/baselines.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mpc/safety.hpp"

namespace mpc{
    namespace {
        bool finitePositive(double value){
            return std::isfinite(value) && value > 0.0;
        }

        bool finiteNonNegative(double value){
            return std::isfinite(value) && value >= 0.0;
        }

        void validateCfg(const MpcConfig& cfg, const char* who){
            if(!finitePositive(cfg.dt) || !finitePositive(cfg.v_max) ||
               !finitePositive(cfg.omega_max) || !finitePositive(cfg.a_max) ||
               !finitePositive(cfg.alpha_max) || !validateConfig(cfg)){
                throw std::invalid_argument(who);
            } 
        }

        void validateInputs(const ReferencePath& ref, const State& x, const char* who){
            if(ref.points.size() < 2 || !finitePositive(ref.length) ||
               !x.allFinite()){
                throw std::invalid_argument(who);
            }
        }
    }

    PurePursuitController::PurePursuitController(
    PurePursuitSettings settings)
    : settings_(settings) {
        validateCfg(settings_.cfg,
                    "PurePursuitController: invalid cfg");
        if (!finitePositive(settings_.lookahead_min) ||
            !finitePositive(settings_.lookahead_max) ||
            settings_.lookahead_max < settings_.lookahead_min ||
            !std::isfinite(settings_.lookahead_base) ||
            settings_.lookahead_base < settings_.lookahead_min ||
            settings_.lookahead_base > settings_.lookahead_max ||
            !finiteNonNegative(settings_.lookahead_gain) ||
            !finitePositive(settings_.speed_gain) ||
            !finitePositive(settings_.yaw_rate_gain)) {
            throw std::invalid_argument(
                "PurePursuitController: invalid settings");
        }
    }

    void PurePursuitController::reset() {}

    Control PurePursuitController::step(const ReferencePath& ref, const State& x){
        validateInputs(ref, x, "PurePursuitController: invalid reference or state");
        const Projection projection = project(ref, x[kPx], x[kPy], x[kTheta]);
        if(!std::isfinite(projection.s)){
            throw std::invalid_argument("PurePursuitController: non-finite projection");
        }
        const double lookahead = std::clamp(settings_.lookahead_base 
                    + settings_.lookahead_gain * std::max(x[kV], 0.0),
                    settings_.lookahead_min, settings_.lookahead_max);
        const RefPoint target = pointAt(ref, projection.s + lookahead);
        if(!std::isfinite(target.x) || !std::isfinite(target.y)
        || !std::isfinite(target.v_ref)){
            throw std::invalid_argument("PurePursuitController: non-finite target");
        }
        const double dx = target.x - x[kPx];
        const double dy = target.y - x[kPy];
        const double cos_theta = std::cos(x[kTheta]);
        const double sin_theta = std::sin(x[kTheta]);
        const double x_body = cos_theta * dx + sin_theta * dy;
        const double y_body = -sin_theta * dx + cos_theta * dy;
        const double dist2 = x_body * x_body + y_body * y_body;
        const double kappa_cmd = dist2 > 1e-12 ? 2.0 * y_body / dist2 : 0.0;
        const double v_target = std::clamp(target.v_ref, 0.0, settings_.cfg.v_max);
        const double omega_target = std::clamp(v_target * kappa_cmd,
                    -settings_.cfg.omega_max, settings_.cfg.omega_max);
        Control u;
        u << settings_.speed_gain * (v_target - x[kV]), 
            settings_.yaw_rate_gain * (omega_target - x[kOmega]);
        return clampCommand(u, settings_.cfg);
    }

    PidController::PidController(PidSettings settings)
    : settings_(settings) {
        validateCfg(settings_.cfg, "PidController: invalid cfg");
        if (!finitePositive(settings_.lateral_gain) ||
            !finitePositive(settings_.speed_kp) ||
            !finiteNonNegative(settings_.speed_ki) ||
            !finiteNonNegative(settings_.speed_kd) ||
            !finitePositive(settings_.heading_kp) ||
            !finiteNonNegative(settings_.heading_ki) ||
            !finiteNonNegative(settings_.heading_kd) ||
            !finitePositive(settings_.yaw_rate_gain) ||
            !finitePositive(settings_.integral_speed_limit) ||
            !finitePositive(settings_.integral_heading_limit)) {
            throw std::invalid_argument(
                "PidController: invalid settings");
        }
    }

    void PidController::reset(){
        integral_speed_ = 0.0;
        integral_heading_ = 0.0;
        prev_speed_error_ = 0.0;
        prev_heading_error_ = 0.0;
        has_prev_ = false;
    }

    Control PidController::step(const ReferencePath& ref, const State& x){
        validateInputs(ref, x, "PidController: invalid reference or state");
        const Projection projection = project(ref, x[kPx], x[kPy], x[kTheta]);
        if(!std::isfinite(projection.ey) || !std::isfinite(projection.e_theta)
            || !std::isfinite(projection.closest.v_ref) 
            || !std::isfinite(projection.closest.omega_ref)){
              throw std::invalid_argument("PidController: non-finite projection");
        }

        const double dt = settings_.cfg.dt;
        const double v_ref = std::clamp(projection.closest.v_ref, 0.0, settings_.cfg.v_max);
        const double speed_error = v_ref - x[kV];
        const double heading_desired = -std::atan2(settings_.lateral_gain * projection.ey,
                std::max(v_ref, 0.2));
        const double heading_error = wrapAngle(heading_desired - projection.e_theta);
        const double speed_derivative = has_prev_ ? (speed_error - prev_speed_error_) / dt : 0.0;
        const double heading_derivative = has_prev_ ? 
                    wrapAngle(heading_error - prev_heading_error_) / dt : 0.0;
        // 纵向速度 PID + 条件积分抗饱和
        double tentative_integral_speed = std::clamp(integral_speed_ + speed_error * dt,
                        -settings_.integral_speed_limit, settings_.integral_speed_limit);
        double a_raw = settings_.speed_kp * speed_error
                        + settings_.speed_ki * tentative_integral_speed
                        + settings_.speed_kd * speed_derivative;
        if(std::abs(a_raw) > settings_.cfg.a_max && speed_error * a_raw > 0.0){
            tentative_integral_speed = integral_speed_;
            a_raw = settings_.speed_kp * speed_error
                    + settings_.speed_ki * tentative_integral_speed
                    + settings_.speed_kd * speed_derivative;
        }
        integral_speed_ = tentative_integral_speed;
        // 内环航向 PID + 条件积分抗饱和
        double tentative_integral_heading = std::clamp(integral_heading_ + heading_error * dt,
        -settings_.integral_heading_limit, settings_.integral_heading_limit);
        double omega_cmd = projection.closest.omega_ref
                            + settings_.heading_kp * heading_error
                            + settings_.heading_ki * tentative_integral_heading
                            + settings_.heading_kd * heading_derivative;
        double alpha_raw = settings_.yaw_rate_gain * (omega_cmd - x[kOmega]);
        if(std::abs(alpha_raw) > settings_.cfg.alpha_max
            && heading_error * alpha_raw > 0.0){
                tentative_integral_heading = integral_heading_;
                omega_cmd = projection.closest.omega_ref
                            + settings_.heading_kp * heading_error
                            + settings_.heading_ki * tentative_integral_heading
                            + settings_.heading_kd * heading_derivative;
                alpha_raw = settings_.yaw_rate_gain * (omega_cmd - x[kOmega]);
        }

        integral_heading_ = tentative_integral_heading;
        prev_speed_error_ = speed_error;
        prev_heading_error_ = heading_error;
        has_prev_ = true;
        Control u;
        u << a_raw, alpha_raw;
        return clampCommand(u, settings_.cfg);
    }

    MpcTrackingController::MpcTrackingController(
    MpcControllerSettings settings)
    : controller_(settings) {}

    Control MpcTrackingController::step(const ReferencePath& ref, const State& x){
        last_output_ = controller_.step(ref, x);
        return last_output_.u_cmd;
    }
    
    void MpcTrackingController::reset(){
        controller_.reset();
        last_output_ = MpcOutput{};
    }
}