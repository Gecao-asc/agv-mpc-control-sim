#pragma once

#include <string>
#include <vector>

#include "mpc/config.hpp"

namespace mpc {

struct PathPoint { double x = 0.0; double y = 0.0; };

struct RefPoint {
    double s = 0.0; // 弧长 (m)
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0; // 路径航向，包角到 (-pi, pi]
    double kappa = 0.0; // 带符号曲率 (1/m)，>0 左转
    double v_ref = 0.0; // 速度剖面 (m/s)
    double omega_ref = 0.0; // v_ref * kappa (rad/s)
    double corridor = 0.0; // |ey| 走廊半宽界 (m)
};

struct ReferencePath {
    std::vector<RefPoint> points;
    double length = 0.0;
};

struct Projection {
    double s = 0.0;
    double ey = 0.0; // >0 = 小车在路径左侧
    double e_theta = 0.0;
    double dist = 0.0;
    RefPoint closest;
};

std::vector<PathPoint> loadPathCsv(const std::string& path);

double pathLength(const std::vector<PathPoint>& pts);

double speedLimit(double kappa, const MpcConfig& cfg);

ReferencePath buildReference(const std::vector<PathPoint>& pts,const MpcConfig& cfg);

std::vector<double> corridorBounds(const std::vector<double>& clearances,const MpcConfig& cfg);

void applyCorridor(ReferencePath& ref,const std::vector<double>& clearances,const MpcConfig& cfg);

RefPoint pointAt(const ReferencePath& ref, double s);

Projection project(const ReferencePath& ref, double px, double py, double theta);

}