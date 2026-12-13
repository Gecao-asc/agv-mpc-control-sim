#include "mpc/reference.hpp"
#include "mpc/types.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <algorithm>
#include <cmath>

namespace mpc {

std::vector<PathPoint> loadPathCsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open path csv: " + path);
  }
  std::vector<PathPoint> pts;
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    for (char& ch : line) {
      if (ch == ',') ch = ' ';
    }
    std::istringstream ss(line);
    double x = 0.0;
    double y = 0.0;
    if (!(ss >> x >> y)) {
      if (first) {
        first = false;
        continue;  // 表头行，跳过
      }
      throw std::runtime_error("bad line in path csv: " + line);
    }
    first = false;
    pts.push_back({x, y});
  }
  if (pts.size() < 2) {
    throw std::runtime_error("path csv has fewer than 2 points: " + path);
  }
  return pts;
}

double pathLength(const std::vector<PathPoint>& pts) {
  double total = 0.0;
  for (std::size_t i = 1; i < pts.size(); ++i) {
    total += std::hypot(pts[i].x - pts[i - 1].x,
                        pts[i].y - pts[i - 1].y);
  }
  return total;
}

ReferencePath buildReference(const std::vector<PathPoint>& pts, const MpcConfig& cfg) {
    if (pts.size() < 2 || !validateConfig(cfg)) {
        throw std::invalid_argument("buildReference: bad input");
    }

    // 1) 累计弧长
    std::vector<double> cum(pts.size(), 0.0);
    for (std::size_t i = 1; i < pts.size(); ++i) {
        cum[i] = cum[i - 1] + std::hypot(pts[i].x - pts[i - 1].x,
                                        pts[i].y - pts[i - 1].y);
    }
    const double length = cum.back();
    if (length < 1e-9) {
        throw std::invalid_argument("buildReference: zero-length path");
    }

    // 2) 等距重采样 + 终点原样追加
    ReferencePath ref;
    ref.length = length;
    std::size_t seg = 1;
    for (double s = 0.0; s < length; s += cfg.ds_ref) {
        while (seg < pts.size() - 1 && cum[seg] < s) ++seg;
        const double seg_len = cum[seg] - cum[seg - 1];
        const double t = seg_len > 0.0 ? (s - cum[seg - 1]) / seg_len : 0.0;
        RefPoint p;
        p.s = s;
        p.x = pts[seg - 1].x + t * (pts[seg].x - pts[seg - 1].x);
        p.y = pts[seg - 1].y + t * (pts[seg].y - pts[seg - 1].y);
        ref.points.push_back(p);
    }
    RefPoint last;
    last.s = length;
    last.x = pts.back().x;
    last.y = pts.back().y;
    ref.points.push_back(last);

    const int n = static_cast<int>(ref.points.size());

    // 3) 航向：中心差分，端点单侧
    for (int i = 0; i < n; ++i) {
        const int lo = std::max(i - 1, 0);
        const int hi = std::min(i + 1, n - 1);
        ref.points[i].theta =
            std::atan2(ref.points[hi].y - ref.points[lo].y,
                    ref.points[hi].x - ref.points[lo].x);
    }

    // 4) 曲率：三点外接圆，半窗 K=3
    const int kHalfWindow = 3;
    for (int i = kHalfWindow; i < n - kHalfWindow; ++i) {
        const RefPoint& a = ref.points[i - kHalfWindow];
        const RefPoint& b = ref.points[i];
        const RefPoint& c = ref.points[i + kHalfWindow];
        const double cross =
            (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        const double ab = std::hypot(b.x - a.x, b.y - a.y);
        const double bc = std::hypot(c.x - b.x, c.y - b.y);
        const double ca = std::hypot(a.x - c.x, a.y - c.y);
        ref.points[i].kappa = 2.0 * cross / (ab * bc * ca);
    }
    for (int i = 0; i < kHalfWindow && i < n; ++i) {
        ref.points[i].kappa =
            ref.points[std::min(kHalfWindow, n - 1)].kappa;
    }
    for (int i = std::max(n - kHalfWindow, 0); i < n; ++i) {
        ref.points[i].kappa =
            ref.points[std::max(n - kHalfWindow - 1, 0)].kappa;
    }

    // 5) 速度剖面：曲率上限 + 前后向扫描
    for (int i = 0; i < n; ++i) {
        ref.points[i].v_ref = speedLimit(ref.points[i].kappa, cfg);
    }
    ref.points.front().v_ref = 0.0;
    ref.points.back().v_ref = 0.0;
    for (int i = 1; i < n; ++i) {
        const double ds = ref.points[i].s - ref.points[i - 1].s;
        const double v_prev = ref.points[i - 1].v_ref;
        ref.points[i].v_ref =
            std::min(ref.points[i].v_ref,
                    std::sqrt(v_prev * v_prev + 2.0 * cfg.a_max * ds));
    }
    for (int i = n - 2; i >= 0; --i) {
        const double ds = ref.points[i + 1].s - ref.points[i].s;
        const double v_next = ref.points[i + 1].v_ref;
        ref.points[i].v_ref =
            std::min(ref.points[i].v_ref,
                    std::sqrt(v_next * v_next + 2.0 * cfg.a_max * ds));
    }
    for (int i = 0; i < n; ++i) {
        ref.points[i].omega_ref =
            ref.points[i].v_ref * ref.points[i].kappa;
    }
    return ref;
}

double speedLimit(double kappa, const MpcConfig& cfg){
    if(std::abs(kappa) < 1e-9){
        return cfg.v_max;
    }
    return std::min(cfg.v_max, std::sqrt(cfg.a_lat_max / std::abs(kappa)));
}

RefPoint pointAt(const ReferencePath& ref, double s){
    s = std::clamp(s, 0.0, ref.length);
    int hi = 1;
    const int n = static_cast<int>(ref.points.size());
    while (hi < n - 1 && ref.points[hi].s < s) {
    ++hi;
    }
    const RefPoint& a = ref.points[hi - 1];  // 左邻居，a.s <= s
    const RefPoint& b = ref.points[hi];      // 右邻居，b.s >= s
    const double t = (s - a.s) / (b.s - a.s);
    RefPoint p;
    p.s = s;
    p.x = a.x + t * (b.x - a.x);
    p.y = a.y + t * (b.y - a.y);
    p.kappa = a.kappa + t * (b.kappa - a.kappa);
    p.v_ref = a.v_ref + t * (b.v_ref - a.v_ref);
    p.corridor = a.corridor + t * (b.corridor - a.corridor);
    p.theta = wrapAngle(a.theta + t * wrapAngle(b.theta - a.theta));
    p.omega_ref = p.v_ref * p.kappa;
    return p;
}

Projection project(const ReferencePath& ref, double px, double py, double theta){
    const int n = static_cast<int>(ref.points.size());
    int best_seg = 0;
    double best_t = 0.0;
    double best_dist2 = 1e18;
    for (int i = 0; i + 1 < n; ++i) {
        const RefPoint& a = ref.points[i];
        const RefPoint& b = ref.points[i + 1];
        const double dx = b.x - a.x;
        const double dy = b.y - a.y;
        const double len2 = dx * dx + dy * dy;
        double t = len2 > 0.0
                    ? ((px - a.x) * dx + (py - a.y) * dy) / len2
                    : 0.0;
        t = std::clamp(t, 0.0, 1.0);
        const double cx = a.x + t * dx;
        const double cy = a.y + t * dy;
        const double dist2 = (px - cx) * (px - cx) +
                            (py - cy) * (py - cy);
        if (dist2 < best_dist2) {
            best_dist2 = dist2;
            best_seg = i;
            best_t = t;
        }
    }

    const RefPoint& a = ref.points[best_seg];
    const RefPoint& b = ref.points[best_seg + 1];
    Projection out;
    out.s = a.s + best_t * (b.s - a.s);
    out.closest = pointAt(ref, out.s);
    out.ey = (px - out.closest.x) * (-std::sin(out.closest.theta)) +
            (py - out.closest.y) * std::cos(out.closest.theta);
    out.e_theta = wrapAngle(theta - out.closest.theta);
    out.dist = std::sqrt(best_dist2);
    return out;

}

std::vector<double> corridorBounds(const std::vector<double>& clearances, const MpcConfig& cfg) {
    std::vector<double> bounds;
    bounds.reserve(clearances.size());
    for (double clearance : clearances) {
        bounds.push_back(std::max(clearance - cfg.robot_radius -
                                    cfg.corridor_margin,
                                cfg.corridor_min));
    }
    return bounds;
}

void applyCorridor(ReferencePath& ref,const std::vector<double>& clearances,const MpcConfig& cfg) {
    if (clearances.size() != ref.points.size()) {
        throw std::invalid_argument(
            "applyCorridor: clearance size mismatch");
    }
    const std::vector<double> bounds = corridorBounds(clearances, cfg);
    for (std::size_t i = 0; i < ref.points.size(); ++i) {
        ref.points[i].corridor = bounds[i];
    }
}
}  // namespace mpc