// D1 smoke program: proves the toolchain + Eigen work end to end.
// It solves a tiny linear system A x = b with a known answer.
// The real MPC code arrives from D2 onward (hand-written, day by day).

#include <Eigen/Dense>
#include <iomanip>
#include <iostream>

int main() {
  std::cout << "agv-mpc-control-sim smoke OK\n";
  std::cout << "Eigen version: " << EIGEN_WORLD_VERSION << "."
            << EIGEN_MAJOR_VERSION << "." << EIGEN_MINOR_VERSION << "\n";

  // A = [[2, 1], [1, 3]], b = [5, 10]  ->  x = [1, 3]
  Eigen::Matrix2d a;
  a << 2.0, 1.0,
       1.0, 3.0;
  Eigen::Vector2d b(5.0, 10.0);

  Eigen::Vector2d x = a.colPivHouseholderQr().solve(b);

  std::cout << std::fixed << std::setprecision(1);
  std::cout << "solution x0=" << x(0) << " x1=" << x(1) << "\n";
  return 0;
}
