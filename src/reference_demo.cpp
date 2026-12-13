#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "mpc/reference.hpp"

int main(int argc, char** argv) {
    const std::string in = argc > 1 ? argv[1] : "data/reference_path.csv";
    const std::string out =
    argc > 2 ? argv[2] : "results/reference_profile.csv";
    mpc::MpcConfig cfg;
    auto pts = mpc::loadPathCsv(in);
    auto ref = mpc::buildReference(pts, cfg);
    // Placeholder clearance until the D11 clearance grid lands:
    // constant 1.0 m gives corridor = 1.0 - 0.25 - 0.05 = 0.70 m.
    std::vector<double> clearances(ref.points.size(), 1.0);
    mpc::applyCorridor(ref, clearances, cfg);
    std::ofstream f(out);
    f << "s,x,y,theta,kappa,v_ref,omega_ref,corridor\n";double vmin = 1e9, smin = 0.0, kmax = 0.0;
    for (const auto& p : ref.points) {
    f << p.s << "," << p.x << "," << p.y << "," << p.theta << "," << p.kappa
    << "," << p.v_ref << "," << p.omega_ref << "," << p.corridor << "\n";
    if (p.s > 0.5 && p.s < ref.length - 0.5 && p.v_ref < vmin) {
    vmin = p.v_ref;
    smin = p.s;
    }
    kmax = std::max(kmax, std::fabs(p.kappa));
    }
    std::cout << "path length = " << ref.length
    << " m, points = " << ref.points.size() << "\n";
    std::cout << "max |kappa| = " << kmax << " 1/m\n";
    std::cout << "min v_ref (interior) = " << vmin << " m/s at s = " << smin
    << " m\n";
    std::cout << "profile written to " << out << "\n";
    return 0;
}