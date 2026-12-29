// Demo: one closed-loop episode (seed 0, corridor on)
// exported per cycle for the README GIF.
#include "mpc/baselines.hpp"
#include "mpc/controller.hpp"
#include "mpc/experiment.hpp"
#include "mpc/reference.hpp"
#include "mpc/types.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace mpc;

int main() {
  const MpcConfig cfg;
  const ReferencePath ref =
      buildReference(loadPathCsv("data/reference_path.csv"), cfg);
  const std::vector<InitialOffset> offsets = generateInitialOffsets(20);

  MpcControllerSettings settings;  // corridor on by default
  MpcTrackingController controller(settings);
  const EpisodeSettings episode;
  const State x0 =
      makeInitialState(ref, offsets[0], episode.initial_speed);
  const EpisodeResult result =
      runEpisode(controller, ref, x0, episode);

  std::ofstream out("results/demo_trajectory.csv");
  if (!out) {
    std::cerr << "cannot open results CSV for writing\n";
    return 1;
  }
  out << std::fixed << std::setprecision(10);
  out << "time,px,py,theta,v,omega,ref_px,ref_py,lateral_error\n";
  for (const EpisodeSample& sample : result.samples) {
    const RefPoint closest = pointAt(ref, sample.s);
    out << sample.time << ',' << sample.state[kPx] << ','
        << sample.state[kPy] << ',' << sample.state[kTheta] << ','
        << sample.state[kV] << ',' << sample.state[kOmega] << ','
        << closest.x << ',' << closest.y << ','
        << sample.lateral_error << '\n';
  }
  std::cout << "success " << (result.success ? 1 : 0)
            << " lateral_rms " << result.lateral_rms
            << " arrival_time " << result.arrival_time << '\n';
  std::cout << "wrote results/demo_trajectory.csv\n";
  return result.failure_reason.empty() ? 0 : 1;
}