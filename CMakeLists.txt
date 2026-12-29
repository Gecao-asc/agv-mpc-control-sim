cmake_minimum_required(VERSION 3.21)
project(agv_mpc_control_sim CXX)

# C++17 for the whole project (plan v1.3)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  # /W4: high warning level; /utf-8: source files are UTF-8 (Chinese comments)
  add_compile_options(/W4 /utf-8)
endif()

# Dependencies come from vcpkg (see vcpkg.json). The toolchain file is
# wired in CMakePresets.json, so plain `cmake --preset windows` works.
find_package(Eigen3 CONFIG REQUIRED)
find_package(OsqpEigen CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)

# Core algorithm library (D2: kinematics, D3: reference,
# D4: linearization, D5: dare, D6: ocp condensing,
# D7: qp constraints + scaling, D8: qp solvers,
# D9: mpc controller).
add_library(mpc_core
src/kinematics.cpp
src/reference.cpp
src/linearization.cpp
src/dare.cpp
src/ocp_problem.cpp
src/qp_problem.cpp
src/qp_solver.cpp
src/controller.cpp
src/trigger_policy.cpp
src/safety.cpp
src/simulator.cpp
src/baselines.cpp
src/experiment.cpp 
) 
target_include_directories(mpc_core PUBLIC include)
target_link_libraries(mpc_core PUBLIC Eigen3::Eigen OsqpEigen::OsqpEigen)
# Smoke executable: proves Eigen + compiler work end to end (D1).
add_executable(mpc_smoke src/main.cpp)
target_link_libraries(mpc_smoke PRIVATE mpc_core)
# D3 demo: builds the reference profile CSV from a path CSV.
add_executable(reference_demo src/reference_demo.cpp)
target_link_libraries(reference_demo PRIVATE mpc_core)
add_executable(exp1_controllers experiments/exp1_controllers.cpp)
target_link_libraries(exp1_controllers PRIVATE mpc_core)
add_executable(exp2_sweep experiments/exp2_sweep.cpp)
target_link_libraries(exp2_sweep PRIVATE mpc_core)
add_executable(exp2_narrow experiments/exp2_narrow.cpp)
target_link_libraries(exp2_narrow PRIVATE mpc_core)
add_executable(exp5_timing experiments/exp5_timing.cpp)
target_link_libraries(exp5_timing PRIVATE mpc_core)
add_executable(exp3_robustness experiments/exp3_robustness.cpp)
target_link_libraries(exp3_robustness PRIVATE mpc_core)
add_executable(exp6_trigger experiments/exp6_trigger.cpp)
target_link_libraries(exp6_trigger PRIVATE mpc_core)
add_executable(exp4_localization experiments/exp4_localization.cpp)
target_link_libraries(exp4_localization PRIVATE mpc_core)
add_executable(demo_trajectory experiments/demo_trajectory.cpp)
target_link_libraries(demo_trajectory PRIVATE mpc_core)
# Unit tests (GoogleTest). Algorithm test files are added day by day.
enable_testing()
add_executable(mpc_tests
tests/test_smoke.cpp
tests/test_kinematics.cpp
tests/test_reference.cpp
tests/test_linearization.cpp
tests/test_dare.cpp
tests/test_condensing.cpp
tests/test_qp_problem.cpp
tests/test_qp_solver.cpp
tests/test_controller.cpp
tests/test_safety_trigger.cpp
tests/test_simulator.cpp
tests/test_baselines.cpp
tests/test_experiment.cpp 
tests/test_exp2.cpp 
tests/test_exp5.cpp
tests/test_exp3.cpp
tests/test_exp6.cpp
tests/test_exp4.cpp 
) 
target_link_libraries(mpc_tests PRIVATE
GTest::gtest_main
mpc_core
OsqpEigen::OsqpEigen

) 
include(GoogleTest)
gtest_discover_tests(mpc_tests)