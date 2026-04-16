cmake_minimum_required(VERSION 3.20)
project(nav_fusion_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Dependencies ──────────────────────────────────────────────────────────────
# Install: brew install eigen  |  apt install libeigen3-dev
find_package(Eigen3 REQUIRED NO_MODULE)

# Install: pip install pybind11  then:  cmake -DCMAKE_PREFIX_PATH=$(python -m pybind11 --cmakedir)
find_package(pybind11 REQUIRED)

# ── Library target ────────────────────────────────────────────────────────────
add_library(nav_math STATIC
    src/nav_math.cpp
)

target_include_directories(nav_math PUBLIC include)
target_link_libraries(nav_math PUBLIC Eigen3::Eigen)

target_compile_options(nav_math PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native>
)

# ── Python extension (pybind11) ───────────────────────────────────────────────
pybind11_add_module(nav_fusion_cpp bindings/py_nav_math.cpp)
target_link_libraries(nav_fusion_cpp PRIVATE nav_math)

# ── Tests (optional, requires GoogleTest) ─────────────────────────────────────
option(BUILD_TESTS "Build C++ unit tests" OFF)

if(BUILD_TESTS)
    find_package(GTest REQUIRED)
    add_executable(nav_math_tests tests/test_nav_math.cpp)
    target_link_libraries(nav_math_tests PRIVATE nav_math GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(nav_math_tests)
endif()
