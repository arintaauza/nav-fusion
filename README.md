# nav-fusion

A sensor fusion library that combines IMU and GPS measurements using an **Extended Kalman Filter** to estimate position, velocity, and attitude — designed with quantum inertial sensors in mind.

(Sensor fusion library using EKF to estimate position, velocity, and attitude, designed to be compatible with future quantum inertial sensors.)

The same EKF and Python analysis tools work across the full sensor performance spectrum, from a consumer MEMS chip during development to an atom-interferometry-based inertial sensor in a GPS-denied environment.

---

## Why this architecture

| Component | Language | Reason |
|-----------|----------|--------|
| Coordinate transforms (WGS-84, rotation) | **C++** | Eigen for fast matrix math; demonstrates interoperability with existing C++ codebases common in aerospace and defence |
| EKF state estimator | **Rust** | Memory safety and zero-cost abstractions for numerically sensitive, long-running code |
| Data processing & analysis | **Python** | NumPy / Pandas / SciPy / Matplotlib for the research workflow |

Each layer exposes a **Python binding** (pybind11 for C++, PyO3 for Rust) so the full pipeline can be driven from a Jupyter notebook or a Python script.

---

## Repository layout

```
nav-fusion/
│
├── cpp/                        C++ math primitives
│   ├── include/nav_math.hpp    Rotation matrices, WGS-84 coordinate transforms
│   ├── src/nav_math.cpp        Implementations
│   ├── bindings/py_nav_math.cpp  pybind11 → nav_fusion_cpp Python module
│   └── CMakeLists.txt
│
├── src/                        Rust EKF library
│   ├── lib.rs
│   ├── imu/mod.rs              IMU measurement model and noise spec
│   ├── gps/mod.rs              GPS measurement model
│   ├── ekf/mod.rs              15-state Extended Kalman Filter
│   ├── simulation.rs           Synthetic trajectory generator (for testing)
│   └── python_bindings.rs      PyO3 → nav_fusion_rs Python module
│
├── python/nav_fusion/          Python analysis toolkit
│   ├── __init__.py             Imports from both C++ and Rust extensions
│   ├── pipeline.py             End-to-end filter pipeline
│   ├── analysis.py             Metrics, Allan deviation, PSD (pandas / scipy)
│   └── visualization.py        Trajectory and error plots (matplotlib)
│
├── tests/integration_tests.rs  Rust integration tests
├── benches/ekf_benchmark.rs    Criterion benchmarks
├── python/tests/
│   ├── test_ekf.py             Pure-Python EKF tests (no extensions needed)
│   └── test_pipeline.py        Extension integration + analysis tests (pytest)
├── demo.ipynb                  End-to-end demo notebook
│
├── Cargo.toml
└── pyproject.toml              maturin (Rust) + cmake (C++) build config
```

---

## Algorithm overview

### State vector (15 elements)

```
x = [ p_N  p_E  p_D          position, NED [m]
      v_N  v_E  v_D          velocity, NED [m/s]
      φ    θ    ψ            attitude, Euler ZYX [rad]
      b_ax b_ay b_az         accelerometer bias [m/s²]
      b_gx b_gy b_gz ]       gyroscope bias [rad/s]
```

### Predict step (IMU at ~100–400 Hz)

```
ṗ = v
v̇ = R(euler) · (a_imu − b_a) + g_NED
ė = T(euler) · (ω_imu − b_g)
```

Covariance propagated with first-order discrete Jacobian.

### Update step (GPS at 1–10 Hz)

Loosely-coupled: GPS provides a position (and optionally velocity) fix.
Innovation covariance uses the Joseph form for numerical stability.

---

## Sensor performance grades

The `ImuNoiseSpec` struct is parameterised so the same filter runs unchanged across hardware generations:

| Grade | Accel noise [m/s²/√Hz] | Gyro noise [°/hr] | Typical platform |
|-------|------------------------|-------------------|-----------------|
| Consumer MEMS | 0.014 | ~10 | Phones, small UAVs |
| Tactical | 0.001 | ~1 | Land vehicles, aircraft |
| Navigation | 5 × 10⁻⁵ | ~0.01 | Aircraft, submarines |
| **Quantum (atom interferometry)** | **~10⁻⁸** | **~10⁻⁴** | GPS-denied precision nav |

---

## Build & run

### Prerequisites

- Rust ≥ 1.75 — [rustup.rs](https://rustup.rs)
- CMake ≥ 3.20, a C++17 compiler, Eigen3
- Python ≥ 3.9, maturin (`pip install maturin`)

### Rust library + tests

```bash
cargo test
cargo bench
```

Benchmark results on an Intel Core i5-8257U @ 1.40 GHz (macOS, `cargo bench --release`):

| Operation | Time |
|-----------|------|
| EKF predict (IMU step) | 2.6 µs |
| EKF GPS update | 4.4 µs |

At 100 Hz IMU rate, the filter consumes < 0.03% of a single core.

### C++ extension

```bash
pip install pybind11
cmake -S cpp -B cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$(python -m pybind11 --cmakedir)
cmake --build cpp/build
cp cpp/build/nav_fusion_cpp*.so python/
```

### Python package (both extensions)

```bash
python -m venv .venv && source .venv/bin/activate
pip install maturin pybind11 numpy pandas scipy matplotlib pytest
maturin develop --features python   # builds Rust extension in-place
pip install -e ".[dev]"
```

### Run the tests

```bash
PYTHONPATH=python pytest python/tests/ -v
```

### Demo notebook

```bash
PYTHONPATH=python jupyter notebook demo.ipynb
```

The notebook runs the full simulate → EKF → analyse → plot pipeline and includes
a MEMS vs quantum sensor comparison showing the accuracy improvement from
atom-interferometry-grade inertial sensing.

---

## Development note

The project architecture, module structure, skeleton code, and documentation
were designed in collaboration with [Claude](https://claude.ai) (Anthropic).
All algorithm implementations — the rotation Jacobians, EKF predict/update
steps, coordinate transforms, and analysis tools — are written by the author.

This reflects a deliberate workflow: AI assistance for scaffolding and
architectural guidance, human expertise for the technical content.
