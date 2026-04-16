# CI Walkthrough — nav-fusion

Personal notes on how CI works and how this project's pipeline is designed.

---

## What CI actually does

Every time you push code (or open a pull request), CI runs a script on a fresh
machine in the cloud. That script builds your code and runs your tests. If anything
fails, the push is flagged red.

The value is: you catch breakage immediately, and you can't accidentally ship code
that "works on my machine" but fails to build elsewhere.

---

## GitHub Actions vocabulary

```
Workflow   — the whole CI config (one .yml file in .github/workflows/)
Job        — a group of steps that run on one machine
Step       — a single command or reusable action
Runner     — the cloud machine that executes a job (e.g. ubuntu-latest)
Trigger    — what causes the workflow to run (push, pull_request, schedule...)
```

Jobs in the same workflow run **in parallel by default**. You can make one job
wait for another with `needs:`.

---

## The dependency problem specific to this project

This project has three separate build systems that must run in the right order
before Python tests can pass:

```
1. cmake     → builds nav_fusion_cpp.so   (C++ / pybind11)
2. maturin   → builds nav_fusion_rs.so    (Rust / PyO3)
3. pytest    → imports both .so files and runs tests
```

`cargo test` (pure Rust unit tests) does not need either .so — it can run
independently at any time.

So the dependency graph looks like this:

```
push
 ├── Job: rust-tests
 │    └── cargo test              (pure Rust, no Python feature)
 │
 └── Job: integration
      ├── cmake build  ──────────────────────┐
      ├── maturin develop                    ├──► pytest
      └── (both must finish before pytest)   │
```

Two jobs lets `cargo test` run in parallel with the C++ build, shaving time.

---

## Caching

Rust compiles slowly. Without caching, every CI run recompiles all dependencies
from scratch (~2–5 min extra). The `Swatinem/rust-cache@v2` action caches the
`~/.cargo` directory and the `target/` folder between runs. First run is slow;
subsequent runs are fast.

---

## The workflow file

Save this as `.github/workflows/ci.yml`:

```yaml
name: CI

# Run on every push to main and on every pull request.
on:
  push:
    branches: [main]
  pull_request:

jobs:

  # ── Job 1: pure Rust unit tests ──────────────────────────────────────────
  # Tests in src/ekf/mod.rs, src/math/mod.rs, src/simulation.rs etc.
  # Does NOT use the `python` feature — no PyO3 needed here.
  rust-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: dtolnay/rust-toolchain@stable   # installs the Rust compiler

      - uses: Swatinem/rust-cache@v2          # cache cargo + target/

      - run: cargo test

  # ── Job 2: full integration (C++ + Rust-Python + pytest) ─────────────────
  # Builds both extensions and runs the Python test suite.
  integration:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      # Eigen3 is a system package on Ubuntu.
      - name: Install Eigen3
        run: sudo apt-get install -y libeigen3-dev

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      # pybind11 provides the cmake config directory that CMakeLists.txt needs.
      # maturin builds the Rust Python extension.
      # The rest are runtime dependencies for pytest.
      - name: Install Python dependencies
        run: pip install pybind11 maturin pytest pandas numpy scipy matplotlib

      # Build the C++ pybind11 extension.
      # CMAKE_PREFIX_PATH tells cmake where to find pybind11's cmake files.
      - name: Build C++ extension
        run: |
          cmake -S cpp -B cpp/build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_PREFIX_PATH=$(python -m pybind11 --cmakedir)
          cmake --build cpp/build

      # Make the C++ .so importable by adding its build dir to PYTHONPATH.
      # The file is named nav_fusion_cpp.cpython-311-*.so — Python finds it
      # by directory, not by full name.
      - name: Add C++ extension to Python path
        run: echo "PYTHONPATH=$PYTHONPATH:$(pwd)/cpp/build" >> $GITHUB_ENV

      - uses: dtolnay/rust-toolchain@stable
      - uses: Swatinem/rust-cache@v2

      # maturin develop installs the Rust extension into the active venv,
      # making `import nav_fusion_rs` work. --features python enables PyO3.
      - name: Build Rust Python extension
        run: maturin develop --features python

      - name: Run tests
        run: pytest python/tests/ -v
```

---

## Reading a CI failure

When a step fails, GitHub shows the log for that step. Common patterns:

| What you see | What it means |
|---|---|
| `CMake Error: Could not find Eigen3` | apt-get step failed, or Eigen version mismatch |
| `error[E0507]: cannot move out of borrowed content` | Rust compile error — fix the code |
| `ModuleNotFoundError: nav_fusion_cpp` | C++ .so not on PYTHONPATH, or cmake step failed |
| `ModuleNotFoundError: nav_fusion_rs` | maturin develop failed |
| `FAILED python/tests/...` | Test logic failure — the build worked but a test asserts wrong |

Click the red X on the failed job → expand the failed step → read from the first
`error:` line, not the bottom of the log.

---

## How to add it to the repo

```bash
mkdir -p .github/workflows
# paste the yaml above into .github/workflows/ci.yml
git add .github/workflows/ci.yml
git commit -m "Add GitHub Actions CI"
git push
```

The Actions tab on GitHub will show the run in real time.
