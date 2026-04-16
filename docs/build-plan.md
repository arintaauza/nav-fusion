# Implementation Build Plan

Work through the phases in order — each phase's output is used by the next.

---

## Phase 1 — C++ math primitives

**Files:** `cpp/src/nav_math.cpp`
**Why first:** standalone functions, no dependencies, easiest to verify.

1. **`rotation_matrix(roll, pitch, yaw)`**
   - Compute `c1/s1` (roll), `c2/s2` (pitch), `c3/s3` (yaw)
   - Assemble the 3×3 ZYX matrix directly from the formula in the header
   - Verify: `R(0,0,0) == I`,  `R·Rᵀ == I`,  `det(R) == 1`

2. **`euler_rate_matrix(roll, pitch, yaw)`**
   - Fill the 3×3 T matrix using `tan(pitch)` and `1/cos(pitch)`
   - Add a guard: throw if `|pitch| > ~1.4 rad`
   - Verify: `T(0,0,0) == I`

3. **`lla_to_ecef`** — compute prime vertical radius N, then X/Y/Z from WGS-84 formula
4. **`ecef_to_ned_rotation`** — 3×3 rotation matrix from reference lat/lon
5. **`lla_to_ned`** — call (3) and (4), return `R * (ecef_target − ecef_ref)`
6. **`NedConverter`** — cache `ecef_ref` and `R` in the constructor; use them in `to_ned`

**Check:**
```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
```
Should produce `nav_fusion_cpp.so` with no errors.

---

## Phase 2 — Rust math primitives

**Files:** `src/math/mod.rs`
**Why second:** EKF and simulator both depend on these. The Jacobians have
a built-in finite-difference test that will immediately catch sign errors.

7. **`rotation_matrix`** — same formula as C++, using `nalgebra::Matrix3`
8. **`euler_rate_matrix`**
9. **`skew_symmetric`** — 3 lines
10. **`drot_vec_deuler`** — compute column-by-column: `dR/dφ·v`, `dR/dθ·v`, `dR/dψ·v`
11. **`deulerrate_vec_deuler`** — same approach for the T matrix

**Check:**
```bash
cargo test math
```
The finite-difference tests in `src/math/mod.rs` will fail if any Jacobian
column has a wrong sign or index.

---

## Phase 3 — Simulation

**Files:** `src/simulation.rs`
**Why third:** gives you synthetic ground-truth data to feed into the EKF
before the EKF exists, so each step can be tested independently.

12. **`trajectory_at(t)`**
    - `CircularLevel`: `p = [r·cos(ωt), r·sin(ωt), 0]`, differentiate for `v` and `a`
    - `Straight`: constant velocity, position = `vel * t`
13. **`Simulator::run`** — loop over IMU epochs; for each:
    - call `trajectory_at(t)` for position/velocity/acceleration/euler
    - compute true specific force: `f_body = Rᵀ · (a_NED − g_NED)`
    - compute body angular rate from euler rate via inverse Euler-rate matrix
    - add bias + white noise
    - emit a GPS fix at the lower rate
14. **`Simulator::truth_at`** — just calls `trajectory_at`, returns `(pos, vel, euler)`

**Check:**
```bash
cargo test simulation
```
The circular trajectory should close (start ≈ end position) after one period.

---

## Phase 4 — EKF (bottom-up)

**Files:** `src/ekf/mod.rs`
**Why bottom-up:** build helpers first so `predict` is assembling
already-tested pieces rather than one monolithic function.

15. **`initialise`** — write the 15 state vector entries; build diagonal P from `config.init_*_std²`
16. **`build_qc`** — diagonal 12×12 matrix from the four noise density values squared
17. **`build_g(R, T)`** — place R, T, and two I₃ blocks in their correct row/column slots
18. **`build_fc(euler, a_corr, w_corr, R, T)`** — assemble using `drot_vec_deuler` and `deulerrate_vec_deuler`
19. **`predict`** — Euler-integrate state, form `Fd = I + Fc·dt`, propagate `P⁺ = Fd·P·Fdᵀ + G·Qc·Gᵀ·dt`
20. **`kalman_update_3dof`** — compute S, invert, compute K, apply Joseph-form `P⁺`
21. **`update_gps`** — build H (I₃ in position columns or velocity columns), call `kalman_update_3dof`
22. **`state()`** — extract vectors from state indices, std from `sqrt(P diagonal)`

**Check:**
```bash
cargo test ekf
```
- Stationary IMU `[0, 0, −g]` → velocity stays zero after predict
- GPS update → position uncertainty decreases
- Covariance stays positive definite over 100 cycles

---

## Phase 5 — Python analysis layer

**Files:** `python/nav_fusion/analysis.py`, `pipeline.py`, `visualization.py`
**Why fifth:** both extensions are built by now; test everything from Python.

23. **`analysis.load_imu_csv`** — `pd.read_csv`, validate columns, set time index
24. **`analysis.load_gps_csv`** — same
25. **`analysis.allan_deviation`** — loop over averaging times, compute overlapping variance, return `(tau, sqrt(avar))`
26. **`analysis.compute_psd`** — `scipy.signal.welch(data, fs=1/dt, nperseg=nperseg)`
27. **`analysis.compute_metrics`** — numpy array arithmetic for RMS/max errors, NEES, 2-σ capture rate
28. **`pipeline.FilterPipeline.initialise`** — call `self.ekf.initialise(...)` with the supplied values and zero biases
29. **`pipeline.FilterPipeline.run`** — iterate IMU rows, call `predict`; on GPS epochs call `ned_converter.to_ned` then `update_gps`; return `pd.DataFrame`
30. **Visualization functions** — a handful of `matplotlib` calls each; implement in any order

**Check:**
```bash
pytest python/tests/ -v
```

---

## Phase 6 — Integration tests & benchmarks

31. Fill `tests/integration_tests.rs` — run simulator → filter, assert RMS position error < threshold
32. Fill test bodies in `python/tests/test_pipeline.py`

**Check:**
```bash
cargo test
cargo bench --no-run   # verifies benchmarks compile
pytest python/tests/
```

---

## Week schedule

Maps the phases above to calendar days assuming ~6–7 hours of focused work per day.

### Day 1 — Math layer (Phase 2)
Items 9–11: `skew_symmetric`, `drot_vec_deuler`, `deulerrate_vec_deuler`.
Fill in the four unit tests in `src/math/mod.rs`, especially the finite-difference
checks. These are the correctness oracle for everything downstream — a wrong sign here
will silently corrupt the EKF Fc matrix.

### Day 2 — EKF predict (Phase 4, items 15–19)
`initialise`, `build_qc`, `build_g`, `build_fc`, `predict`.
Build bottom-up: each helper is tested before being composed into `predict`.
Milestone: `stationary_imu_produces_zero_velocity` passes.

### Day 3 — EKF update (Phase 4, items 20–22)
`kalman_update_3dof`, `update_gps`, `state`.
Run the remaining unit tests: position pulled toward GPS fix, uncertainty decreases,
covariance stays positive definite over 100 cycles.

### Day 4 — Simulator + Python pipeline (Phase 3 + Phase 5)
Items 12–14: circular and straight trajectory, simulation loop.
Items 28–29: `FilterPipeline.initialise` and `FilterPipeline.run`.

### Day 5 — Integration test: simulate → filter → error plot (Phase 6)
Run the full loop. If the filter diverges:
- Check signs in `build_fc` against the process-model equations in the docstring.
- Check `dt` scaling — `G·Qc·Gᵀ·dt` vs `Fd·P·Fdᵀ`.
- Re-run the Jacobian FD tests from Day 1 as a regression check.

Deliverable: a matplotlib plot showing position error over time with a ±3σ band.

### Day 6 — CI + analysis polish (Phase 5 items 23–27 + CI)
- Fill `analysis.py`: Allan deviation, PSD, `compute_metrics`.
- Write GitHub Actions: C++ cmake → `cargo test` → `maturin develop` → `pytest`.

### Day 7 — Buffer / polish
- README: add a Results section with the trajectory plot and RMSE table.
- Run `cargo bench` and record EKF throughput.
- Stretch: swap in `ImuNoiseSpec::quantum()` and show the tighter error bounds.

---

## Critical path

```
Day 1: Jacobians (FD-verified)
  └─► Day 2: build_fc, predict
        └─► Day 3: update_gps
              └─► Day 5: Integration test
Day 4: Simulator ─────────────────────────────────────┘
```

The Jacobians on Day 1 are the single highest-leverage item. Everything else composes on top of them.
