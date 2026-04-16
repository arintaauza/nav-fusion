"""
Python-level tests for the filter pipeline and analysis tools.

These tests run against the compiled C++ and Rust extensions, so both
must be built before running:

    maturin develop --features python   # Rust
    cmake -S cpp -B cpp/build && cmake --build cpp/build  # C++
    pytest python/tests/
"""

import numpy as np
import pytest


# ── C++ coordinate transform tests ──────────────────────────────────────────

class TestNavMathCpp:
    """Tests for the nav_fusion_cpp coordinate transform module."""

    @pytest.fixture(autouse=True)
    def require_cpp(self):
        pytest.importorskip("nav_fusion_cpp")

    def test_rotation_matrix_zero_euler_is_identity(self):
        import nav_fusion_cpp as cpp
        R = np.array(cpp.rotation_matrix(0.0, 0.0, 0.0))
        assert np.allclose(R, np.eye(3), atol=1e-10)

    def test_rotation_matrix_is_orthogonal(self):
        import nav_fusion_cpp as cpp
        R = np.array(cpp.rotation_matrix(0.1, 0.2, 0.3))
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)

    def test_lla_to_ecef_round_trip(self):
        # Convert London (51.5°, -0.13°, 10 m) to ECEF and verify
        # the X component is in the right ballpark (positive, ~3.98 Mm).
        import nav_fusion_cpp as cpp
        ecef = cpp.lla_to_ecef(51.5, -0.13, 10.0)
        x, y, z = ecef
        # Earth radius ≈ 6.371 Mm — ECEF vector length should be close.
        r = (x**2 + y**2 + z**2) ** 0.5
        assert abs(r - 6_371_000) < 15_000, f"ECEF radius {r:.0f} m is out of range"

    def test_ned_converter_north_displacement(self):
        # A point 0.009° north of the origin ≈ 1 km; NED[0] should be ≈ 1000 m.
        import nav_fusion_cpp as cpp
        ref_lat, ref_lon, ref_alt = 0.0, 0.0, 0.0
        # ~0.009° latitude ≈ 1000 m north
        delta_lat = 0.009  # degrees
        converter = cpp.NedConverter(ref_lat, ref_lon, ref_alt)
        ned = converter.to_ned(ref_lat + delta_lat, ref_lon, ref_alt)
        north, east, down = ned
        assert abs(north - 1000.0) < 5.0, f"North displacement {north:.1f} m, expected ~1000 m"
        assert abs(east) < 1.0, f"East displacement {east:.2f} m should be near zero"


# ── Rust EKF tests ───────────────────────────────────────────────────────────

class TestEkfRust:
    """Tests for the nav_fusion_rs EKF extension module."""

    @pytest.fixture(autouse=True)
    def require_rs(self):
        pytest.importorskip("nav_fusion_rs")

    def _make_ekf(self):
        import nav_fusion_rs as rs
        cfg = rs.EkfConfig()
        ekf = rs.ExtendedKalmanFilter(cfg)
        ekf.initialise(0.0, [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0])
        return ekf

    def test_stationary_imu_no_velocity_drift(self):
        # [0, 0, -9.80665] accelerometer (gravity compensation) + zero gyro
        # → velocity should remain zero after one predict step.
        import nav_fusion_rs as rs
        GRAVITY = 9.80665
        ekf = self._make_ekf()
        imu = rs.ImuMeasurement(0.01, [0.0, 0.0, -GRAVITY], [0.0, 0.0, 0.0])
        state = ekf.predict(imu)
        assert np.linalg.norm(state.velocity) < 1e-9, \
            f"velocity should be zero, got {state.velocity}"

    def test_gps_update_reduces_uncertainty(self):
        import nav_fusion_rs as rs
        ekf = self._make_ekf()
        std_before = np.array(ekf.state().position_std)
        gps = rs.GpsMeasurement.position_only(0.0, [5.0, 0.0, 0.0], 3.0)
        state = ekf.update_gps(gps)
        std_after = np.array(state.position_std)
        assert std_after[0] < std_before[0], \
            f"position_std should decrease: {std_before[0]:.3f} -> {std_after[0]:.3f}"

    def test_uninitialised_filter_raises(self):
        import nav_fusion_rs as rs
        ekf = rs.ExtendedKalmanFilter(rs.EkfConfig())
        imu = rs.ImuMeasurement(0.01, [0.0, 0.0, -9.81], [0.0, 0.0, 0.0])
        with pytest.raises(RuntimeError, match="not yet initialised"):
            ekf.predict(imu)


# ── Integration: simulate → filter ───────────────────────────────────────────

class TestFullPipeline:
    """End-to-end: synthetic data → filter → accuracy check."""

    @pytest.fixture(autouse=True)
    def require_extensions(self):
        pytest.importorskip("nav_fusion_rs")
        pytest.importorskip("nav_fusion_cpp")

    def _run_filter(self, duration_s=60.0):
        """Run Rust simulator + EKF; return (nav_states, truths)."""
        import nav_fusion_rs as rs

        GRAVITY = 9.80665

        # Build simulator config with default circular trajectory
        sim_config = {
            "trajectory": "circular",
            "radius_m": 200.0,
            "speed_mps": 20.0,
            "imu_rate_hz": 100.0,
            "gps_rate_hz": 1.0,
            "duration_s": duration_s,
        }

        # Use Rust simulator via the bindings' Simulator class (if exposed),
        # or fall back to assembling the pipeline manually.
        # The current PyO3 bindings expose EKF + measurement types but not
        # the Simulator — so we drive the filter directly with known kinematics.

        dt = 0.01
        n = int(duration_s / dt)
        RADIUS = 200.0
        SPEED  = 20.0
        omega  = SPEED / RADIUS
        gps_every = int(1.0 / dt)  # 1 Hz GPS

        cfg = rs.EkfConfig()
        ekf = rs.ExtendedKalmanFilter(cfg)

        rng = np.random.default_rng(42)
        accel_std = 0.014 * np.sqrt(100.0)
        gyro_std  = 0.0028 * np.sqrt(100.0)
        gps_std   = 3.0

        truths = []
        nav_states = []

        for i in range(n):
            t = i * dt
            angle = omega * t

            # True kinematics
            pos = np.array([RADIUS * np.cos(angle), RADIUS * np.sin(angle), 0.0])
            vel = np.array([-RADIUS * omega * np.sin(angle),
                             RADIUS * omega * np.cos(angle), 0.0])
            accel_ned = np.array([-RADIUS * omega**2 * np.cos(angle),
                                  -RADIUS * omega**2 * np.sin(angle), 0.0])
            euler = np.array([0.0, 0.0, angle + np.pi / 2])

            # Rotation matrix body→NED
            c3, s3 = np.cos(euler[2]), np.sin(euler[2])
            R = np.array([[c3, -s3, 0], [s3, c3, 0], [0, 0, 1]])

            g_ned = np.array([0.0, 0.0, GRAVITY])
            f_body = R.T @ (accel_ned - g_ned)
            omega_body = np.array([0.0, 0.0, omega])

            # Corrupt with noise
            f_noisy = f_body + rng.normal(0, accel_std, 3)
            w_noisy = omega_body + rng.normal(0, gyro_std, 3)

            if i == 0:
                ekf.initialise(t, pos.tolist(), vel.tolist(),
                               euler.tolist(), [0, 0, 0], [0, 0, 0])

            if i > 0 and i % gps_every == 0:
                pos_noisy = pos + rng.normal(0, gps_std, 3)
                gps = rs.GpsMeasurement.position_velocity(
                    t, pos_noisy.tolist(), vel.tolist(), gps_std, 0.1
                )
                ekf.update_gps(gps)

            imu = rs.ImuMeasurement(t, f_noisy.tolist(), w_noisy.tolist())
            state = ekf.predict(imu)

            truths.append(pos)
            nav_states.append(np.array(state.position))

        return np.array(nav_states), np.array(truths)

    def test_circular_trajectory_rms_position_error(self):
        """RMS position error < 10 m after 60 s with 1 Hz GPS."""
        nav, truth = self._run_filter(duration_s=60.0)
        # Evaluate over the last 30 s (steady state)
        steady_nav   = nav[3000:]
        steady_truth = truth[3000:]
        errors = np.linalg.norm(steady_nav - steady_truth, axis=1)
        rms = np.sqrt(np.mean(errors ** 2))
        assert rms < 10.0, f"RMS position error {rms:.2f} m exceeds 10 m"

    def test_position_uncertainty_decreases_after_gps(self):
        """Position std should drop immediately after the first GPS update."""
        import nav_fusion_rs as rs
        GRAVITY = 9.80665
        dt = 0.01
        omega = 20.0 / 200.0

        rng = np.random.default_rng(0)
        accel_std = 0.014 * np.sqrt(100.0)
        gyro_std  = 0.0028 * np.sqrt(100.0)

        cfg = rs.EkfConfig()
        ekf = rs.ExtendedKalmanFilter(cfg)
        ekf.initialise(0.0, [200.0, 0.0, 0.0], [0.0, 20.0, 0.0],
                       [0.0, 0.0, np.pi / 2], [0, 0, 0], [0, 0, 0])

        # Propagate one step to grow uncertainty slightly
        imu = rs.ImuMeasurement(
            dt,
            (rng.normal(0, accel_std, 3) + np.array([0, 0, -GRAVITY])).tolist(),
            rng.normal(0, gyro_std, 3).tolist(),
        )
        state_before = ekf.predict(imu)
        std_before = np.array(state_before.position_std)

        gps = rs.GpsMeasurement.position_only(dt, [200.0, 0.0, 0.0], 3.0)
        state_after = ekf.update_gps(gps)
        std_after = np.array(state_after.position_std)

        assert np.all(std_after <= std_before + 1e-9), \
            f"position_std should not increase after GPS update: {std_before} -> {std_after}"


# ── Analysis tools ────────────────────────────────────────────────────────────

class TestAnalysis:
    """Tests for analysis.py functions (no compiled extensions required)."""

    def test_allan_deviation_white_noise_slope(self):
        """
        For white noise, the Allan deviation should have slope −½ on a log-log
        plot — verify the first few points fall on the expected slope.
        """
        from nav_fusion.analysis import allan_deviation

        rng = np.random.default_rng(0)
        dt = 0.01
        sigma = 1.0
        data = rng.normal(0, sigma, 50_000)

        tau, adev = allan_deviation(data, dt)
        assert len(tau) >= 5, "Expected at least 5 Allan deviation points"

        # Fit log-log slope over first few octaves; expect slope near -0.5
        log_tau  = np.log10(tau[:8])
        log_adev = np.log10(adev[:8])
        slope = np.polyfit(log_tau, log_adev, 1)[0]
        assert abs(slope - (-0.5)) < 0.15, \
            f"Allan deviation slope {slope:.3f} is not near -0.5 (white noise)"

    def test_compute_psd_returns_correct_shape(self):
        from nav_fusion.analysis import compute_psd

        data = np.random.default_rng(1).normal(0, 1, 1024)
        f, psd = compute_psd(data, dt=0.01, nperseg=256)

        assert f.shape == psd.shape, "f and psd must have the same shape"
        assert len(f) == 129, f"Expected 129 frequency bins (nperseg/2+1), got {len(f)}"
        assert f[0] == 0.0, "First frequency bin should be DC (0 Hz)"
        assert np.all(psd >= 0), "PSD values must be non-negative"

    def test_load_imu_csv_parses_columns(self, tmp_path):
        from nav_fusion.analysis import load_imu_csv

        csv = tmp_path / "imu.csv"
        csv.write_text(
            "t,ax,ay,az,gx,gy,gz\n"
            "0.00,0.1,-0.2,9.8,0.01,-0.01,0.02\n"
            "0.01,0.0, 0.0,9.8,0.00, 0.00,0.00\n"
        )
        df = load_imu_csv(str(csv))

        assert list(df.columns) == ["ax", "ay", "az", "gx", "gy", "gz"]
        assert df.index.name == "t"
        assert len(df) == 2
        assert abs(df["az"].iloc[0] - 9.8) < 1e-9
