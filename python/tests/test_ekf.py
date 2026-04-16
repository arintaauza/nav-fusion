"""
Unit and integration tests for the Python EKF implementation.

Run with:
    pytest python/tests/
"""

import numpy as np
import pytest

from nav_fusion.ekf import (
    GRAVITY,
    EkfConfig,
    ExtendedKalmanFilter,
    drot_vec_deuler,
    euler_rate_matrix,
    rotation_matrix,
)
from nav_fusion.simulation import CircularSimulator, StraightSimulator


# ---------------------------------------------------------------------------
# Math utilities
# ---------------------------------------------------------------------------

class TestRotationMatrix:
    def test_identity_at_zero(self):
        r = rotation_matrix(np.zeros(3))
        np.testing.assert_allclose(r, np.eye(3), atol=1e-12)

    def test_yaw_90_north_becomes_east(self):
        euler = np.array([0.0, 0.0, np.pi / 2])
        r = rotation_matrix(euler)
        # x_body in NED → should be [0, 1, 0] (East)
        np.testing.assert_allclose(r @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-12)

    def test_orthogonal(self):
        euler = np.array([0.3, -0.2, 1.1])
        r = rotation_matrix(euler)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)

    def test_det_one(self):
        euler = np.array([0.4, 0.1, -0.7])
        r = rotation_matrix(euler)
        assert abs(np.linalg.det(r) - 1.0) < 1e-12


class TestEulerRateMatrix:
    def test_identity_at_zero(self):
        t = euler_rate_matrix(np.zeros(3))
        np.testing.assert_allclose(t, np.eye(3), atol=1e-12)


class TestJacobians:
    def test_drot_vec_deuler_vs_finite_diff(self):
        euler = np.array([0.3, -0.2, 1.1])
        v = np.array([1.0, -2.0, 3.0])
        J = drot_vec_deuler(euler, v)
        h = 1e-6

        for i in range(3):
            ep = euler.copy(); ep[i] += h
            em = euler.copy(); em[i] -= h
            fd = (rotation_matrix(ep) @ v - rotation_matrix(em) @ v) / (2 * h)
            np.testing.assert_allclose(J[:, i], fd, atol=1e-5,
                                       err_msg=f"Column {i} mismatch")


# ---------------------------------------------------------------------------
# EKF unit tests
# ---------------------------------------------------------------------------

def make_filter() -> ExtendedKalmanFilter:
    ekf = ExtendedKalmanFilter(EkfConfig())
    ekf.initialise()
    return ekf


class TestEkfPredict:
    def test_stationary_no_net_accel(self):
        """Level stationary platform: specific force = -g_body → zero net accel."""
        ekf = make_filter()
        state = ekf.predict(
            0.01,
            accel=np.array([0.0, 0.0, -GRAVITY]),
            gyro=np.zeros(3),
        )
        np.testing.assert_allclose(state.velocity, np.zeros(3), atol=1e-8)

    def test_covariance_grows_without_gps(self):
        """Uncertainty should grow during free propagation."""
        ekf = make_filter()
        pos_std_0 = ekf.state.position_std[0]
        for i in range(1, 20):
            ekf.predict(i * 0.01, accel=np.array([0, 0, -GRAVITY]), gyro=np.zeros(3))
        assert ekf.state.position_std[0] > pos_std_0

    def test_returns_nav_state(self):
        ekf = make_filter()
        state = ekf.predict(0.01, accel=np.zeros(3), gyro=np.zeros(3))
        assert state.position.shape == (3,)
        assert state.velocity.shape == (3,)
        assert state.euler.shape == (3,)


class TestEkfUpdate:
    def test_gps_reduces_uncertainty(self):
        ekf = make_filter()
        std_before = ekf.state.position_std[0]
        state = ekf.update_gps(0.01, position_ned=np.zeros(3))
        assert state.position_std[0] < std_before

    def test_gps_pulls_state_toward_measurement(self):
        ekf = make_filter()
        # EKF thinks it is at origin; GPS says we are at 50 m north
        state = ekf.update_gps(0.0, position_ned=np.array([50.0, 0.0, 0.0]))
        assert 0.0 < state.position[0] < 50.0

    def test_gps_combined_pos_vel(self):
        ekf = make_filter()
        state = ekf.update_gps(
            0.0,
            position_ned=np.array([10.0, 5.0, 0.0]),
            velocity_ned=np.array([2.0, 0.0, 0.0]),
        )
        assert state.position[0] > 0.0
        assert state.velocity[0] > 0.0


class TestEkfConsistency:
    def test_covariance_positive_definite(self):
        """All eigenvalues of P should be positive after 50 predict/update cycles."""
        ekf = make_filter()
        for i in range(50):
            t = (i + 1) * 0.01
            ekf.predict(t, accel=np.array([0, 0, -GRAVITY]), gyro=np.zeros(3))
            if i % 10 == 9:
                ekf.update_gps(t, position_ned=np.zeros(3))

        eigvals = np.linalg.eigvals(ekf._P)
        assert np.all(eigvals > 0), f"Non-positive eigenvalues: {eigvals[eigvals <= 0]}"

    def test_uninitialised_raises(self):
        ekf = ExtendedKalmanFilter()
        with pytest.raises(RuntimeError, match="not initialised"):
            ekf.predict(0.01, accel=np.zeros(3), gyro=np.zeros(3))


# ---------------------------------------------------------------------------
# Integration tests: simulate + filter
# ---------------------------------------------------------------------------

class TestFilterOnSimulation:
    @staticmethod
    def _run(sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        truths, imus, gpss = sim.run()
        ekf = ExtendedKalmanFilter(EkfConfig(
            accel_noise_density=sim.accel_noise_density,
            gyro_noise_density=sim.gyro_noise_density,
            gps_pos_noise=sim.gps_pos_noise,
            gps_vel_noise=sim.gps_vel_noise,
        ))
        p0, v0, e0 = sim.truth_at(0.0)
        ekf.initialise(position=p0, velocity=v0, euler=e0)

        gps_iter = iter(gpss)
        next_gps = next(gps_iter, None)
        pos_errors = []

        for imu, gt in zip(imus, truths):
            state = ekf.predict(imu.timestamp, imu.accel, imu.gyro)
            if next_gps is not None and abs(next_gps.timestamp - imu.timestamp) < 1e-6:
                state = ekf.update_gps(
                    next_gps.timestamp,
                    position_ned=next_gps.position_ned,
                    velocity_ned=next_gps.velocity_ned,
                )
                next_gps = next(gps_iter, None)
            pos_errors.append(np.linalg.norm(state.position - gt.position))

        return np.array(pos_errors)

    def test_circular_rms_error(self):
        sim = CircularSimulator(radius_m=200, speed_mps=20, duration_s=30,
                                gps_pos_noise=1.0, seed=0)
        errors = self._run(sim)
        rms = np.sqrt(np.mean(errors**2))
        assert rms < 8.0, f"RMS error {rms:.2f} m > 8 m"

    def test_straight_max_error(self):
        sim = StraightSimulator(speed_mps=10, duration_s=20,
                                gps_pos_noise=1.0, seed=1)
        errors = self._run(sim)
        assert errors.max() < 15.0, f"Max error {errors.max():.2f} m > 15 m"
