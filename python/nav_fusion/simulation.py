"""
Trajectory simulation for filter validation.

Provides analytic ground-truth trajectories with additive IMU/GPS noise
so that filter accuracy can be quantified against known truth.
"""

from __future__ import annotations

import dataclasses
from typing import List, Tuple

import numpy as np

from .ekf import GRAVITY, rotation_matrix, euler_rate_matrix

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GroundTruth:
    timestamp: float
    position: np.ndarray   # NED [m]
    velocity: np.ndarray   # NED [m/s]
    euler: np.ndarray      # [roll, pitch, yaw] [rad]
    sf_body: np.ndarray    # specific force in body frame [m/s²]
    omega_body: np.ndarray # angular velocity in body frame [rad/s]


@dataclasses.dataclass
class ImuSample:
    timestamp: float
    accel: np.ndarray   # [m/s²]  (corrupted)
    gyro: np.ndarray    # [rad/s] (corrupted)


@dataclasses.dataclass
class GpsSample:
    timestamp: float
    position_ned: np.ndarray   # [m]
    velocity_ned: np.ndarray   # [m/s]


# ---------------------------------------------------------------------------
# Base simulator
# ---------------------------------------------------------------------------

class _BaseSimulator:
    """Abstract base: subclasses implement ``_truth_at(t)``."""

    def __init__(
        self,
        imu_rate_hz: float = 100.0,
        gps_rate_hz: float = 1.0,
        duration_s: float = 60.0,
        accel_noise_density: float = 0.014,
        gyro_noise_density: float = 0.0028,
        accel_bias_true: np.ndarray = None,
        gyro_bias_true: np.ndarray = None,
        gps_pos_noise: float = 3.0,
        gps_vel_noise: float = 0.1,
        seed: int = 42,
    ):
        self.imu_rate_hz = imu_rate_hz
        self.gps_rate_hz = gps_rate_hz
        self.duration_s = duration_s
        self.accel_noise_density = accel_noise_density
        self.gyro_noise_density = gyro_noise_density
        self.accel_bias_true = (
            np.asarray(accel_bias_true, dtype=float)
            if accel_bias_true is not None
            else np.array([0.05, -0.03, 0.02])
        )
        self.gyro_bias_true = (
            np.asarray(gyro_bias_true, dtype=float)
            if gyro_bias_true is not None
            else np.array([0.002, -0.001, 0.003])
        )
        self.gps_pos_noise = gps_pos_noise
        self.gps_vel_noise = gps_vel_noise
        self.rng = np.random.default_rng(seed)

    # Subclasses override this
    def _truth_at(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos, vel, accel_ned, euler, euler_rate) at time t."""
        raise NotImplementedError

    def _compute_imu(
        self,
        accel_ned: np.ndarray,
        euler: np.ndarray,
        euler_rate: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute true specific force and body angular rate."""
        R_bn = rotation_matrix(euler)
        R_nb = R_bn.T
        g_ned = np.array([0.0, 0.0, GRAVITY])
        sf_body = R_nb @ (accel_ned - g_ned)

        # ω_body = T⁻¹ · ė
        phi, theta = euler[0], euler[1]
        c1, s1 = np.cos(phi), np.sin(phi)
        c2, s2 = np.cos(theta), np.sin(theta)
        T_inv = np.array([
            [1.0, 0.0, -s2     ],
            [0.0,  c1,  s1*c2  ],
            [0.0, -s1,  c1*c2  ],
        ])
        omega_body = T_inv @ euler_rate
        return sf_body, omega_body

    def run(
        self,
    ) -> Tuple[List[GroundTruth], List[ImuSample], List[GpsSample]]:
        dt = 1.0 / self.imu_rate_hz
        n = int(self.duration_s * self.imu_rate_hz)
        gps_period = 1.0 / self.gps_rate_hz
        next_gps = gps_period

        truths, imus, gpss = [], [], []

        for i in range(n):
            t = (i + 1) * dt
            pos, vel, acc_ned, euler, euler_rate = self._truth_at(t)
            sf, omega = self._compute_imu(acc_ned, euler, euler_rate)

            truths.append(GroundTruth(t, pos, vel, euler, sf, omega))

            # IMU: add bias + noise
            a_noise = self.rng.normal(0.0, self.accel_noise_density / np.sqrt(dt), 3)
            g_noise = self.rng.normal(0.0, self.gyro_noise_density  / np.sqrt(dt), 3)
            imus.append(ImuSample(
                timestamp=t,
                accel=sf + self.accel_bias_true + a_noise,
                gyro=omega + self.gyro_bias_true + g_noise,
            ))

            # GPS fix at lower rate
            if t >= next_gps - 0.5 * dt:
                p_noise = self.rng.normal(0.0, self.gps_pos_noise, 3)
                v_noise = self.rng.normal(0.0, self.gps_vel_noise, 3)
                gpss.append(GpsSample(
                    timestamp=t,
                    position_ned=pos + p_noise,
                    velocity_ned=vel + v_noise,
                ))
                next_gps += gps_period

        return truths, imus, gpss

    def truth_at(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, vel, _, euler, _ = self._truth_at(t)
        return pos, vel, euler


# ---------------------------------------------------------------------------
# Concrete trajectory types
# ---------------------------------------------------------------------------

class CircularSimulator(_BaseSimulator):
    """Horizontal circle in the NED North-East plane at constant altitude."""

    def __init__(self, radius_m: float = 200.0, speed_mps: float = 20.0, **kwargs):
        super().__init__(**kwargs)
        self.radius_m = radius_m
        self.speed_mps = speed_mps

    def _truth_at(self, t):
        r = self.radius_m
        v = self.speed_mps
        omega = v / r
        angle = omega * t

        pos = np.array([r * np.cos(angle), r * np.sin(angle), 0.0])
        vel = np.array([-r * omega * np.sin(angle), r * omega * np.cos(angle), 0.0])
        acc = np.array([-r * omega**2 * np.cos(angle), -r * omega**2 * np.sin(angle), 0.0])

        yaw = np.arctan2(vel[1], vel[0])
        euler = np.array([0.0, 0.0, yaw])
        euler_rate = np.array([0.0, 0.0, omega])
        return pos, vel, acc, euler, euler_rate


class StraightSimulator(_BaseSimulator):
    """Constant-speed straight-line trajectory."""

    def __init__(self, speed_mps: float = 15.0, heading_rad: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.speed_mps = speed_mps
        self.heading_rad = heading_rad

    def _truth_at(self, t):
        v = self.speed_mps
        psi = self.heading_rad
        vel = np.array([v * np.cos(psi), v * np.sin(psi), 0.0])
        pos = vel * t
        acc = np.zeros(3)
        euler = np.array([0.0, 0.0, psi])
        euler_rate = np.zeros(3)
        return pos, vel, acc, euler, euler_rate


class FigureEightSimulator(_BaseSimulator):
    """Lemniscate-of-Bernoulli figure-eight trajectory."""

    def __init__(self, scale_m: float = 150.0, period_s: float = 30.0, **kwargs):
        super().__init__(**kwargs)
        self.scale_m = scale_m
        self.period_s = period_s

    def _truth_at(self, t):
        a = self.scale_m
        omega = 2 * np.pi / self.period_s
        angle = omega * t
        denom = 1.0 + np.sin(angle)**2

        pos = np.array([
            a * np.cos(angle) / denom,
            a * np.sin(angle) * np.cos(angle) / denom,
            0.0,
        ])

        # Central-difference velocity and acceleration
        h = 1e-4
        def pos_at(s):
            a2 = omega * s
            d = 1.0 + np.sin(a2)**2
            return np.array([a*np.cos(a2)/d, a*np.sin(a2)*np.cos(a2)/d, 0.0])

        vel = (pos_at(t + h) - pos_at(t - h)) / (2 * h)
        acc = (pos_at(t + h) - 2*pos + pos_at(t - h)) / h**2

        yaw = np.arctan2(vel[1], vel[0])
        euler = np.array([0.0, 0.0, yaw])
        euler_rate = np.zeros(3)
        return pos, vel, acc, euler, euler_rate
