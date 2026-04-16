"""
Pure-Python / NumPy Extended Kalman Filter for IMU/GPS fusion.

This module mirrors the Rust EKF exactly, providing a reference
implementation that is easy to instrument, profile, and experiment
with during algorithm development.

State vector (15-element):
    x = [ p_N, p_E, p_D,         (position NED, m)
          v_N, v_E, v_D,         (velocity NED, m/s)
          phi, theta, psi,       (roll, pitch, yaw, rad)
          b_ax, b_ay, b_az,      (accelerometer bias, m/s²)
          b_gx, b_gy, b_gz ]     (gyroscope bias, rad/s)

References
----------
Groves, P.D. (2013). Principles of GNSS, Inertial, and Multisensor
Integrated Navigation Systems, 2nd ed. Artech House.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

# Standard gravity [m/s²]
GRAVITY = 9.80665

# State index slices
IDX_POS = slice(0, 3)
IDX_VEL = slice(3, 6)
IDX_EULER = slice(6, 9)
IDX_BIAS_A = slice(9, 12)
IDX_BIAS_G = slice(12, 15)


# ---------------------------------------------------------------------------
# Rotation utilities (duplicated from Rust math module for self-containedness)
# ---------------------------------------------------------------------------

def rotation_matrix(euler: np.ndarray) -> np.ndarray:
    """Body-to-NED rotation matrix (ZYX Euler, row-major)."""
    phi, theta, psi = euler
    c1, s1 = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(theta), np.sin(theta)
    c3, s3 = np.cos(psi), np.sin(psi)

    return np.array([
        [c3*c2,  c3*s2*s1 - s3*c1,  c3*s2*c1 + s3*s1],
        [s3*c2,  s3*s2*s1 + c3*c1,  s3*s2*c1 - c3*s1],
        [-s2,    c2*s1,              c2*c1            ],
    ])


def euler_rate_matrix(euler: np.ndarray) -> np.ndarray:
    """Euler-rate matrix T such that euler_dot = T @ omega_body."""
    phi, theta, _ = euler
    c1, s1 = np.cos(phi), np.sin(phi)
    t2 = np.tan(theta)
    c2 = np.cos(theta)

    return np.array([
        [1.0,  s1*t2,   c1*t2],
        [0.0,  c1,      -s1  ],
        [0.0,  s1/c2,   c1/c2],
    ])


def drot_vec_deuler(euler: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Analytical Jacobian d(R·v)/d(euler), shape (3, 3)."""
    phi, theta, psi = euler
    c1, s1 = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(theta), np.sin(theta)
    c3, s3 = np.cos(psi), np.sin(psi)
    v0, v1, v2 = v

    col0 = np.array([
        v1*(c1*s2*c3 + s1*s3) + v2*(-s1*s2*c3 + c1*s3),
        v1*(c1*s2*s3 - s1*c3) + v2*(-s1*s2*s3 - c1*c3),
        v1*(c1*c2)            + v2*(-s1*c2),
    ])
    col1 = np.array([
        v0*(-s2*c3) + v1*(s1*c2*c3) + v2*(c1*c2*c3),
        v0*(-s2*s3) + v1*(s1*c2*s3) + v2*(c1*c2*s3),
        v0*(-c2)    + v1*(-s1*s2)   + v2*(-c1*s2),
    ])
    col2 = np.array([
        v0*(-c2*s3) + v1*(-s1*s2*s3 - c1*c3) + v2*(-c1*s2*s3 + s1*c3),
        v0*( c2*c3) + v1*( s1*s2*c3 - c1*s3) + v2*( c1*s2*c3 + s1*s3),
        0.0,
    ])
    return np.column_stack([col0, col1, col2])


def deulerrate_vec_deuler(euler: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Analytical Jacobian d(T·ω)/d(euler), shape (3, 3)."""
    phi, theta, _ = euler
    c1, s1 = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(theta), np.sin(theta)
    t2 = np.tan(theta)
    w1, w2 = omega[1], omega[2]
    sec2_sq = 1.0 / c2**2

    col0 = np.array([
        t2 * (w1*c1 - w2*s1),
        -(w1*s1 + w2*c1),
        (w1*c1 - w2*s1) / c2,
    ])
    col1 = np.array([
        (w1*s1 + w2*c1) * sec2_sq,
        0.0,
        s2 * (w1*s1 + w2*c1) * sec2_sq,
    ])
    col2 = np.zeros(3)
    return np.column_stack([col0, col1, col2])


# ---------------------------------------------------------------------------
# EKF configuration
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class EkfConfig:
    """Noise and uncertainty parameters for the EKF."""

    accel_noise_density: float = 0.014    # m/s²/√Hz
    gyro_noise_density: float = 0.0028    # rad/s/√Hz
    accel_bias_noise: float = 2e-4        # m/s²/√s
    gyro_bias_noise: float = 1e-5         # rad/s/√s

    gps_pos_noise: float = 3.0            # m (1-σ)
    gps_vel_noise: float = 0.1            # m/s (1-σ)

    init_pos_std: float = 5.0             # m
    init_vel_std: float = 0.5             # m/s
    init_euler_std: float = 0.05          # rad (~3°)
    init_bias_accel_std: float = 0.05     # m/s²
    init_bias_gyro_std: float = 0.005     # rad/s


# ---------------------------------------------------------------------------
# Output state
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class NavState:
    """EKF output at a single epoch."""
    timestamp: float
    position: np.ndarray     # NED [m]
    velocity: np.ndarray     # NED [m/s]
    euler: np.ndarray        # [roll, pitch, yaw] [rad]
    bias_accel: np.ndarray   # [m/s²]
    bias_gyro: np.ndarray    # [rad/s]
    position_std: np.ndarray # 1-σ [m]
    velocity_std: np.ndarray # 1-σ [m/s]
    euler_std: np.ndarray    # 1-σ [rad]


# ---------------------------------------------------------------------------
# Extended Kalman Filter
# ---------------------------------------------------------------------------

class ExtendedKalmanFilter:
    """
    15-state direct EKF for loosely-coupled IMU/GPS sensor fusion.

    Parameters
    ----------
    config : EkfConfig
        Noise and uncertainty parameters.
    """

    MAX_PITCH = 1.3963  # ~80°, singularity guard

    def __init__(self, config: Optional[EkfConfig] = None):
        self.config = config or EkfConfig()
        self._x = np.zeros(15)
        self._P = np.zeros((15, 15))
        self._t_last: Optional[float] = None
        self._initialised = False

    # ── Initialisation ────────────────────────────────────────────────────

    def initialise(
        self,
        timestamp: float = 0.0,
        position: np.ndarray = None,
        velocity: np.ndarray = None,
        euler: np.ndarray = None,
        bias_accel: np.ndarray = None,
        bias_gyro: np.ndarray = None,
    ) -> None:
        cfg = self.config
        position = np.asarray(position if position is not None else [0, 0, 0], dtype=float)
        velocity = np.asarray(velocity if velocity is not None else [0, 0, 0], dtype=float)
        euler    = np.asarray(euler    if euler    is not None else [0, 0, 0], dtype=float)
        bias_accel = np.asarray(bias_accel if bias_accel is not None else [0, 0, 0], dtype=float)
        bias_gyro  = np.asarray(bias_gyro  if bias_gyro  is not None else [0, 0, 0], dtype=float)

        self._x[IDX_POS]    = position
        self._x[IDX_VEL]    = velocity
        self._x[IDX_EULER]  = euler
        self._x[IDX_BIAS_A] = bias_accel
        self._x[IDX_BIAS_G] = bias_gyro

        p_diag = np.array([
            *[cfg.init_pos_std**2]       * 3,
            *[cfg.init_vel_std**2]       * 3,
            *[cfg.init_euler_std**2]     * 3,
            *[cfg.init_bias_accel_std**2] * 3,
            *[cfg.init_bias_gyro_std**2]  * 3,
        ])
        self._P = np.diag(p_diag)
        self._t_last = timestamp
        self._initialised = True

    # ── Predict ───────────────────────────────────────────────────────────

    def predict(
        self,
        timestamp: float,
        accel: np.ndarray,
        gyro: np.ndarray,
    ) -> NavState:
        """Propagate using IMU measurement (specific force + angular rate)."""
        if not self._initialised:
            raise RuntimeError("Filter not initialised — call initialise() first")

        accel = np.asarray(accel, dtype=float)
        gyro  = np.asarray(gyro,  dtype=float)

        dt = timestamp - self._t_last
        if dt <= 0.0:
            return self._make_state(timestamp)
        self._t_last = timestamp

        euler  = self._x[IDX_EULER]
        bias_a = self._x[IDX_BIAS_A]
        bias_g = self._x[IDX_BIAS_G]

        if abs(euler[1]) > self.MAX_PITCH:
            raise ValueError(
                f"Pitch angle {np.degrees(euler[1]):.1f}° near Euler singularity (±90°)"
            )

        a_corr = accel - bias_a
        w_corr = gyro  - bias_g

        R = rotation_matrix(euler)
        T = euler_rate_matrix(euler)
        g_ned = np.array([0.0, 0.0, GRAVITY])

        # State propagation
        pos   = self._x[IDX_POS]
        vel   = self._x[IDX_VEL]
        v_dot = R @ a_corr + g_ned
        e_dot = T @ w_corr

        self._x[IDX_POS]   = pos   + vel   * dt
        self._x[IDX_VEL]   = vel   + v_dot * dt
        self._x[IDX_EULER] = euler + e_dot * dt

        # Covariance propagation
        Fc = self._build_fc(euler, a_corr, w_corr, R, T)
        Fd = np.eye(15) + Fc * dt

        G  = self._build_g(R, T)
        Qc = self._build_qc()
        Qd = G @ Qc @ G.T * dt

        P = Fd @ self._P @ Fd.T + Qd
        self._P = 0.5 * (P + P.T)  # symmetry

        return self._make_state(timestamp)

    # ── GPS update ────────────────────────────────────────────────────────

    def update_gps_position(
        self,
        timestamp: float,
        position_ned: np.ndarray,
        r_cov: Optional[np.ndarray] = None,
    ) -> NavState:
        """Kalman update with a GPS position fix."""
        position_ned = np.asarray(position_ned, dtype=float)
        if r_cov is None:
            r_cov = np.eye(3) * self.config.gps_pos_noise**2

        H = np.zeros((3, 15))
        H[:, IDX_POS] = np.eye(3)
        innov = position_ned - self._x[IDX_POS]
        self._kalman_update(H, innov, r_cov)
        return self._make_state(timestamp)

    def update_gps_velocity(
        self,
        timestamp: float,
        velocity_ned: np.ndarray,
        r_cov: Optional[np.ndarray] = None,
    ) -> NavState:
        """Kalman update with a GPS velocity fix."""
        velocity_ned = np.asarray(velocity_ned, dtype=float)
        if r_cov is None:
            r_cov = np.eye(3) * self.config.gps_vel_noise**2

        H = np.zeros((3, 15))
        H[:, IDX_VEL] = np.eye(3)
        innov = velocity_ned - self._x[IDX_VEL]
        self._kalman_update(H, innov, r_cov)
        return self._make_state(timestamp)

    def update_gps(
        self,
        timestamp: float,
        position_ned: Optional[np.ndarray] = None,
        velocity_ned: Optional[np.ndarray] = None,
        pos_cov: Optional[np.ndarray] = None,
        vel_cov: Optional[np.ndarray] = None,
    ) -> NavState:
        """Kalman update with an optional position and/or velocity GPS fix."""
        if position_ned is not None:
            self.update_gps_position(timestamp, position_ned, pos_cov)
        if velocity_ned is not None:
            self.update_gps_velocity(timestamp, velocity_ned, vel_cov)
        if position_ned is None and velocity_ned is None:
            raise ValueError("GPS measurement has no position or velocity data")
        return self._make_state(timestamp)

    # ── State accessor ────────────────────────────────────────────────────

    @property
    def state(self) -> Optional[NavState]:
        if not self._initialised:
            return None
        return self._make_state(self._t_last or 0.0)

    # ── Private helpers ───────────────────────────────────────────────────

    def _build_fc(self, euler, a_corr, w_corr, R, T) -> np.ndarray:
        Fc = np.zeros((15, 15))
        Fc[0:3, 3:6]  = np.eye(3)                          # dp/dv
        Fc[3:6, 6:9]  = drot_vec_deuler(euler, a_corr)     # dv/deuler
        Fc[3:6, 9:12] = -R                                  # dv/db_a
        Fc[6:9, 6:9]  = deulerrate_vec_deuler(euler, w_corr)  # de/deuler
        Fc[6:9, 12:15] = -T                                  # de/db_g
        return Fc

    def _build_g(self, R, T) -> np.ndarray:
        G = np.zeros((15, 12))
        G[3:6,  0:3]  = R         # velocity: accel noise
        G[6:9,  3:6]  = T         # attitude: gyro noise
        G[9:12, 6:9]  = np.eye(3)  # bias_a: random walk
        G[12:15,9:12] = np.eye(3)  # bias_g: random walk
        return G

    def _build_qc(self) -> np.ndarray:
        cfg = self.config
        sa2  = cfg.accel_noise_density**2
        sg2  = cfg.gyro_noise_density**2
        sba2 = cfg.accel_bias_noise**2
        sbg2 = cfg.gyro_bias_noise**2
        return np.diag([sa2]*3 + [sg2]*3 + [sba2]*3 + [sbg2]*3)

    def _kalman_update(self, H, innovation, R_cov) -> None:
        """Joseph-form Kalman update for numerical stability."""
        P = self._P
        S = H @ P @ H.T + R_cov
        K = P @ H.T @ np.linalg.inv(S)
        self._x += K @ innovation
        I_KH = np.eye(15) - K @ H
        self._P = I_KH @ P @ I_KH.T + K @ R_cov @ K.T
        self._P = 0.5 * (self._P + self._P.T)

    def _make_state(self, timestamp: float) -> NavState:
        std = np.sqrt(np.diag(self._P))
        return NavState(
            timestamp=timestamp,
            position=self._x[IDX_POS].copy(),
            velocity=self._x[IDX_VEL].copy(),
            euler=self._x[IDX_EULER].copy(),
            bias_accel=self._x[IDX_BIAS_A].copy(),
            bias_gyro=self._x[IDX_BIAS_G].copy(),
            position_std=std[0:3],
            velocity_std=std[3:6],
            euler_std=std[6:9],
        )
