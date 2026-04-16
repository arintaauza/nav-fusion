"""
Filter accuracy analysis using NumPy, Pandas, and SciPy.

Functions
---------
load_imu_csv        Load raw IMU data into a pandas DataFrame
load_gps_csv        Load GPS fixes into a pandas DataFrame
compute_metrics     Position / velocity / attitude error statistics
allan_deviation     Allan deviation curve from a time-series (numpy)
compute_psd         Power spectral density via scipy.signal
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_imu_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV file of IMU samples into a DataFrame.

    Expected columns: ``t``, ``ax``, ``ay``, ``az``, ``gx``, ``gy``, ``gz``

    Returns a DataFrame indexed by ``t`` with float64 columns.
    """
    df = pd.read_csv(path, dtype=float)
    required = {"t", "ax", "ay", "az", "gx", "gy", "gz"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"IMU CSV missing columns: {missing}")
    return df.set_index("t").sort_index()


def load_gps_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV file of GPS fixes into a DataFrame.

    Expected columns: ``t``, ``lat``, ``lon``, ``alt``
    Optional columns: ``vn``, ``ve``, ``vd``, ``hdop``, ``num_sats``
    """
    df = pd.read_csv(path, dtype=float)
    required = {"t", "lat", "lon", "alt"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GPS CSV missing columns: {missing}")
    return df.set_index("t").sort_index()


# ---------------------------------------------------------------------------
# Accuracy metrics
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FilterMetrics:
    """Summary accuracy statistics for one filter run."""
    rms_position_error:     float           # [m]   3D RMS
    max_position_error:     float           # [m]
    rms_position_ned:       np.ndarray      # [m]   per axis (N, E, D)
    rms_velocity_error:     float           # [m/s]
    rms_euler_error_deg:    np.ndarray      # [°]   per axis
    position_nees:          float           # should be ~3 for a well-tuned filter
    position_2sigma_rate:   float           # fraction of epochs within 2σ envelope


def compute_metrics(
    est: pd.DataFrame,       # filter output: columns pn,pe,pd, vn,ve,vd, roll,pitch,yaw, pn_std,…
    truth: pd.DataFrame,     # ground truth:  same column names
) -> FilterMetrics:
    """
    Compute standard navigation-filter performance metrics.

    Both DataFrames must share the same time index.

    Notes
    -----
    - NEES (Normalised Estimation Error Squared) measures filter consistency.
      A value of ~3 indicates a well-calibrated uncertainty estimate.
    - The 2-σ capture rate should be ~95% for a Gaussian-consistent filter.
    """
    pos_err = est[["pn", "pe", "pd"]].values - truth[["pn", "pe", "pd"]].values
    vel_err = est[["vn", "ve", "vd"]].values - truth[["vn", "ve", "vd"]].values
    euler_err = est[["roll", "pitch", "yaw"]].values - truth[["roll", "pitch", "yaw"]].values
    # Wrap angles to [-π, π] before converting to degrees
    euler_err = np.arctan2(np.sin(euler_err), np.cos(euler_err))

    pos_3d_err = np.linalg.norm(pos_err, axis=1)
    pos_std = est[["pn_std", "pe_std", "pd_std"]].values
    nees = np.mean(np.sum((pos_err / np.maximum(pos_std, 1e-12)) ** 2, axis=1))
    within_2sigma = np.mean(np.all(np.abs(pos_err) <= 2 * pos_std, axis=1))

    return FilterMetrics(
        rms_position_error=float(np.sqrt(np.mean(pos_3d_err ** 2))),
        max_position_error=float(np.max(pos_3d_err)),
        rms_position_ned=np.sqrt(np.mean(pos_err ** 2, axis=0)),
        rms_velocity_error=float(np.sqrt(np.mean(np.sum(vel_err ** 2, axis=1)))),
        rms_euler_error_deg=np.degrees(np.sqrt(np.mean(euler_err ** 2, axis=0))),
        position_nees=float(nees),
        position_2sigma_rate=float(within_2sigma),
    )


# ---------------------------------------------------------------------------
# Spectral analysis
# ---------------------------------------------------------------------------

def allan_deviation(data: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the overlapping Allan deviation of a sensor time-series.

    Used to characterise IMU noise: identifies angle/velocity random walk,
    bias instability, and rate random walk from the slope of the log-log curve.

    Parameters
    ----------
    data : (N,) array
        Sensor output (e.g. gyro rate in rad/s), sampled at rate 1/dt.
    dt : float
        Sample interval [s].

    Returns
    -------
    tau : (M,) array   Averaging times [s]
    adev : (M,) array  Allan deviation σ(τ)
    """
    n = len(data)
    # Log-spaced averaging factors from 1 to N//2
    max_m = n // 2
    ms = np.unique(np.round(np.logspace(0, np.log10(max_m), 100)).astype(int))
    ms = ms[ms >= 1]

    tau_list = []
    adev_list = []
    for m in ms:
        # Overlapping averages
        y_avg = np.convolve(data, np.ones(m) / m, mode="valid")
        if len(y_avg) < 2:
            break
        avar = 0.5 * np.mean(np.diff(y_avg[::m]) ** 2)
        if avar > 0:
            tau_list.append(m * dt)
            adev_list.append(np.sqrt(avar))

    return np.array(tau_list), np.array(adev_list)


def compute_psd(
    data: np.ndarray,
    dt: float,
    nperseg: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate the one-sided power spectral density using Welch's method.

    Parameters
    ----------
    data : (N,) array  Time-series (e.g. position error or IMU output).
    dt : float         Sample interval [s].
    nperseg : int      Samples per FFT segment (controls frequency resolution).

    Returns
    -------
    f : (M,) array     Frequencies [Hz]
    psd : (M,) array   PSD [units²/Hz]
    """
    f, psd = signal.welch(data, fs=1.0 / dt, nperseg=nperseg)
    return f, psd
