"""
Visualization helpers using Matplotlib.

All functions accept pandas DataFrames (filter output and ground truth)
and return ``matplotlib.figure.Figure`` objects that can be shown,
saved, or embedded in a notebook.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_trajectory(
    truth: pd.DataFrame,
    estimate: pd.DataFrame,
    title: str = "Trajectory — North/East plane",
) -> plt.Figure:
    """
    Top-down (North vs East) comparison of estimated and true trajectory.

    Parameters
    ----------
    truth, estimate : pd.DataFrame
        Must contain columns ``pn`` (North) and ``pe`` (East) in metres.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(truth["pe"], truth["pn"], lw=2, label="Ground truth")
    ax.plot(estimate["pe"], estimate["pn"], "--", lw=1.5, label="EKF estimate")
    ax.scatter([truth["pe"].iloc[0]], [truth["pn"].iloc[0]],
               marker="o", zorder=5, label="Start")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_position_error(
    truth: pd.DataFrame,
    estimate: pd.DataFrame,
    show_2sigma: bool = True,
) -> plt.Figure:
    """
    Per-axis position error over time with optional ±2σ uncertainty envelope.

    Parameters
    ----------
    truth, estimate : pd.DataFrame
        Columns: ``t`` index, ``pn``, ``pe``, ``pd``; estimate also has
        ``pn_std``, ``pe_std``, ``pd_std``.
    show_2sigma : bool
        Overlay the ±2σ bound from the filter's covariance estimate.
    """
    axes_labels = [("pn", "pn_std", "North"), ("pe", "pe_std", "East"), ("pd", "pd_std", "Down")]
    t = estimate.index if hasattr(estimate.index, "name") and estimate.index.name == "t" \
        else np.arange(len(estimate))

    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, (col, std_col, label) in zip(axs, axes_labels):
        error = estimate[col].values - truth[col].values
        ax.plot(t, error, lw=1, label="Error")
        ax.axhline(0, ls="--", lw=0.8, color="k")
        if show_2sigma and std_col in estimate.columns:
            sigma2 = 2 * estimate[std_col].values
            ax.fill_between(t, -sigma2, sigma2, alpha=0.25, label="±2σ")
        ax.set_ylabel(f"{label} error [m]")
        ax.legend(fontsize=8, loc="upper right")

    axs[-1].set_xlabel("Time [s]")
    fig.suptitle("Position error vs ground truth")
    fig.tight_layout()
    return fig


def plot_allan_deviation(
    taus: np.ndarray,
    adev: np.ndarray,
    sensor_name: str = "Gyroscope",
    unit: str = "rad/s",
) -> plt.Figure:
    """
    Log-log Allan deviation curve.

    The slope of the curve identifies noise types:
    - Slope −½  → angle / velocity random walk
    - Slope  0  → bias instability floor
    - Slope +½  → rate random walk
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(taus, adev, lw=2)
    ax.set_xlabel("Averaging time τ [s]")
    ax.set_ylabel(f"Allan deviation [{unit}]")
    ax.set_title(f"{sensor_name} — Allan Deviation")
    ax.grid(True, which="both", ls="--", alpha=0.5)

    # Annotate slope guide lines
    tau_mid = taus[len(taus) // 4]
    adev_mid = adev[len(adev) // 4]
    for slope, label, x_offset in [(-0.5, "−½ (ARW)", 2), (0.5, "+½ (RRW)", 0.5)]:
        ref = adev_mid * (taus / tau_mid) ** slope
        ax.loglog(taus, ref, ls=":", lw=1, alpha=0.6, label=label)

    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_bias_convergence(
    estimate: pd.DataFrame,
    true_bias_accel: Optional[np.ndarray] = None,
    true_bias_gyro:  Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Show estimated accelerometer and gyroscope bias over time,
    overlaid with the (known) true bias for simulation runs.

    Parameters
    ----------
    estimate : pd.DataFrame
        Columns: ``t`` index, ``bax``, ``bay``, ``baz``, ``bgx``, ``bgy``, ``bgz``
    true_bias_accel, true_bias_gyro : (3,) array or None
        Ground-truth bias values (available in simulation, not in real data).
    """
    t = estimate.index if hasattr(estimate.index, "name") and estimate.index.name == "t" \
        else np.arange(len(estimate))

    accel_cols = [("bax", "X"), ("bay", "Y"), ("baz", "Z")]
    gyro_cols  = [("bgx", "X"), ("bgy", "Y"), ("bgz", "Z")]

    fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, (col, axis_label) in enumerate(accel_cols):
        ax = axs[0, j]
        if col in estimate.columns:
            ax.plot(t, estimate[col], lw=1.5)
        if true_bias_accel is not None:
            ax.axhline(true_bias_accel[j], ls="--", color="r", label="True bias")
            ax.legend(fontsize=8)
        ax.set_title(f"Accel bias {axis_label} [m/s²]")
        ax.set_ylabel("Bias [m/s²]" if j == 0 else "")

    for j, (col, axis_label) in enumerate(gyro_cols):
        ax = axs[1, j]
        if col in estimate.columns:
            ax.plot(t, estimate[col], lw=1.5)
        if true_bias_gyro is not None:
            ax.axhline(true_bias_gyro[j], ls="--", color="r", label="True bias")
            ax.legend(fontsize=8)
        ax.set_title(f"Gyro bias {axis_label} [rad/s]")
        ax.set_ylabel("Bias [rad/s]" if j == 0 else "")
        ax.set_xlabel("Time [s]")

    fig.suptitle("IMU Bias Convergence")
    fig.tight_layout()
    return fig
