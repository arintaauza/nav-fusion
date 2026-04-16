"""
End-to-end filter pipeline.

Orchestrates the C++ coordinate converter and the Rust EKF to process
a stream of IMU and GPS measurements and produce a navigation solution.

Typical usage
-------------
>>> from nav_fusion.pipeline import FilterPipeline
>>> pipeline = FilterPipeline.from_config("config.json")
>>> solution = pipeline.run(imu_df, gps_df)   # pandas DataFrames
>>> solution.to_csv("nav_solution.csv")
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional

# Compiled extensions — built separately (see README)
try:
    import nav_fusion_rs as rs
    import nav_fusion_cpp as cpp
except ImportError as e:
    raise ImportError(
        "Compiled extensions not found. "
        "Run `maturin develop --features python` and build the C++ extension. "
        f"Original error: {e}"
    )


class FilterPipeline:
    """
    Drives the EKF with IMU and GPS data supplied as pandas DataFrames.

    The C++ NedConverter handles LLA → NED conversion before the GPS
    measurements reach the Rust EKF, keeping coordinate arithmetic in C++
    and state estimation in Rust.

    Parameters
    ----------
    ekf_config : rs.EkfConfig
        Noise parameters for the Rust EKF.
    ref_lat_deg, ref_lon_deg, ref_alt_m : float
        Geodetic reference origin for NED conversion.
    """

    def __init__(
        self,
        ekf_config: "rs.EkfConfig",
        ref_lat_deg: float,
        ref_lon_deg: float,
        ref_alt_m: float,
    ):
        self.ekf = rs.ExtendedKalmanFilter(ekf_config)
        self.ned_converter = cpp.NedConverter(ref_lat_deg, ref_lon_deg, ref_alt_m)
        self._solution: list[dict] = []

    def initialise(
        self,
        timestamp: float,
        position_ned: np.ndarray,
        velocity_ned: np.ndarray,
        euler_rad: np.ndarray,
    ) -> None:
        """Initialise the EKF with an initial navigation state."""
        self.ekf.initialise(
            timestamp,
            position_ned,
            velocity_ned,
            euler_rad,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        )

    def run(
        self,
        imu_df: pd.DataFrame,
        gps_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Process all measurements and return a navigation solution DataFrame.

        Parameters
        ----------
        imu_df : pd.DataFrame
            Columns: ``t``, ``ax``, ``ay``, ``az``, ``gx``, ``gy``, ``gz``
        gps_df : pd.DataFrame
            Columns: ``t``, ``lat``, ``lon``, ``alt`` (or ``pn``, ``pe``, ``pd``
            if already in NED), optionally ``vn``, ``ve``, ``vd``

        Returns
        -------
        pd.DataFrame
            Columns: ``t``, ``pn``, ``pe``, ``pd``,
                     ``vn``, ``ve``, ``vd``,
                     ``roll``, ``pitch``, ``yaw``,
                     ``pn_std``, ``pe_std``, ``pd_std``
        """
        imu_df = imu_df.sort_values("t").reset_index(drop=True)
        gps_df = gps_df.sort_values("t").reset_index(drop=True)

        gps_iter = iter(gps_df.itertuples())
        next_gps = next(gps_iter, None)

        records = []

        for row in imu_df.itertuples():
            # Apply any GPS fixes at or before this IMU timestamp
            while next_gps is not None and next_gps.t <= row.t + 1e-9:
                if "lat" in gps_df.columns:
                    pos_ned = np.array(self.ned_converter.lla_to_ned(
                        next_gps.lat, next_gps.lon, next_gps.alt
                    ))
                else:
                    pos_ned = np.array([next_gps.pn, next_gps.pe, next_gps.pd])

                if "vn" in gps_df.columns:
                    gps_meas = rs.GpsMeasurement.position_velocity(
                        next_gps.t, pos_ned,
                        [next_gps.vn, next_gps.ve, next_gps.vd],
                        3.0, 0.1,
                    )
                else:
                    gps_meas = rs.GpsMeasurement.position_only(next_gps.t, pos_ned, 3.0)

                try:
                    self.ekf.update_gps(gps_meas)
                except RuntimeError:
                    pass

                next_gps = next(gps_iter, None)

            imu_meas = rs.ImuMeasurement(
                row.t,
                [row.ax, row.ay, row.az],
                [row.gx, row.gy, row.gz],
            )
            try:
                state = self.ekf.predict(imu_meas)
                records.append({
                    "t":      state.timestamp,
                    "pn":     state.position[0],
                    "pe":     state.position[1],
                    "pd":     state.position[2],
                    "vn":     state.velocity[0],
                    "ve":     state.velocity[1],
                    "vd":     state.velocity[2],
                    "roll":   state.euler[0],
                    "pitch":  state.euler[1],
                    "yaw":    state.euler[2],
                    "pn_std": state.position_std[0],
                    "pe_std": state.position_std[1],
                    "pd_std": state.position_std[2],
                })
            except RuntimeError:
                pass

        return pd.DataFrame(records)

    @classmethod
    def from_config(cls, config_path: str) -> "FilterPipeline":
        """Load pipeline configuration from a JSON file."""
        import json
        with open(config_path) as f:
            cfg = json.load(f)

        ekf_config = rs.EkfConfig()
        if "accel_noise_density" in cfg:
            ekf_config.accel_noise_density = cfg["accel_noise_density"]
        if "gyro_noise_density" in cfg:
            ekf_config.gyro_noise_density = cfg["gyro_noise_density"]
        if "gps_pos_noise" in cfg:
            ekf_config.gps_pos_noise = cfg["gps_pos_noise"]
        if "gps_vel_noise" in cfg:
            ekf_config.gps_vel_noise = cfg["gps_vel_noise"]

        return cls(
            ekf_config=ekf_config,
            ref_lat_deg=cfg["ref_lat_deg"],
            ref_lon_deg=cfg["ref_lon_deg"],
            ref_alt_m=cfg.get("ref_alt_m", 0.0),
        )
