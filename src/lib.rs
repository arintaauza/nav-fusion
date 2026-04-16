//! # Nav-Fusion: Inertial Navigation with Extended Kalman Filter
//!
//! This library implements an Extended Kalman Filter (EKF) for fusing
//! Inertial Measurement Unit (IMU) and GPS measurements to estimate
//! position, velocity, and orientation.
//!
//! ## Architecture
//!
//! The system follows a loosely-coupled sensor fusion approach:
//! - IMU provides high-rate (100-400Hz) acceleration and angular velocity
//! - GPS provides low-rate (1-10Hz) position fixes
//! - EKF fuses both to produce smooth, accurate state estimates
//!
//! ## References
//!
//! - Groves, P.D. (2013). "Principles of GNSS, Inertial, and Multisensor
//!   Integrated Navigation Systems"
//! - Madgwick, S. (2010). "An efficient orientation filter for inertial
//!   and inertial/magnetic sensor arrays"
//! - Bar-Shalom, Y. et al. (2001). "Estimation with Applications to
//!   Tracking and Navigation"

pub mod ekf;
pub mod gps;
pub mod imu;
pub mod math;
pub mod simulation;

pub use ekf::{EkfConfig, ExtendedKalmanFilter, NavState};
pub use gps::GpsMeasurement;
pub use imu::ImuMeasurement;
pub use simulation::Simulator;

#[cfg(feature = "python")]
mod python_bindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn nav_fusion_rs(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    python_bindings::register_module(m)?;
    Ok(())
}
