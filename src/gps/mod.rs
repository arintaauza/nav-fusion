//! GPS/GNSS measurement model.
//!
//! Coordinate transforms (LLA ↔ ECEF ↔ NED) are implemented in C++
//! (`cpp/include/nav_math.hpp`) and exposed to Python. This module defines
//! the measurement struct used by the Rust EKF and the Rust simulation.

use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// A single GNSS position/velocity fix.
///
/// Both fields are optional: a receiver may provide position-only,
/// velocity-only (Doppler), or combined fixes.
/// Position and velocity are expressed in the **local NED frame**,
/// relative to the filter's reference origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpsMeasurement {
    /// Timestamp [s] — must be on the same clock as the IMU.
    pub timestamp: f64,

    /// Position in local NED frame [m].
    pub position_ned: Option<Vector3<f64>>,

    /// Velocity in local NED frame [m/s].
    pub velocity_ned: Option<Vector3<f64>>,

    /// 3×3 position covariance in NED [m²] — typically diagonal.
    pub position_covariance: Matrix3<f64>,

    /// 3×3 velocity covariance in NED [(m/s)²].
    pub velocity_covariance: Option<Matrix3<f64>>,
}

impl GpsMeasurement {
    /// Construct a position-only fix with isotropic noise (1-σ = `pos_std` m).
    pub fn position_only(timestamp: f64, position_ned: Vector3<f64>, pos_std: f64) -> Self {
        Self {
            timestamp,
            position_ned: Some(position_ned),
            velocity_ned: None,
            position_covariance: Matrix3::identity() * pos_std.powi(2),
            velocity_covariance: None,
        }
    }

    /// Construct a combined position + velocity fix with isotropic noise.
    pub fn position_velocity(
        timestamp: f64,
        position_ned: Vector3<f64>,
        velocity_ned: Vector3<f64>,
        pos_std: f64,
        vel_std: f64,
    ) -> Self {
        Self {
            timestamp,
            position_ned: Some(position_ned),
            velocity_ned: Some(velocity_ned),
            position_covariance: Matrix3::identity() * pos_std.powi(2),
            velocity_covariance: Some(Matrix3::identity() * vel_std.powi(2)),
        }
    }
}
