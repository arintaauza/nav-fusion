//! IMU measurement model and sensor performance specification.
//!
//! The noise parameters in [`ImuNoiseSpec`] are the primary tuning point
//! when switching between sensor hardware grades (MEMS → tactical → quantum).

use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// A single sample from a 6-DOF IMU (accelerometer + gyroscope).
///
/// All quantities are in the **body frame**.
/// The accelerometer measures *specific force* — gravitational acceleration
/// is not included and must be added in the navigation mechanisation equations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImuMeasurement {
    /// Timestamp [s] — must be monotonically increasing.
    pub timestamp: f64,
    /// Specific force output [m/s²] — includes true acceleration, bias, and noise.
    pub accel: Vector3<f64>,
    /// Angular rate output [rad/s] — includes true rate, bias, and noise.
    pub gyro: Vector3<f64>,
}

impl ImuMeasurement {
    pub fn new(timestamp: f64, accel: Vector3<f64>, gyro: Vector3<f64>) -> Self {
        Self { timestamp, accel, gyro }
    }

    /// Subtract an estimated accelerometer bias to get corrected specific force.
    pub fn corrected_accel(&self, bias: &Vector3<f64>) -> Vector3<f64> {
        self.accel - bias
    }

    /// Subtract an estimated gyroscope bias to get corrected angular rate.
    pub fn corrected_gyro(&self, bias: &Vector3<f64>) -> Vector3<f64> {
        self.gyro - bias
    }
}

// ---------------------------------------------------------------------------
// Sensor performance spec
// ---------------------------------------------------------------------------

/// IMU noise parameters — the primary knob for sensor grade.
///
/// Set these to match your hardware datasheet (or Allan deviation analysis).
/// The EKF uses these values to build its process noise matrix Q.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImuNoiseSpec {
    /// Accelerometer noise density (velocity random walk) [m/s²/√Hz].
    pub accel_noise_density: f64,
    /// Gyroscope noise density (angle random walk) [rad/s/√Hz].
    pub gyro_noise_density: f64,
    /// Accelerometer bias instability (random-walk rate) [m/s²/√s].
    pub accel_bias_instability: f64,
    /// Gyroscope bias instability [rad/s/√s].
    pub gyro_bias_instability: f64,
}

impl ImuNoiseSpec {
    /// Consumer MEMS IMU (e.g. InvenSense ICM-42688).
    pub fn consumer_mems() -> Self {
        Self {
            accel_noise_density: 0.014,
            gyro_noise_density: 0.0028,
            accel_bias_instability: 2e-4,
            gyro_bias_instability: 1e-5,
        }
    }

    /// Tactical-grade IMU (e.g. Honeywell HG1700).
    pub fn tactical() -> Self {
        Self {
            accel_noise_density: 0.001,
            gyro_noise_density: 1.45e-4,
            accel_bias_instability: 1e-5,
            gyro_bias_instability: 1e-7,
        }
    }

    /// Quantum inertial sensor — atom interferometry-based.
    /// Values are indicative; real performance depends on interrogation time.
    pub fn quantum() -> Self {
        Self {
            accel_noise_density: 1e-8,
            gyro_noise_density: 1e-7,
            accel_bias_instability: 1e-10,
            gyro_bias_instability: 1e-10,
        }
    }
}
