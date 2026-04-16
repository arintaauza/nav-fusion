//! 15-state Extended Kalman Filter for loosely-coupled IMU/GPS fusion.
//!
//! ## State vector
//!
//! ```text
//! x ∈ ℝ¹⁵ = [ p_N  p_E  p_D          position, NED [m]
//!              v_N  v_E  v_D          velocity, NED [m/s]
//!              φ    θ    ψ            roll, pitch, yaw [rad]
//!              b_ax b_ay b_az         accelerometer bias [m/s²]
//!              b_gx b_gy b_gz ]       gyroscope bias [rad/s]
//! ```
//!
//! ## Process model (continuous-time, integrated with Euler step)
//!
//! ```text
//! ṗ   = v
//! v̇   = R(euler) · (a_imu − b_a)  +  g_NED
//! ė   = T(euler) · (ω_imu − b_g)
//! ḃ_a = 0  [+ random-walk noise]
//! ḃ_g = 0  [+ random-walk noise]
//! ```
//!
//! ## Measurement model (GPS)
//!
//! Loosely-coupled: GPS provides position and/or velocity in NED.
//! Covariance updated with the Joseph form for numerical stability.

use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gps::GpsMeasurement;
use crate::imu::ImuMeasurement;
use crate::math::{drot_vec_deuler, deulerrate_vec_deuler, rotation_matrix, euler_rate_matrix}; 

/// Standard gravity [m/s²].
pub const GRAVITY: f64 = 9.806_65;

// ---------------------------------------------------------------------------
// Type aliases
// ---------------------------------------------------------------------------

type StateVec = SVector<f64, 15>;
type CovMat   = SMatrix<f64, 15, 15>;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum EkfError {
    #[error("filter not yet initialised")]
    NotInitialised,
    #[error("GPS measurement contains no usable data")]
    NoGpsData,
    #[error("pitch angle {0:.1}° is too close to ±90° (Euler singularity)")]
    EulerSingularity(f64),
    #[error("innovation covariance is singular")]
    SingularInnovationCovariance,
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Noise and uncertainty parameters for the EKF.
///
/// The noise densities are one-sided power-spectral densities; they map
/// directly to [`crate::imu::ImuNoiseSpec`] so the same config struct
/// covers MEMS and quantum sensor grades.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EkfConfig {
    // Process noise (match to ImuNoiseSpec values)
    pub accel_noise_density: f64,  // [m/s²/√Hz]
    pub gyro_noise_density:  f64,  // [rad/s/√Hz]
    pub accel_bias_noise:    f64,  // [m/s²/√s]
    pub gyro_bias_noise:     f64,  // [rad/s/√s]

    // GPS measurement noise (used when covariance not in the fix)
    pub gps_pos_noise: f64,  // 1-σ [m]
    pub gps_vel_noise: f64,  // 1-σ [m/s]

    // Initial 1-σ uncertainties
    pub init_pos_std:        f64,  // [m]
    pub init_vel_std:        f64,  // [m/s]
    pub init_euler_std:      f64,  // [rad]
    pub init_bias_accel_std: f64,  // [m/s²]
    pub init_bias_gyro_std:  f64,  // [rad/s]
}

impl Default for EkfConfig {
    fn default() -> Self {
        Self {
            accel_noise_density:  0.014,
            gyro_noise_density:   0.0028,
            accel_bias_noise:     2e-4,
            gyro_bias_noise:      1e-5,
            gps_pos_noise:        3.0,
            gps_vel_noise:        0.1,
            init_pos_std:         5.0,
            init_vel_std:         0.5,
            init_euler_std:       0.05,
            init_bias_accel_std:  0.05,
            init_bias_gyro_std:   0.005,
        }
    }
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// Navigation state estimate produced at each epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavState {
    pub timestamp:    f64,
    pub position:     Vector3<f64>,  // NED [m]
    pub velocity:     Vector3<f64>,  // NED [m/s]
    pub euler:        Vector3<f64>,  // [roll, pitch, yaw] [rad]
    pub bias_accel:   Vector3<f64>,  // [m/s²]
    pub bias_gyro:    Vector3<f64>,  // [rad/s]
    /// 1-σ position uncertainty [m].
    pub position_std: Vector3<f64>,
    /// 1-σ velocity uncertainty [m/s].
    pub velocity_std: Vector3<f64>,
    /// 1-σ attitude uncertainty [rad].
    pub euler_std:    Vector3<f64>,
}

// ---------------------------------------------------------------------------
// Filter
// ---------------------------------------------------------------------------

pub struct ExtendedKalmanFilter {
    state:         StateVec,
    covariance:    CovMat,
    config:        EkfConfig,
    last_imu_time: Option<f64>,
    initialised:   bool,
}

impl ExtendedKalmanFilter {
    pub fn new(config: EkfConfig) -> Self {
        Self {
            state:         StateVec::zeros(),
            covariance:    CovMat::zeros(),
            config,
            last_imu_time: None,
            initialised:   false,
        }
    }

    /// Set the initial state and covariance.
    ///
    /// Call once before the first [`predict`](Self::predict) — typically
    /// from the first GPS fix and a static IMU alignment.
    pub fn initialise(
        &mut self,
        timestamp:   f64,
        position:    Vector3<f64>,
        velocity:    Vector3<f64>,
        euler:       Vector3<f64>,
        bias_accel:  Vector3<f64>,
        bias_gyro:   Vector3<f64>,
    ) {
        self.state[0] = position[0];
        self.state[1] = position[1];
        self.state[2] = position[2];

        self.state[3] = velocity[0];
        self.state[4] = velocity[1];
        self.state[5] = velocity[2];

        self.state[6] = euler[0];
        self.state[7] = euler[1];
        self.state[8] = euler[2];
        
        self.state[9] = bias_accel[0];
        self.state[10] = bias_accel[1];
        self.state[11] = bias_accel[2];
        
        self.state[12] = bias_gyro[0];
        self.state[13] = bias_gyro[1];
        self.state[14] = bias_gyro[2];

        let pos = self.config.init_pos_std*self.config.init_pos_std;
        let vel = self.config.init_vel_std*self.config.init_vel_std;
        let eul = self.config.init_euler_std*self.config.init_euler_std;
        let ba = self.config.init_bias_accel_std*self.config.init_bias_accel_std;
        let bg = self.config.init_bias_gyro_std*self.config.init_bias_gyro_std;

        self.covariance = CovMat::from_diagonal(&SVector::from([
            pos, pos, pos,
            vel, vel, vel,
            eul, eul, eul,
            ba, ba, ba,
            bg, bg, bg,
        ]));

        self.last_imu_time = Some(timestamp);
        self.initialised = true;
    }

    /// Propagate state and covariance forward using one IMU sample.
    ///
    /// Steps:
    /// 1. Compute dt from the previous IMU timestamp.
    /// 2. Correct IMU outputs for estimated biases.
    /// 3. Integrate position, velocity, and attitude (Euler step).
    /// 4. Build the linearised state Jacobian Fc (15×15).
    /// 5. Discretise: Fd = I + Fc·dt.
    /// 6. Build noise input matrix G (15×12) and process noise Qc (12×12).
    /// 7. Propagate covariance: P⁺ = Fd·P·Fdᵀ + G·Qc·Gᵀ·dt.
    pub fn predict(&mut self, imu: &ImuMeasurement) -> Result<NavState, EkfError> {
        let dt = match self.last_imu_time {
            Some(t_prev) => imu.timestamp - t_prev,
            None => return Err(EkfError::NotInitialised),
        };

        let mut p:Vector3<f64>       = self.state.fixed_rows::<3>(0).into();
        let mut v:Vector3<f64>       = self.state.fixed_rows::<3>(3).into();
        let mut euler:Vector3<f64>  = self.state.fixed_rows::<3>(6).into();
        let b_a:Vector3<f64>         = self.state.fixed_rows::<3>(9).into();
        let b_g:Vector3<f64>         = self.state.fixed_rows::<3>(12).into();
        let a_corr                  = imu.corrected_accel(&b_a);
        let w_corr                  = imu.corrected_gyro(&b_g);
        let r                       = rotation_matrix(&euler);
        let t_mat                   = euler_rate_matrix(&euler);
        let g_ned                   = Vector3::new(0.0, 0.0, GRAVITY);

        // integrate
        p       += v * dt;
        v       += (r * a_corr + g_ned) * dt;
        euler   += t_mat * w_corr * dt;

        // build fc
        let fc = self.build_fc(&euler, &a_corr, &w_corr, &r, &t_mat);

        // discretisation
        let fd = CovMat::identity() + fc * dt;

        let g  = self.build_g(&r, &t_mat);
        let qc = self.build_qc();

        self.covariance = fd * self.covariance * fd.transpose() + g * qc * g.transpose() * dt;

        self.state.fixed_rows_mut::<3>(0).copy_from(&p);
        self.state.fixed_rows_mut::<3>(3).copy_from(&v);
        self.state.fixed_rows_mut::<3>(6).copy_from(&euler);
        self.last_imu_time = Some(imu.timestamp);
        return Ok(self.state().unwrap());
    }

    /// Incorporate a GPS fix into the filter state.
    ///
    /// Handles position-only, velocity-only, or combined fixes based on
    /// which fields are set in `gps`. Applies sequential updates (position
    /// then velocity) to avoid cross-covariance complexity.
    pub fn update_gps(&mut self, gps: &GpsMeasurement) -> Result<NavState, EkfError> {
        if !self.initialised{
            return Err(EkfError::NotInitialised);
        }

        if gps.position_ned == None && gps.velocity_ned == None{
            return Err(EkfError::NoGpsData);
        }

        if let Some(pos) = gps.position_ned{
            let mut h_pos = SMatrix::<f64, 3, 15>::zeros();
            h_pos.fixed_view_mut::<3, 3>(0, 0).copy_from(&Matrix3::identity());
            let innovation : Vector3<f64> = pos - self.state.fixed_rows::<3>(0);
            self.kalman_update_3dof(h_pos, innovation, gps.position_covariance)?;
        }

        if let Some(vel) = gps.velocity_ned{
            let mut h_vel = SMatrix::<f64, 3, 15>::zeros();
            h_vel.fixed_view_mut::<3, 3>(0, 3).copy_from(&Matrix3::identity());
            let innovation : Vector3<f64> = vel - self.state.fixed_rows::<3>(3);
            let vel_cov = gps.velocity_covariance.unwrap_or(Matrix3::identity() * self.config.gps_vel_noise.powi(2));
            self.kalman_update_3dof(h_vel, innovation, vel_cov)?;
        }

        Ok(self.state().unwrap())
    }

 
    pub fn state(&self) -> Option<NavState> {
        if !self.initialised{
            return None;
        }
        Some(NavState{
            timestamp    : self.last_imu_time.unwrap_or(0.0),
            position     : self.state.fixed_rows::<3>(0).into(),
            velocity     : self.state.fixed_rows::<3>(3).into(),                                                                                                          
            euler        : self.state.fixed_rows::<3>(6).into(),                                                                                                              
            bias_accel   : self.state.fixed_rows::<3>(9).into(),
            bias_gyro    : self.state.fixed_rows::<3>(12).into(),
            position_std : Vector3::new(                                                                                                                                        
                                self.covariance[(0,0)].sqrt(),
                                self.covariance[(1,1)].sqrt(),
                                self.covariance[(2,2)].sqrt(),
                            ),
            velocity_std : Vector3::new(
                                self.covariance[(3,3)].sqrt(),
                                self.covariance[(4,4)].sqrt(),
                                self.covariance[(5,5)].sqrt(),
                            ),
            euler_std    : Vector3::new(
                                self.covariance[(6,6)].sqrt(),
                                self.covariance[(7,7)].sqrt(),
                                self.covariance[(8,8)].sqrt(),
                            ),
        })
    }

    pub fn is_initialised(&self) -> bool {
        self.initialised
    }

    #[cfg(test)]
    pub(crate) fn covariance_diagonal(&self) -> [f64; 15] {
        std::array::from_fn(|i| self.covariance[(i, i)])
    }

    // ── Private helpers ───────────────────────────────────────────────────

    /// Build the continuous-time state Jacobian Fc (15×15).
    ///
    /// Non-zero blocks:
    /// - Fc[0:3, 3:6]  = I₃              (ṗ = v)
    /// - Fc[3:6, 6:9]  = ∂(R·a_corr)/∂euler
    /// - Fc[3:6, 9:12] = −R
    /// - Fc[6:9, 6:9]  = ∂(T·ω_corr)/∂euler
    /// - Fc[6:9, 12:15]= −T
    fn build_fc(
        &self,
        euler:  &Vector3<f64>,
        a_corr: &Vector3<f64>,
        w_corr: &Vector3<f64>,
        r:      &Matrix3<f64>,
        t_mat:  &Matrix3<f64>,
    ) -> CovMat {
        let mut fc = CovMat::zeros();
        fc.fixed_view_mut::<3, 3>(0, 3).copy_from(&Matrix3::identity());
        fc.fixed_view_mut::<3, 3>(3, 6).copy_from(&drot_vec_deuler(euler, a_corr));
        fc.fixed_view_mut::<3, 3>(3, 9).copy_from(&(-r));
        fc.fixed_view_mut::<3, 3>(6, 6).copy_from(&deulerrate_vec_deuler(euler, w_corr));
        fc.fixed_view_mut::<3, 3>(6, 12).copy_from(&(-t_mat));
        fc
    }

    /// Build the noise input matrix G (15×12).
    ///
    /// Noise inputs: [n_a(3), n_g(3), n_ba(3), n_bg(3)]
    ///
    /// Non-zero blocks:
    /// - G[3:6,  0:3]  = R     (accel noise enters velocity)
    /// - G[6:9,  3:6]  = T     (gyro noise enters attitude)
    /// - G[9:12, 6:9]  = I₃   (accel bias random walk)
    /// - G[12:15,9:12] = I₃   (gyro bias random walk)
    fn build_g(&self, r: &Matrix3<f64>, t_mat: &Matrix3<f64>) -> SMatrix<f64, 15, 12> {
        let mut g = SMatrix::<f64, 15, 12>::zeros();
        g.fixed_view_mut::<3, 3>(3, 0).copy_from(&r);
        g.fixed_view_mut::<3, 3>(6, 3).copy_from(&t_mat);
        g.fixed_view_mut::<3, 3>(9, 6).copy_from(&Matrix3::identity());
        g.fixed_view_mut::<3, 3>(12, 9).copy_from(&Matrix3::identity());
        g
    }

    /// Build the continuous-time process noise PSD matrix Qc (12×12).
    ///
    /// Diagonal: [σ_a²·I₃, σ_g²·I₃, σ_ba²·I₃, σ_bg²·I₃]
    fn build_qc(&self) -> SMatrix<f64, 12, 12> {
        let sigma_a  = self.config.accel_noise_density;
        let sigma_g  = self.config.gyro_noise_density;
        let sigma_ba = self.config.accel_bias_noise;
        let sigma_bg = self.config.gyro_bias_noise;

        SMatrix::<f64, 12, 12>::from_diagonal(&SVector::from([                                                                                               
            sigma_a*sigma_a, sigma_a*sigma_a, sigma_a*sigma_a,
            sigma_g*sigma_g, sigma_g*sigma_g, sigma_g*sigma_g,
            sigma_ba*sigma_ba, sigma_ba*sigma_ba, sigma_ba*sigma_ba,
            sigma_bg*sigma_bg, sigma_bg*sigma_bg, sigma_bg*sigma_bg,
        ]))
    }

    /// Core Kalman update for a 3-dimensional measurement.
    ///
    /// Joseph form: P⁺ = (I−KH)·P·(I−KH)ᵀ + K·R·Kᵀ
    fn kalman_update_3dof(
        &mut self,
        h:          SMatrix<f64, 3, 15>,
        innovation: Vector3<f64>,
        r_noise:    Matrix3<f64>,
    ) -> Result<(), EkfError> {
        let s       = h * self.covariance * h.transpose() + r_noise;
        let s_inv   = match s.try_inverse() {
                            Some(inv) => inv,
                            None => return Err(EkfError::SingularInnovationCovariance),
                        };
        let k       = self.covariance * h.transpose() * s_inv;
        self.state += k * innovation;
        
        // Joseph form
        let i_kh        = CovMat::identity() - k * h;
        self.covariance = i_kh * self.covariance * i_kh.transpose() + k * r_noise * k.transpose();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_imu_produces_zero_velocity() {
        // A level stationary IMU reading [0, 0, −g] should produce no net
        // velocity change after one predict step.
        let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
        ekf.initialise(
            0.0,
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
        );
        // Specific force for a stationary level platform: R^T * (0 - g_NED) = [0, 0, -g]
        let imu = ImuMeasurement::new(
            0.01,
            Vector3::new(0.0, 0.0, -GRAVITY),
            Vector3::zeros(),
        );
        let state = ekf.predict(&imu).unwrap();
        assert!(state.velocity.norm() < 1e-10, "velocity should stay zero: {:?}", state.velocity);
    }

    #[test]
    fn gps_update_pulls_position_toward_measurement() {
        // After a GPS fix at [10, 0, 0], the estimated position should lie
        // strictly between 0 and 10 m North.
        let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
        ekf.initialise(
            0.0,
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
        );
        let gps = crate::gps::GpsMeasurement::position_only(
            0.0,
            Vector3::new(10.0, 0.0, 0.0),
            3.0,
        );
        let state = ekf.update_gps(&gps).unwrap();
        assert!(
            state.position[0] > 0.0 && state.position[0] < 10.0,
            "position {} should be in (0, 10)", state.position[0]
        );
    }

    #[test]
    fn gps_update_reduces_position_uncertainty() {
        // Position std should decrease after a GPS update.
        let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
        ekf.initialise(
            0.0,
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::zeros(),
        );
        let std_before = ekf.state().unwrap().position_std;
        let gps = crate::gps::GpsMeasurement::position_only(
            0.0,
            Vector3::new(1.0, 0.0, 0.0),
            3.0,
        );
        let state = ekf.update_gps(&gps).unwrap();
        assert!(
            state.position_std[0] < std_before[0],
            "position_std should decrease: {} -> {}", std_before[0], state.position_std[0]
        );
    }

    #[test]
    fn covariance_stays_positive_definite() {
        // Run 100 predict + 10 update cycles; all diagonal elements > 0.
        use crate::simulation::{Simulator, SimulatorConfig};
        let mut sim = Simulator::new(SimulatorConfig {
            duration_s:  1.0,
            imu_rate_hz: 100.0,
            gps_rate_hz: 10.0,
            ..SimulatorConfig::default()
        });
        let (truths, imus, gps_fixes) = sim.run();

        let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
        ekf.initialise(
            truths[0].timestamp,
            truths[0].position,
            truths[0].velocity,
            truths[0].euler,
            Vector3::zeros(),
            Vector3::zeros(),
        );

        let mut gps_iter = gps_fixes.iter().peekable();
        for imu in &imus {
            if let Some(g) = gps_iter.peek() {
                if (g.timestamp - imu.timestamp).abs() < 1e-9 {
                    let g = gps_iter.next().unwrap();
                    let _ = ekf.update_gps(g);
                }
            }
            let _ = ekf.predict(imu);
        }

        // All diagonal covariance entries must be strictly positive.
        for (i, diag) in ekf.covariance_diagonal().iter().enumerate() {
            assert!(*diag > 0.0, "covariance[{i},{i}] = {diag} is not positive");
        }
    }

    #[test]
    fn uninitialised_predict_returns_error() {
        // Calling predict before initialise should return EkfError::NotInitialised.
        let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
        let imu = ImuMeasurement::new(0.01, Vector3::zeros(), Vector3::zeros());
        let result = ekf.predict(&imu);
        assert!(matches!(result, Err(EkfError::NotInitialised)));
    }
}
