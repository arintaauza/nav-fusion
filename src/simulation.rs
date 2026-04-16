//! Synthetic trajectory generator for filter testing and validation.
//!
//! Produces ground-truth position/velocity/attitude and then applies
//! realistic IMU and GPS noise so the filter can be run and its output
//! compared against known truth.
//!
//! ## How it works
//!
//! 1. An analytic trajectory defines `p(t)`, `v(t)`, `a(t)`, `euler(t)`.
//! 2. True IMU specific force and angular rate are computed from the kinematics.
//! 3. Sensor bias and white noise are added to produce corrupted measurements.
//! 4. GPS fixes are generated at a lower rate with additive Gaussian noise.

use nalgebra::Vector3;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::ekf::GRAVITY;
use crate::gps::GpsMeasurement;
use crate::imu::ImuMeasurement;

// ---------------------------------------------------------------------------
// Trajectory types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TrajectoryKind {
    /// Constant-altitude horizontal circle.
    CircularLevel { radius_m: f64, speed_mps: f64 },
    /// Constant-heading, constant-speed straight line.
    Straight { speed_mps: f64, heading_rad: f64 },
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulatorConfig {
    pub trajectory:          TrajectoryKind,
    pub imu_rate_hz:         f64,
    pub gps_rate_hz:         f64,
    pub duration_s:          f64,
    pub accel_noise_density: f64,  // [m/s²/√Hz]
    pub gyro_noise_density:  f64,  // [rad/s/√Hz]
    pub accel_bias_true:     Vector3<f64>,
    pub gyro_bias_true:      Vector3<f64>,
    pub gps_pos_noise:       f64,  // 1-σ [m]
    pub gps_vel_noise:       f64,  // 1-σ [m/s]
    pub seed:                u64,
}

impl Default for SimulatorConfig {
    fn default() -> Self {
        Self {
            trajectory: TrajectoryKind::CircularLevel {
                radius_m: 200.0,
                speed_mps: 20.0,
            },
            imu_rate_hz:         100.0,
            gps_rate_hz:         1.0,
            duration_s:          60.0,
            accel_noise_density: 0.014,
            gyro_noise_density:  0.0028,
            accel_bias_true:     Vector3::new(0.05, -0.03, 0.02),
            gyro_bias_true:      Vector3::new(0.002, -0.001, 0.003),
            gps_pos_noise:       3.0,
            gps_vel_noise:       0.1,
            seed:                42,
        }
    }
}

// ---------------------------------------------------------------------------
// Ground truth
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruth {
    pub timestamp:             f64,
    pub position:              Vector3<f64>,  // NED [m]
    pub velocity:              Vector3<f64>,  // NED [m/s]
    pub euler:                 Vector3<f64>,  // [roll, pitch, yaw] [rad]
    /// What an ideal (noiseless, bias-free) IMU would read.
    pub specific_force_body:   Vector3<f64>,
    pub angular_velocity_body: Vector3<f64>,
}

// ---------------------------------------------------------------------------
// Simulator
// ---------------------------------------------------------------------------

pub struct Simulator {
    config: SimulatorConfig,
    rng:    rand::rngs::SmallRng,
}

impl Simulator {
    pub fn new(config: SimulatorConfig) -> Self {
        Self {
            rng: rand::rngs::SmallRng::seed_from_u64(config.seed),
            config,
        }
    }

    /// Run the full simulation.
    ///
    /// Returns `(ground_truth, imu_measurements, gps_measurements)`.
    ///
    /// Steps for each IMU epoch:
    /// 1. Evaluate the analytic trajectory at time `t`.
    /// 2. Compute true specific force: `f_body = Rᵀ · (a_NED − g_NED)`.
    /// 3. Compute true angular rate from Euler rates and the inverse Euler-rate matrix.
    /// 4. Add bias + white noise to get corrupted IMU output.
    /// 5. At GPS epochs, add Gaussian noise to true position/velocity.
    pub fn run(
        &mut self,
    ) -> (Vec<GroundTruth>, Vec<ImuMeasurement>, Vec<GpsMeasurement>) {
        use crate::math::{euler_rate_matrix, rotation_matrix};

        let dt      = 1.0 / self.config.imu_rate_hz;
        let n_steps = (self.config.duration_s * self.config.imu_rate_hz).round() as usize;
        let gps_every = (self.config.imu_rate_hz / self.config.gps_rate_hz).round() as usize;

        let accel_std = self.config.accel_noise_density * self.config.imu_rate_hz.sqrt();
        let gyro_std  = self.config.gyro_noise_density  * self.config.imu_rate_hz.sqrt();

        let accel_dist = Normal::new(0.0, accel_std).unwrap();
        let gyro_dist  = Normal::new(0.0, gyro_std).unwrap();
        let gps_pos_dist = Normal::new(0.0, self.config.gps_pos_noise).unwrap();
        let gps_vel_dist = Normal::new(0.0, self.config.gps_vel_noise).unwrap();

        let g_ned = Vector3::new(0.0, 0.0, GRAVITY);

        let mut truths = Vec::with_capacity(n_steps);
        let mut imus   = Vec::with_capacity(n_steps);
        let mut gps    = Vec::new();

        for i in 0..n_steps {
            let t = i as f64 * dt;

            let (position, velocity, acceleration, euler, euler_rate) = self.trajectory_at(t);

            let r   = rotation_matrix(&euler);
            let t_mat = euler_rate_matrix(&euler);

            // True specific force (body frame): f = Rᵀ · (a - g)
            let specific_force_body = r.transpose() * (acceleration - g_ned);

            // True angular rate (body frame): omega = T⁻¹ · euler_rate
            let omega_body = t_mat.try_inverse()
                .unwrap_or_default()
                * euler_rate;

            truths.push(GroundTruth {
                timestamp: t,
                position,
                velocity,
                euler,
                specific_force_body,
                angular_velocity_body: omega_body,
            });

            // Corrupt IMU measurements with bias + noise
            let accel_noise = Vector3::new(
                accel_dist.sample(&mut self.rng),
                accel_dist.sample(&mut self.rng),
                accel_dist.sample(&mut self.rng),
            );
            let gyro_noise = Vector3::new(
                gyro_dist.sample(&mut self.rng),
                gyro_dist.sample(&mut self.rng),
                gyro_dist.sample(&mut self.rng),
            );

            imus.push(ImuMeasurement {
                timestamp:    t,
                accel:        specific_force_body + self.config.accel_bias_true + accel_noise,
                gyro:         omega_body          + self.config.gyro_bias_true  + gyro_noise,
            });

            // GPS fix at every gps_every-th step
            if i % gps_every == 0 {
                let pos_noise = Vector3::new(
                    gps_pos_dist.sample(&mut self.rng),
                    gps_pos_dist.sample(&mut self.rng),
                    gps_pos_dist.sample(&mut self.rng),
                );
                let vel_noise = Vector3::new(
                    gps_vel_dist.sample(&mut self.rng),
                    gps_vel_dist.sample(&mut self.rng),
                    gps_vel_dist.sample(&mut self.rng),
                );

                gps.push(GpsMeasurement::position_velocity(                                                                                     
                    t,                                                                                                                                               
                    position + pos_noise,                                                                                                                            
                    velocity + vel_noise,                                                                                                                            
                    self.config.gps_pos_noise,                                                                                                                       
                    self.config.gps_vel_noise,
                ));
            }
        }

        (truths, imus, gps)
    }

    /// Ground-truth state at an arbitrary time (no noise).
    pub fn truth_at(&self, t: f64) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        let (position, velocity, _acceleration, euler, _euler_rate) = self.trajectory_at(t);
        (position, velocity, euler)
    }

    pub fn config(&self) -> &SimulatorConfig {
        &self.config
    }

    // ── Private helpers ───────────────────────────────────────────────────

    /// Evaluate the analytic trajectory at time `t`.
    ///
    /// Returns `(position, velocity, acceleration_ned, euler, euler_rate)`.
    fn trajectory_at(
        &self,
        t: f64,
    ) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        match &self.config.trajectory {
            TrajectoryKind::CircularLevel { radius_m, speed_mps } => {
                let omega = speed_mps / radius_m;          // angular rate [rad/s]
                let angle = omega * t;

                let position = Vector3::new(
                    radius_m * angle.cos(),
                    radius_m * angle.sin(),
                    0.0,
                );
                let velocity = Vector3::new(
                    -radius_m * omega * angle.sin(),
                    radius_m * omega * angle.cos(),
                    0.0,
                );
                let acceleration = Vector3::new(
                    -radius_m * omega * omega * angle.cos(),
                    -radius_m * omega * omega * angle.sin(),
                    0.0,
                );
                let euler      = Vector3::new(0.0, 0.0, angle + std::f64::consts::FRAC_PI_2);
                let euler_rate = Vector3::new(0.0, 0.0, omega);

                (position, velocity, acceleration, euler, euler_rate)
            }

            TrajectoryKind::Straight { speed_mps, heading_rad } => {
                let vn = speed_mps * heading_rad.cos();
                let ve = speed_mps * heading_rad.sin();

                let position     = Vector3::new(vn * t, ve * t, 0.0);
                let velocity     = Vector3::new(vn, ve, 0.0);
                let acceleration = Vector3::zeros();
                let euler        = Vector3::new(0.0, 0.0, *heading_rad);
                let euler_rate   = Vector3::zeros();

                (position, velocity, acceleration, euler, euler_rate)
            }
        }  
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_trajectory_closes_after_one_period() {
        // After exactly one revolution, position should equal start position.
        let sim = Simulator::new(SimulatorConfig::default());
        let radius = 200.0_f64;
        let speed  = 20.0_f64;
        let period = 2.0 * std::f64::consts::PI * radius / speed;

        let (p0, _, _, _, _) = sim.trajectory_at(0.0);
        let (p1, _, _, _, _) = sim.trajectory_at(period);

        assert!((p1 - p0).norm() < 1e-6, "circle did not close: {:?}", p1 - p0);
    }

    #[test]
    fn simulator_produces_correct_sample_counts() {
        // 10 s at 100 Hz → 1000 IMU samples; at 1 Hz → 10 GPS fixes.
        let config = SimulatorConfig {
            duration_s:  10.0,
            imu_rate_hz: 100.0,
            gps_rate_hz: 1.0,
            ..SimulatorConfig::default()
        };
        let mut sim = Simulator::new(config);
        let (truths, imus, gps) = sim.run();

        assert_eq!(imus.len(),    1000);
        assert_eq!(gps.len(),       10);
        assert_eq!(truths.len(), 1000);
    }

    #[test]
    fn straight_trajectory_has_constant_speed() {
        // velocity.norm() should equal speed_mps at any time t.
        let speed = 15.0_f64;
        let config = SimulatorConfig {
            trajectory: TrajectoryKind::Straight {
                speed_mps:   speed,
                heading_rad: 0.5,
            },
            ..SimulatorConfig::default()
        };
        let sim = Simulator::new(config);

        for t in [0.0, 1.0, 5.0, 30.0] {
            let (_, velocity, _, _, _) = sim.trajectory_at(t);
            assert!((velocity.norm() - speed).abs() < 1e-10);
        }
    }
}
