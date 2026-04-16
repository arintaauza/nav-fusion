//! Rust integration tests — run the full simulate → filter loop and
//! assert that position error stays within acceptable bounds.

use nalgebra::Vector3;
use nav_fusion::{
    ekf::{EkfConfig, ExtendedKalmanFilter},
    simulation::{Simulator, SimulatorConfig, TrajectoryKind},
};

fn run_filter(sim_cfg: SimulatorConfig) -> Vec<f64> {
    let mut sim = Simulator::new(sim_cfg);
    let (truths, imus, gps) = sim.run();

    let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());

    ekf.initialise(
        truths[0].timestamp,
        gps[0].position_ned.unwrap(),
        Vector3::zeros(),
        truths[0].euler,
        Vector3::zeros(),
        Vector3::zeros(),
    );

    let mut gps_iter = gps.iter().peekable();
    let mut errors = Vec::new();

    for (imu, truth) in imus.iter().zip(truths.iter()) {
        if let Some(g) = gps_iter.peek() {
            if (g.timestamp - imu.timestamp).abs() < 1e-9 {
                let g = gps_iter.next().unwrap();
                let _ = ekf.update_gps(g);
            }
        }
        if let Ok(nav) = ekf.predict(imu) {
            let err = (nav.position - truth.position).norm();
            errors.push(err);
        }
    }

    errors
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

#[test]
fn stationary_platform_position_error_is_small() {
    let config = SimulatorConfig {
        trajectory: TrajectoryKind::Straight { speed_mps: 0.0, heading_rad: 0.0 },
        duration_s: 30.0,
        ..SimulatorConfig::default()
    };
    let errors = run_filter(config);
    assert!(rms(&errors) < 5.0, "RMS error {:.2} m exceeded 5 m", rms(&errors));
}

#[test]
fn circular_trajectory_steady_state_error_is_bounded() {
    let errors = run_filter(SimulatorConfig::default());
    // Use only the last 30 s (last half of 60 s run)
    let steady: Vec<f64> = errors.into_iter().skip(3000).collect();
    assert!(rms(&steady) < 10.0, "steady-state RMS {:.2} m exceeded 10 m", rms(&steady));
}

#[test]
fn filter_jacobians_match_finite_differences() {
    use nav_fusion::math::{deulerrate_vec_deuler, drot_vec_deuler, euler_rate_matrix, rotation_matrix};
    let euler = Vector3::new(0.1, 0.2, 0.3);
    let v     = Vector3::new(1.0, 2.0, 3.0);
    let omega = Vector3::new(0.1, 0.2, 0.3);
    let h     = 1e-6;

    let j_rot   = drot_vec_deuler(&euler, &v);
    let j_euler = deulerrate_vec_deuler(&euler, &omega);

    for i in 0..3 {
        let mut ep = euler; ep[i] += h;
        let mut em = euler; em[i] -= h;

        let fd_rot = (rotation_matrix(&ep) * v - rotation_matrix(&em) * v) / (2.0 * h);
        assert!((j_rot.column(i) - fd_rot).norm() < 1e-5, "drot col {i} mismatch");

        let fd_euler = (euler_rate_matrix(&ep) * omega - euler_rate_matrix(&em) * omega) / (2.0 * h);
        assert!((j_euler.column(i) - fd_euler).norm() < 1e-5, "deuler col {i} mismatch");
    }
}
