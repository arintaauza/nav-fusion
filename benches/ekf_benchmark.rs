//! Criterion benchmarks for the Rust EKF.
//!
//! Run with:  cargo bench
//! HTML reports → target/criterion/

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use nalgebra::Vector3;
use nav_fusion::{
    ekf::{EkfConfig, ExtendedKalmanFilter},
    gps::GpsMeasurement,
    imu::ImuMeasurement,
};

fn make_filter() -> ExtendedKalmanFilter {
    let mut ekf = ExtendedKalmanFilter::new(EkfConfig::default());
    ekf.initialise(
        0.0,
        Vector3::zeros(), Vector3::zeros(), Vector3::zeros(),
        Vector3::zeros(), Vector3::zeros(),
    );
    ekf
}

/// Benchmark a single IMU predict step.
fn bench_predict(c: &mut Criterion) {
    let mut ekf = make_filter();
    let mut t = 0.0_f64;
    c.bench_function("ekf_predict", |b| {
        b.iter(|| {
            t += 0.01;
            let imu = ImuMeasurement::new(
                black_box(t),
                Vector3::new(0.0, 0.0, -9.81),
                Vector3::zeros(),
            );
            ekf.predict(&imu).unwrap()
        })
    });
}

/// Benchmark a single GPS position+velocity update.
fn bench_update_gps(c: &mut Criterion) {
    let mut ekf = make_filter();
    for i in 0..100 {
        let imu = ImuMeasurement::new(
            (i + 1) as f64 * 0.01,
            Vector3::new(0.0, 0.0, -9.81),
            Vector3::zeros(),
        );
        ekf.predict(&imu).unwrap();
    }
    let gps = GpsMeasurement::position_velocity(
        1.0, Vector3::zeros(), Vector3::zeros(), 3.0, 0.1,
    );
    c.bench_function("ekf_update_gps", |b| {
        b.iter(|| ekf.update_gps(black_box(&gps)).unwrap())
    });
}

criterion_group!(benches, bench_predict, bench_update_gps);
criterion_main!(benches);
