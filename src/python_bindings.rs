//! PyO3 bindings — exposes the Rust EKF and simulator to Python
//! as the `nav_fusion_rs` extension module.
//!
//! Build with:  `maturin develop --features python`
//!
//! Usage from Python:
//! ```python
//! import nav_fusion_rs as rs
//!
//! cfg = rs.EkfConfig()
//! ekf = rs.ExtendedKalmanFilter(cfg)
//! ekf.initialise(timestamp=0.0,
//!                position=[0, 0, 0], velocity=[0, 0, 0],
//!                euler=[0, 0, 0],
//!                bias_accel=[0, 0, 0], bias_gyro=[0, 0, 0])
//!
//! imu = rs.ImuMeasurement(timestamp=0.01, accel=[0,0,-9.81], gyro=[0,0,0])
//! state = ekf.predict(imu)
//! print(state.position)
//! ```

use pyo3::prelude::*;
use nalgebra::Vector3;

use crate::ekf::{EkfConfig as RsEkfConfig, ExtendedKalmanFilter as RsEkf, NavState as RsNavState};
use crate::gps::GpsMeasurement as RsGps;
use crate::imu::ImuMeasurement as RsImu;

// ── Helpers ───────────────────────────────────────────────────────────────

fn vec3_from_py(obj: &PyAny) -> PyResult<Vector3<f64>> {
    let v: [f64; 3] = obj.extract()?;
    Ok(Vector3::new(v[0], v[1], v[2]))
}

fn vec3_to_py(v: &Vector3<f64>) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

// ── ImuMeasurement ────────────────────────────────────────────────────────

#[pyclass(name = "ImuMeasurement")]
#[derive(Clone)]
pub struct PyImuMeasurement { inner: RsImu }

#[pymethods]
impl PyImuMeasurement {
    #[new]
    fn new(timestamp: f64, accel: &PyAny, gyro: &PyAny) -> PyResult<Self> {
        Ok(Self { inner: RsImu::new(timestamp, vec3_from_py(accel)?, vec3_from_py(gyro)?) })
    }
    #[getter] fn timestamp(&self) -> f64        { self.inner.timestamp }
    #[getter] fn accel(&self)     -> [f64; 3]   { vec3_to_py(&self.inner.accel) }
    #[getter] fn gyro(&self)      -> [f64; 3]   { vec3_to_py(&self.inner.gyro) }
}

// ── GpsMeasurement ────────────────────────────────────────────────────────

#[pyclass(name = "GpsMeasurement")]
#[derive(Clone)]
pub struct PyGpsMeasurement { inner: RsGps }

#[pymethods]
impl PyGpsMeasurement {
    #[staticmethod]
    fn position_only(timestamp: f64, position_ned: &PyAny, pos_std: f64) -> PyResult<Self> {
        Ok(Self { inner: RsGps::position_only(timestamp, vec3_from_py(position_ned)?, pos_std) })
    }
    #[staticmethod]
    fn position_velocity(
        timestamp: f64,
        position_ned: &PyAny,
        velocity_ned: &PyAny,
        pos_std: f64,
        vel_std: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RsGps::position_velocity(
                timestamp,
                vec3_from_py(position_ned)?,
                vec3_from_py(velocity_ned)?,
                pos_std, vel_std,
            ),
        })
    }
    #[getter] fn timestamp(&self)     -> f64              { self.inner.timestamp }
    #[getter] fn position_ned(&self)  -> Option<[f64; 3]> { self.inner.position_ned.as_ref().map(vec3_to_py) }
    #[getter] fn velocity_ned(&self)  -> Option<[f64; 3]> { self.inner.velocity_ned.as_ref().map(vec3_to_py) }
}

// ── EkfConfig ────────────────────────────────────────────────────────────

#[pyclass(name = "EkfConfig")]
#[derive(Clone)]
pub struct PyEkfConfig { pub inner: RsEkfConfig }

#[pymethods]
impl PyEkfConfig {
    #[new]
    fn new() -> Self { Self { inner: RsEkfConfig::default() } }

    #[getter] fn accel_noise_density(&self) -> f64 { self.inner.accel_noise_density }
    #[setter] fn set_accel_noise_density(&mut self, v: f64) { self.inner.accel_noise_density = v; }
    #[getter] fn gyro_noise_density(&self)  -> f64 { self.inner.gyro_noise_density }
    #[setter] fn set_gyro_noise_density(&mut self, v: f64)  { self.inner.gyro_noise_density = v; }
    #[getter] fn gps_pos_noise(&self)       -> f64 { self.inner.gps_pos_noise }
    #[setter] fn set_gps_pos_noise(&mut self, v: f64)       { self.inner.gps_pos_noise = v; }
    #[getter] fn gps_vel_noise(&self)       -> f64 { self.inner.gps_vel_noise }
    #[setter] fn set_gps_vel_noise(&mut self, v: f64)       { self.inner.gps_vel_noise = v; }
}

// ── NavState ──────────────────────────────────────────────────────────────

#[pyclass(name = "NavState")]
#[derive(Clone)]
pub struct PyNavState { inner: RsNavState }

#[pymethods]
impl PyNavState {
    #[getter] fn timestamp(&self)    -> f64      { self.inner.timestamp }
    #[getter] fn position(&self)     -> [f64; 3] { vec3_to_py(&self.inner.position) }
    #[getter] fn velocity(&self)     -> [f64; 3] { vec3_to_py(&self.inner.velocity) }
    #[getter] fn euler(&self)        -> [f64; 3] { vec3_to_py(&self.inner.euler) }
    #[getter] fn bias_accel(&self)   -> [f64; 3] { vec3_to_py(&self.inner.bias_accel) }
    #[getter] fn bias_gyro(&self)    -> [f64; 3] { vec3_to_py(&self.inner.bias_gyro) }
    #[getter] fn position_std(&self) -> [f64; 3] { vec3_to_py(&self.inner.position_std) }
    #[getter] fn velocity_std(&self) -> [f64; 3] { vec3_to_py(&self.inner.velocity_std) }
    #[getter] fn euler_std(&self)    -> [f64; 3] { vec3_to_py(&self.inner.euler_std) }
}

// ── ExtendedKalmanFilter ──────────────────────────────────────────────────

#[pyclass(name = "ExtendedKalmanFilter")]
pub struct PyExtendedKalmanFilter { inner: RsEkf }

#[pymethods]
impl PyExtendedKalmanFilter {
    #[new]
    fn new(config: PyEkfConfig) -> Self {
        Self { inner: RsEkf::new(config.inner) }
    }

    fn initialise(
        &mut self,
        timestamp:   f64,
        position:    &PyAny,
        velocity:    &PyAny,
        euler:       &PyAny,
        bias_accel:  &PyAny,
        bias_gyro:   &PyAny,
    ) -> PyResult<()> {
        self.inner.initialise(
            timestamp,
            vec3_from_py(position)?,
            vec3_from_py(velocity)?,
            vec3_from_py(euler)?,
            vec3_from_py(bias_accel)?,
            vec3_from_py(bias_gyro)?,
        );
        Ok(())
    }

    fn predict(&mut self, imu: &PyImuMeasurement) -> PyResult<PyNavState> {
        self.inner.predict(&imu.inner)
            .map(|s| PyNavState { inner: s })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn update_gps(&mut self, gps: &PyGpsMeasurement) -> PyResult<PyNavState> {
        self.inner.update_gps(&gps.inner)
            .map(|s| PyNavState { inner: s })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn is_initialised(&self) -> bool { self.inner.is_initialised() }

    fn state(&self) -> Option<PyNavState> {
        self.inner.state().map(|s| PyNavState { inner: s })
    }
}

// ── Module registration ───────────────────────────────────────────────────

pub fn register_module(m: &PyModule) -> PyResult<()> {
    m.add_class::<PyImuMeasurement>()?;
    m.add_class::<PyGpsMeasurement>()?;
    m.add_class::<PyEkfConfig>()?;
    m.add_class::<PyNavState>()?;
    m.add_class::<PyExtendedKalmanFilter>()?;
    Ok(())
}
