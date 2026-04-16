//! Rotation and kinematic utilities used internally by the EKF.
//!
//! The coordinate transform equivalents (LLA/ECEF/NED) live in the C++
//! layer (`cpp/include/nav_math.hpp`) and are exposed to Python via pybind11.
//! This module covers only what the Rust EKF needs internally.
//!
//! Convention: euler = [φ, θ, ψ] = [roll, pitch, yaw], ZYX composition
//! (R = Rz(ψ) · Ry(θ) · Rx(φ)).

use nalgebra::{Matrix3, Vector3};

// ---------------------------------------------------------------------------
// Rotation matrix
// ---------------------------------------------------------------------------

/// Body-to-NED rotation matrix from ZYX Euler angles.
///
/// Returns R such that `v_NED = R * v_body`.
pub fn rotation_matrix(euler: &Vector3<f64>) -> Matrix3<f64> {
    let (c1, s1) = (euler[0].cos(), euler[0].sin()); // roll  φ
    let (c2, s2) = (euler[1].cos(), euler[1].sin()); // pitch θ
    let (c3, s3) = (euler[2].cos(), euler[2].sin()); // yaw   ψ

    Matrix3::new(
        c3*c2,  c3*s2*s1 - s3*c1,  c3*s2*c1 + s3*s1,
        s3*c2,  s3*s2*s1 + c3*c1,  s3*s2*c1 - c3*s1,
          -s2,            c2*s1,             c2*c1,
    )
}

// ---------------------------------------------------------------------------
// Euler rate matrix
// ---------------------------------------------------------------------------

/// Euler-rate matrix T such that `euler_dot = T * omega_body`.
///
/// Singular at `|pitch| = π/2`; the EKF guards against this.
pub fn euler_rate_matrix(euler: &Vector3<f64>) -> Matrix3<f64> {
    let (c1, s1) = (euler[0].cos(), euler[0].sin()); // roll  φ
    let (c2, t2) = (euler[1].cos(), euler[1].tan()); // pitch θ

    Matrix3::new(
        1.0,  s1 * t2,  c1 * t2,
        0.0,       c1,      -s1,
        0.0,  s1 / c2,  c1 / c2,
    )
}

// ---------------------------------------------------------------------------
// Analytical Jacobians (needed for EKF F-matrix)
// ---------------------------------------------------------------------------

/// Derivative of `R(euler) * v` with respect to Euler angles.
///
/// Returns a 3×3 matrix where column i = `∂(R·v)/∂euler[i]`.
/// Used in the velocity row of the EKF state-transition Jacobian (Fc[3:6, 6:9]).
pub fn drot_vec_deuler(euler: &Vector3<f64>, v: &Vector3<f64>) -> Matrix3<f64> {
    let (c1, s1) = (euler[0].cos(), euler[0].sin()); // roll  φ
    let (c2, s2) = (euler[1].cos(), euler[1].sin()); // pitch θ
    let (c3, s3) = (euler[2].cos(), euler[2].sin()); // yaw   ψ

    // col i = (∂R/∂euler[i]) · v
    let col0 = Matrix3::new(                          // ∂/∂φ
        0.0,  c3*s2*c1 + s3*s1,  -c3*s2*s1 + s3*c1,
        0.0,  s3*s2*c1 - c3*s1,  -s3*s2*s1 - c3*c1,
        0.0,          c2*c1,              -c2*s1,
    ) * v;
    let col1 = Matrix3::new(                          // ∂/∂θ
        -c3*s2,  c3*c2*s1,  c3*c2*c1,
        -s3*s2,  s3*c2*s1,  s3*c2*c1,
            -c2,   -s2*s1,    -s2*c1,
    ) * v;
    let col2 = Matrix3::new(                          // ∂/∂ψ
        -s3*c2,  -s3*s2*s1 - c3*c1,  -s3*s2*c1 + c3*s1,
         c3*c2,   c3*s2*s1 - s3*c1,   c3*s2*c1 + s3*s1,
           0.0,              0.0,               0.0,
    ) * v;

    Matrix3::from_columns(&[col0, col1, col2])
}

/// Derivative of `T(euler) * omega` with respect to Euler angles.
///
/// Returns a 3×3 matrix where column i = `∂(T·ω)/∂euler[i]`.
/// Used in the attitude row of the EKF state-transition Jacobian (Fc[6:9, 6:9]).
/// Column 2 is zero because T does not depend on yaw.
pub fn deulerrate_vec_deuler(euler: &Vector3<f64>, omega: &Vector3<f64>) -> Matrix3<f64> {
    let (c1, s1) = (euler[0].cos(), euler[0].sin());                 // roll  φ
    let (s2, c2, t2) = (euler[1].sin(), euler[1].cos(), euler[1].tan()); // pitch θ

    // col i = (∂T/∂euler[i]) · omega
    let col0 = Matrix3::new(                          // ∂/∂φ
        0.0,  c1*t2,  -s1*t2,
        0.0,    -s1,     -c1,
        0.0,  c1/c2,  -s1/c2,
    ) * omega;
    let col1 = Matrix3::new(                          // ∂/∂θ  (1/cos²θ = sec²θ)
        0.0,     s1/(c2*c2),     c1/(c2*c2),
        0.0,           0.0,           0.0,
        0.0,  s1*s2/(c2*c2),  c1*s2/(c2*c2),
    ) * omega;
    let col2 = Vector3::zeros();                      // ∂/∂ψ = 0

    Matrix3::from_columns(&[col0, col1, col2])
}

// ---------------------------------------------------------------------------
// Skew-symmetric matrix
// ---------------------------------------------------------------------------

/// Skew-symmetric (cross-product) matrix: `skew(v) * u = v × u`.
pub fn skew_symmetric(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(
          0.0, -v[2],  v[1],
         v[2],   0.0, -v[0],
        -v[1],  v[0],   0.0,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_matrix_zero_euler_is_identity() {
        let r = rotation_matrix(&Vector3::zeros());
        assert!((r - Matrix3::identity()).amax() < 1e-10);
    }

    #[test]
    fn rotation_matrix_is_orthogonal() {
        let r = rotation_matrix(&Vector3::new(0.1, 0.2, 0.3));
        assert!((r * r.transpose() - Matrix3::identity()).amax() < 1e-10);
    }

    #[test]
    fn drot_vec_jacobian_matches_finite_difference() {
        let euler = Vector3::new(0.1, 0.2, 0.3);
        let v     = Vector3::new(1.0, 2.0, 3.0);
        let h     = 1e-6;
        let j     = drot_vec_deuler(&euler, &v);

        for i in 0..3 {
            let mut ep = euler; ep[i] += h;
            let mut em = euler; em[i] -= h;
            let fd = (rotation_matrix(&ep) * v - rotation_matrix(&em) * v) / (2.0 * h);
            assert!((j.column(i) - fd).norm() < 1e-5, "column {i} mismatch");
        }
    }

    #[test]
    fn deulerrate_jacobian_matches_finite_difference() {
        let euler = Vector3::new(0.1, 0.2, 0.3);
        let omega = Vector3::new(1.0, 2.0, 3.0);
        let h     = 1e-6;
        let j     = deulerrate_vec_deuler(&euler, &omega);

        for i in 0..3 {
            let mut ep = euler; ep[i] += h;
            let mut em = euler; em[i] -= h;
            let fd = (euler_rate_matrix(&ep) * omega - euler_rate_matrix(&em) * omega) / (2.0 * h);
            assert!((j.column(i) - fd).norm() < 1e-5, "column {i} mismatch");
        }
    }
}
