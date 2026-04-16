#pragma once

#include <Eigen/Dense>
#include <array>
#include <stdexcept>

/// nav::math — coordinate transforms and rotation utilities.
///
/// Exposed to Python via pybind11 as the `nav_fusion_cpp` module.
/// Used internally by the Python pipeline alongside the Rust EKF.
namespace nav {
namespace math {

// ---------------------------------------------------------------------------
// Type aliases
// ---------------------------------------------------------------------------

using Vec3d = Eigen::Vector3d;
using Mat3d = Eigen::Matrix3d;

// ---------------------------------------------------------------------------
// WGS-84 constants
// ---------------------------------------------------------------------------

constexpr double WGS84_A  = 6'378'137.0;           ///< Semi-major axis [m]
constexpr double WGS84_E2 = 6.694'379'990'14e-3;    ///< First eccentricity squared
constexpr double GRAVITY  = 9.806'65;               ///< Standard gravity [m/s²]

// ---------------------------------------------------------------------------
// Rotation utilities
// ---------------------------------------------------------------------------

/// Rotation matrix from body frame to NED frame (ZYX Euler convention).
///
/// Returns R such that v_NED = R * v_body, where the rotation is
/// composed as R = Rz(yaw) * Ry(pitch) * Rx(roll).
///
/// @param roll   Rotation about x-axis [rad]
/// @param pitch  Rotation about y-axis [rad]
/// @param yaw    Rotation about z-axis [rad]
Mat3d rotation_matrix(double roll, double pitch, double yaw);

/// Euler-rate matrix T such that euler_dot = T * omega_body.
///
/// Relates body-frame gyroscope rates [p, q, r] to the time derivatives
/// of the ZYX Euler angles [roll_dot, pitch_dot, yaw_dot].
///
/// Undefined at pitch = ±90° (gimbal lock).
///
/// @param roll   Current roll angle [rad]
/// @param pitch  Current pitch angle [rad]  — must satisfy |pitch| < π/2
/// @param yaw    Current yaw angle [rad]
Mat3d euler_rate_matrix(double roll, double pitch, double yaw);

// ---------------------------------------------------------------------------
// WGS-84 coordinate transforms
// ---------------------------------------------------------------------------

/// Convert geodetic coordinates to ECEF Cartesian.
///
/// @param lat_deg  Geodetic latitude  [°], range −90 … +90
/// @param lon_deg  Geodetic longitude [°], range −180 … +180
/// @param alt_m    Ellipsoidal altitude [m]
/// @return         ECEF position [X, Y, Z] in metres
Vec3d lla_to_ecef(double lat_deg, double lon_deg, double alt_m);

/// Rotation matrix from ECEF to local NED at a given geodetic reference point.
///
/// @param ref_lat_deg  Reference geodetic latitude [°]
/// @param ref_lon_deg  Reference geodetic longitude [°]
Mat3d ecef_to_ned_rotation(double ref_lat_deg, double ref_lon_deg);

/// Convert a geodetic point to local NED relative to a reference origin.
///
/// Performs a full ECEF conversion — accurate for baselines up to ~100 km.
///
/// @param lat_deg      Target geodetic latitude [°]
/// @param lon_deg      Target geodetic longitude [°]
/// @param alt_m        Target altitude [m]
/// @param ref_lat_deg  Reference latitude [°]
/// @param ref_lon_deg  Reference longitude [°]
/// @param ref_alt_m    Reference altitude [m]
/// @return             NED displacement [North, East, Down] in metres
Vec3d lla_to_ned(double lat_deg, double lon_deg, double alt_m,
                 double ref_lat_deg, double ref_lon_deg, double ref_alt_m);

// ---------------------------------------------------------------------------
// NED converter (stateful — caches reference point)
// ---------------------------------------------------------------------------

/// Converts successive GPS fixes to NED relative to a fixed origin.
///
/// Intended to be constructed once at filter initialisation and reused
/// for every incoming GPS fix during a mission.
class NedConverter {
public:
    /// Construct with a geodetic reference origin.
    NedConverter(double ref_lat_deg, double ref_lon_deg, double ref_alt_m);

    /// Convert a geodetic point to NED [m] relative to the stored origin.
    Vec3d to_ned(double lat_deg, double lon_deg, double alt_m) const;

    double ref_lat() const { return ref_lat_deg_; }
    double ref_lon() const { return ref_lon_deg_; }
    double ref_alt() const { return ref_alt_m_; }

private:
    double ref_lat_deg_;
    double ref_lon_deg_;
    double ref_alt_m_;
    Vec3d  ecef_ref_;
    Mat3d  r_ecef_to_ned_;
};

} // namespace math
} // namespace nav
