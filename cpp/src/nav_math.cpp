#include "nav_math.hpp"
#include <cmath>

namespace nav {
namespace math {

// ---------------------------------------------------------------------------
// Rotation utilities
// ---------------------------------------------------------------------------

Mat3d rotation_matrix(double roll, double pitch, double yaw) {
    const double c1 = std::cos(roll),  s1 = std::sin(roll);
    const double c2 = std::cos(pitch), s2 = std::sin(pitch);
    const double c3 = std::cos(yaw),   s3 = std::sin(yaw);

    // R = Rz(yaw) * Ry(pitch) * Rx(roll)
    Mat3d R;
    R << c3*c2,  c3*s2*s1 - s3*c1,  c3*s2*c1 + s3*s1,
         s3*c2,  s3*s2*s1 + c3*c1,  s3*s2*c1 - c3*s1,
           -s2,            c2*s1,             c2*c1;
    return R;
}

Mat3d euler_rate_matrix(double roll, double pitch, double yaw) {
    (void)yaw; // T does not depend on yaw
    const double c1 = std::cos(roll), s1 = std::sin(roll);
    const double t2 = std::tan(pitch), c2 = std::cos(pitch);

    Mat3d T;
    T << 1,  s1 * t2,  c1 * t2,
         0,  c1,      -s1,
         0,  s1 / c2,  c1 / c2;
    return T;
}
// ---------------------------------------------------------------------------
// WGS-84 coordinate transforms
// ---------------------------------------------------------------------------

Vec3d lla_to_ecef(double lat_deg, double lon_deg, double alt_m) {
    const double lat = lat_deg * M_PI / 180.0;
    const double lon = lon_deg * M_PI / 180.0;
    const double N = WGS84_A / std::sqrt(1.0 - WGS84_E2 * std::sin(lat) * std::sin(lat));
    return Vec3d(
        (N + alt_m) * std::cos(lat) * std::cos(lon),
        (N + alt_m) * std::cos(lat) * std::sin(lon),
        (N * (1.0 - WGS84_E2) + alt_m) * std::sin(lat)
    );
}

Mat3d ecef_to_ned_rotation(double ref_lat_deg, double ref_lon_deg) {
    const double lat = ref_lat_deg * M_PI / 180.0;
    const double lon = ref_lon_deg * M_PI / 180.0;
    Mat3d R;
    R << -std::sin(lat)*std::cos(lon), -std::sin(lat)*std::sin(lon),  std::cos(lat),
                       -std::sin(lon),                 std::cos(lon),  0.0,
         -std::cos(lat)*std::cos(lon), -std::cos(lat)*std::sin(lon), -std::sin(lat);
    return R;
}

Vec3d lla_to_ned(double lat_deg, double lon_deg, double alt_m,
                 double ref_lat_deg, double ref_lon_deg, double ref_alt_m) {
    const Vec3d ecef_target = lla_to_ecef(lat_deg, lon_deg, alt_m);
    const Vec3d ecef_ref = lla_to_ecef(ref_lat_deg, ref_lon_deg, ref_alt_m);
    const Mat3d R = ecef_to_ned_rotation(ref_lat_deg, ref_lon_deg);
    return R * (ecef_target - ecef_ref);
}

// ---------------------------------------------------------------------------
// NedConverter
// ---------------------------------------------------------------------------

NedConverter::NedConverter(double ref_lat_deg, double ref_lon_deg, double ref_alt_m)
    : ref_lat_deg_(ref_lat_deg),
      ref_lon_deg_(ref_lon_deg),
      ref_alt_m_(ref_alt_m)
{
    ecef_ref_      = lla_to_ecef(ref_lat_deg, ref_lon_deg, ref_alt_m);
    r_ecef_to_ned_ = ecef_to_ned_rotation(ref_lat_deg, ref_lon_deg);
}

Vec3d NedConverter::to_ned(double lat_deg, double lon_deg, double alt_m) const {
    return r_ecef_to_ned_ * (lla_to_ecef(lat_deg, lon_deg, alt_m) - ecef_ref_);
}

} // namespace math
} // namespace nav
