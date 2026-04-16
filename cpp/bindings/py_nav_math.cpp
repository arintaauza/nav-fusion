#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include "nav_math.hpp"

namespace py = pybind11;
using namespace nav::math;

PYBIND11_MODULE(nav_fusion_cpp, m) {
    m.doc() = R"(
        nav_fusion_cpp — C++ coordinate transforms and rotation utilities.

        Exposes WGS-84 geodetic conversions and rotation matrix helpers
        for use in the Python analysis pipeline alongside the Rust EKF.
    )";

    // ── Free functions ────────────────────────────────────────────────────

    m.def("rotation_matrix", &rotation_matrix,
          py::arg("roll"), py::arg("pitch"), py::arg("yaw"),
          "Body-to-NED rotation matrix (ZYX Euler). Returns a 3x3 numpy array.");

    m.def("euler_rate_matrix", &euler_rate_matrix,
          py::arg("roll"), py::arg("pitch"), py::arg("yaw"),
          "Euler-rate matrix T such that euler_dot = T @ omega_body.");

    m.def("lla_to_ecef", &lla_to_ecef,
          py::arg("lat_deg"), py::arg("lon_deg"), py::arg("alt_m"),
          "Convert geodetic LLA to ECEF Cartesian [m]. Returns a (3,) numpy array.");

    m.def("ecef_to_ned_rotation", &ecef_to_ned_rotation,
          py::arg("ref_lat_deg"), py::arg("ref_lon_deg"),
          "ECEF-to-NED rotation matrix at a geodetic reference point.");

    m.def("lla_to_ned", &lla_to_ned,
          py::arg("lat_deg"), py::arg("lon_deg"), py::arg("alt_m"),
          py::arg("ref_lat_deg"), py::arg("ref_lon_deg"), py::arg("ref_alt_m"),
          "Convert a geodetic point to NED [m] relative to a reference origin.");

    // ── NedConverter class ────────────────────────────────────────────────

    py::class_<NedConverter>(m, "NedConverter", R"(
        Converts GPS fixes to NED coordinates relative to a fixed origin.

        Construct once at filter start; reuse for every incoming fix.

        Example
        -------
        >>> conv = nav_fusion_cpp.NedConverter(51.5074, -0.1278, 10.0)
        >>> ned = conv.to_ned(51.508, -0.125, 10.0)
    )")
        .def(py::init<double, double, double>(),
             py::arg("ref_lat_deg"), py::arg("ref_lon_deg"), py::arg("ref_alt_m"))
        .def("to_ned", &NedConverter::to_ned,
             py::arg("lat_deg"), py::arg("lon_deg"), py::arg("alt_m"),
             "Convert a geodetic point to NED [m] relative to the stored origin.")
        .def_property_readonly("ref_lat", &NedConverter::ref_lat)
        .def_property_readonly("ref_lon", &NedConverter::ref_lon)
        .def_property_readonly("ref_alt", &NedConverter::ref_alt);
}
