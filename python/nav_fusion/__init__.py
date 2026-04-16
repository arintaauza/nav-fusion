"""
nav_fusion — sensor fusion toolkit for inertial navigation.

Two compiled extensions are available after building:

    nav_fusion_cpp  (C++ via pybind11) — coordinate transforms, rotation matrices
    nav_fusion_rs   (Rust via PyO3)    — EKF, simulation

Both are imported here so users only need ``import nav_fusion``.
"""

try:
    import nav_fusion_cpp  # noqa: F401 — C++ extension (build with cmake)
except ImportError:
    nav_fusion_cpp = None  # type: ignore

try:
    import nav_fusion_rs   # noqa: F401 — Rust extension (build with maturin)
except ImportError:
    nav_fusion_rs = None   # type: ignore
