# Language Justification — nav-fusion

## One-line summary
**Geometry in C++, state estimation in Rust, analysis in Python.**

---

## C++ — Coordinate transforms (WGS-84, rotation matrices)

### The core reason
In real aerospace/navigation systems, WGS-84 libraries and IMU driver code are
almost always C++. This layer represents "the existing codebase you'd slot into."
Showing C++ here is a story about **interoperability with established codebases**,
not just language preference.

### Why it fits
- Coordinate transforms (LLA → ECEF → NED) are **stateless, one-shot calculations**.
  No long-running state, no mutation, no concurrency concerns.
- The computation is a fixed formula. The risk of a subtle bug corrupting ongoing
  state does not exist here — wrong output is immediately visible.
- Eigen3 is the standard C++ linear algebra library in aerospace work.

### Why not Rust for this
Could work, but the C++ layer is also the "connect to existing nav libraries" story.
Replacing it with Rust would lose the interoperability demonstration.

---

## Rust — 15-state EKF and simulator

### The core reason
The EKF runs **continuously at IMU rate (100–400 Hz) for the entire mission**.
It maintains a 15×15 covariance matrix that **must stay positive definite**.
A memory bug (use-after-free, data race in a multithreaded future version) would
silently corrupt the covariance and produce wrong estimates — no crash, just
quietly wrong navigation. Rust eliminates that class of bug at compile time.

### Thread safety for parallelism
If you later parallelise (e.g., running predict on one thread while handling GPS
updates on another), Rust's ownership model prevents data races at compile time.
In C++ you'd need careful mutex discipline and hope. In Rust the compiler enforces it.

### No GC pauses
Python and Java have garbage collectors that can pause execution unpredictably.
At 400 Hz you have 2.5 ms per IMU cycle. A GC pause mid-cycle breaks real-time
guarantees. Rust has no garbage collector — memory is freed deterministically.

### Why not C++ for this
C++ could do it, and most production systems do. The argument is:
- **Covariance integrity** — silent corruption from memory bugs is the worst failure
  mode; Rust's borrow checker is a real safety advantage here
- **Portfolio** — showing both C++ and Rust demonstrates range
- **Modern systems programming** — Rust is increasingly used in safety-critical work

---

## Python — Pipeline, analysis, visualisation

### The core reason
This is the research/engineering workflow layer. NumPy, Pandas, SciPy, and
Matplotlib are the standard tools for IMU data processing, noise characterisation,
and filter evaluation. There is no better alternative for this use case.

### What it does
- **Orchestration only** — Python is not in the real-time loop; the EKF runs in Rust at IMU rate
- **Pipeline**: drives the C++ and Rust extensions, iterates sensor data, merges IMU/GPS streams
- **Analysis**: Allan deviation (IMU noise characterisation), PSD, error metrics (RMS, NEES)
- **Visualisation**: trajectory plots, error over time, bias convergence, Allan deviation curves

### Why it fits
- Stateless analysis functions; correctness is easy to verify visually
- Pandas DataFrames are natural for timestamped sensor CSV data
- A Jupyter notebook can drive the entire pipeline — readable by non-engineers

---

## Interview talking point
> "The boundary is geometry in C++ and state estimation in Rust. The C++ layer
> mirrors what you'd find in an existing aerospace codebase — standard WGS-84
> transforms, Eigen. The Rust EKF is where I wanted compile-time guarantees:
> the covariance matrix runs for the whole mission and a silent memory error
> would give wrong navigation with no crash. If I later parallelise predict
> and update, Rust's ownership model enforces thread safety for free."
