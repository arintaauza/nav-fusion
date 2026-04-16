# Motivation — personal notes

## What this project is

A software library that estimates position, velocity, and orientation by fusing
measurements from multiple sensors using an Extended Kalman Filter (EKF).

Designed so that:

- Today → works with normal MEMS IMUs + GPS
- Tomorrow → works with quantum inertial sensors (atom interferometers)

Same math. Same architecture. Different sensor quality.

---

## The problem it solves

You want to know: where am I, how fast, which way am I facing?

Examples where this matters: drones, submarines, spacecraft, underground mining vehicles.

**GPS alone is not enough:**
- Drops out indoors / underwater / in tunnels
- Can be jammed or spoofed

**IMU alone is not enough:**
- Accelerometers drift
- Gyroscopes accumulate bias error
- Position error grows unbounded over time

So you combine them. This is called sensor fusion.

---

## What an IMU is

IMU = Inertial Measurement Unit. Contains:
- Accelerometers → measure specific force (acceleration minus gravity)
- Gyroscopes → measure angular velocity

Fast (100–400 Hz), but drifts over time.

---

## What GPS gives you

- Absolute position (no drift)
- Slow (1–10 Hz)
- Noisy and sometimes unavailable

---

## What the EKF does

The EKF is an algorithm that:
1. **Predicts** — uses IMU + physics equations to propagate the state forward
2. **Corrects** — when a GPS fix arrives, pulls the estimate toward the measurement
3. **Tracks uncertainty** — maintains a covariance matrix describing how confident it is

It blends the fast-but-drifting IMU with the slow-but-absolute GPS.

The state vector it estimates:

```
x = [position(3), velocity(3), attitude(3), accel_bias(3), gyro_bias(3)]  — 15 states
```

Each time step:

```
Predict:  x_{k+1} = f(x_k, u_k)                          (physics)
Update:   x_{k+1} = x_{k+1} + K * (measurement - h(x))  (correction)
```

K is the Kalman gain — it decides how much to trust the measurement vs the prediction,
based on their relative uncertainties.

It's "extended" because the physics equations are nonlinear (rotation, coordinate frames),
so the filter linearises them at each step using a Jacobian matrix.

---

## Where quantum sensors come in

Replace the classical accelerometer with an atom interferometer, or the gyroscope with
a cold atom gyroscope. These have:
- Much lower bias drift
- Better long-term stability
- Often lower bandwidth

From the software side they still output:
- Acceleration measurement + noise covariance
- Angular rate measurement + noise covariance

The EKF doesn't care how the measurement was generated — only the value and its
uncertainty. So the same fusion architecture works for both sensor grades.
This is why the `ImuNoiseSpec` has a `quantum()` constructor alongside `consumer()`
and `tactical()`.

---

## What the project demonstrates

- Nonlinear state estimation (EKF with analytical Jacobians)
- Uncertainty propagation (covariance stays positive definite)
- Hardware-agnostic software design (sensor grade is a config parameter)
- GPS-denied navigation context (real use case in defense / aerospace / mining)
- Multilanguage systems integration (C++ geometry, Rust EKF, Python analysis)
