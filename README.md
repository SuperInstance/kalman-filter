# robo-kalman-filter

Kalman filter and extensions for state estimation in Rust: basic Kalman, extended Kalman (EKF), and unscented Kalman (UKF) basics.

## Features

- **Kalman Filter**: Standard linear Kalman filter with predict/update cycle
- **Extended Kalman Filter (EKF)**: Nonlinear state estimation with Jacobian linearization
- **Unscented Kalman Filter (UKF)**: Sigma-point based nonlinear estimation
- **State/Covariance Types**: Reusable `StateVector` and `CovarianceMatrix` types
- **Zero Dependencies**: Pure `std` Rust

The crate on crates.io is `robo-kalman-filter`.

## Install

```toml
[dependencies]
robo-kalman-filter = "0.2"
```

## Usage

```rust
use robo_kalman_filter::{CovarianceMatrix, KalmanError, KalmanFilter, StateVector};

let mut kf = KalmanFilter::new(2, 1);
kf.F = CovarianceMatrix::from_vec(2, vec![1.0, 0.1, 0.0, 1.0]);
kf.H = vec![vec![1.0, 0.0]];
kf.step(&StateVector::from_vec(vec![1.0]))?;
# Ok::<(), KalmanError>(())
```

`predict`, `update` and `step` return an error, and leave the filter unchanged, if the sizes
do not fit, a value is not finite, the innovation covariance is singular, or (UKF) the state
covariance is not positive semi-definite.

## License

MIT

## Version history

See crates.io for releases and CHANGELOG.md for what changed.
