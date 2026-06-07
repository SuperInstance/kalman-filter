# kalman-filter

Kalman filter and extensions for state estimation in Rust: basic Kalman, extended Kalman (EKF), and unscented Kalman (UKF) basics.

## Features

- **Kalman Filter**: Standard linear Kalman filter with predict/update cycle
- **Extended Kalman Filter (EKF)**: Nonlinear state estimation with Jacobian linearization
- **Unscented Kalman Filter (UKF)**: Sigma-point based nonlinear estimation
- **State/Covariance Types**: Reusable `StateVector` and `CovarianceMatrix` types
- **Zero Dependencies**: Pure `std` Rust

## Usage

```rust
use kalman_filter::KalmanFilter;

let mut kf = KalmanFilter::new(2, 1);
kf.F = CovarianceMatrix::from_vec(2, vec![1.0, 0.1, 0.0, 1.0]);
kf.H = vec![vec![1.0, 0.0]];
kf.step(&StateVector::from_vec(vec![1.0]));
```

## License

MIT
