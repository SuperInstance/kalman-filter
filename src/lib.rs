//! # kalman-filter
//!
//! Kalman filter and extensions for state estimation: basic Kalman, extended Kalman (EKF),
//! and unscented Kalman (UKF) basics. Pure Rust, no external dependencies.

#![allow(clippy::many_single_char_names, clippy::struct_field_names, clippy::needless_range_loop, clippy::ptr_arg)]

pub mod kalman;
pub mod extended;
pub mod unscented;
pub mod state;
pub mod covariance;

pub use kalman::KalmanFilter;
pub use extended::ExtendedKalmanFilter;
pub use state::StateVector;
pub use covariance::CovarianceMatrix;
