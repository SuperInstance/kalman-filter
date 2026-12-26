//! # kalman-filter
//!
//! Kalman filter and extensions for state estimation: basic Kalman, extended Kalman (EKF),
//! and unscented Kalman (UKF) basics. Pure Rust, no external dependencies.

#![allow(
    clippy::many_single_char_names,
    clippy::struct_field_names,
    clippy::needless_range_loop,
    clippy::ptr_arg
)]

pub mod covariance;
pub mod extended;
pub mod kalman;
mod linalg;
pub mod state;
pub mod unscented;

pub use covariance::CovarianceMatrix;
pub use extended::ExtendedKalmanFilter;
pub use kalman::KalmanFilter;
pub use state::StateVector;
pub use unscented::UnscentedKalmanFilter;

/// Why a step was refused. The filter is left as it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KalmanError {
    /// Wrong dimensions, or a value that is not finite.
    Invalid(&'static str),
    /// The innovation covariance S is singular or not positive definite.
    Singular,
    /// The state covariance P is not positive semi-definite.
    NotPositive,
}

impl std::fmt::Display for KalmanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "invalid input: {what}"),
            Self::Singular => f.write_str("innovation covariance is singular"),
            Self::NotPositive => f.write_str("state covariance is not positive semi-definite"),
        }
    }
}

impl std::error::Error for KalmanError {}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
