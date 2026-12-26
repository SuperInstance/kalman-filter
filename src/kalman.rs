//! Basic Kalman filter for linear state estimation.

#![allow(
    clippy::upper_case_acronyms,
    clippy::many_single_char_names,
    non_snake_case
)]

use crate::covariance::CovarianceMatrix;
use crate::linalg::{self, add, mul, shape, symmetrise, transpose, vector, MAX_DIM};
use crate::state::StateVector;
use crate::KalmanError;

/// Standard linear Kalman filter.
#[allow(non_snake_case)]
pub struct KalmanFilter {
    /// State dimension
    pub n: usize,
    /// Measurement dimension
    pub m: usize,
    /// State transition matrix (n x n)
    pub F: CovarianceMatrix,
    /// Observation matrix (m x n)
    pub H: Vec<Vec<f64>>,
    /// Process noise covariance (n x n)
    pub Q: CovarianceMatrix,
    /// Measurement noise covariance (m x m)
    pub R: CovarianceMatrix,
    /// State estimate
    pub x: StateVector,
    /// Estimate covariance
    pub P: CovarianceMatrix,
}

impl KalmanFilter {
    /// Create a new Kalman filter with given dimensions.
    pub fn new(n: usize, m: usize) -> Self {
        Self {
            n,
            m,
            F: CovarianceMatrix::identity(n),
            H: vec![vec![0.0; n]; m],
            Q: CovarianceMatrix::identity(n),
            R: CovarianceMatrix::identity(m),
            x: StateVector::zeros(n),
            P: CovarianceMatrix::identity(n),
        }
    }

    fn check(&self) -> Result<(), KalmanError> {
        let (n, m) = (self.n, self.m);
        if n == 0 || m == 0 || n > MAX_DIM || m > MAX_DIM {
            return Err(KalmanError::Invalid("dimension out of range"));
        }
        shape(&self.F.data, n, n, "F must be n x n")?;
        shape(&self.H, m, n, "H must be m x n")?;
        shape(&self.Q.data, n, n, "Q must be n x n")?;
        shape(&self.R.data, m, m, "R must be m x m")?;
        shape(&self.P.data, n, n, "P must be n x n")?;
        vector(&self.x.data, n, "x must have n values")
    }

    /// Predict step: x = F x, P = F P F^T + Q.
    pub fn predict(&mut self) -> Result<(), KalmanError> {
        self.check()?;
        let x = self.F.mul_state(&self.x);
        let f = &self.F.data;
        let mut p = add(&mul(&mul(f, &self.P.data), &transpose(f)), &self.Q.data);
        symmetrise(&mut p);
        linalg::finite(&x.data, &p)?;
        self.x = x;
        self.P.data = p;
        self.P.n = self.n;
        Ok(())
    }

    /// Update step with a measurement.
    pub fn update(&mut self, z: &StateVector) -> Result<(), KalmanError> {
        self.check()?;
        vector(&z.data, self.m, "z must have m values")?;
        let innovation: Vec<f64> = z
            .data
            .iter()
            .zip(&self.H)
            .map(|(z, row)| {
                z - row
                    .iter()
                    .zip(&self.x.data)
                    .map(|(h, x)| h * x)
                    .sum::<f64>()
            })
            .collect();
        let (x, p) = linalg::correct(
            &self.x.data,
            &self.P.data,
            &self.H,
            &self.R.data,
            &innovation,
        )?;
        self.x.data = x;
        self.P.data = p;
        self.P.n = self.n;
        Ok(())
    }

    /// Full step: predict then update. An error in either leaves the filter unchanged.
    pub fn step(&mut self, z: &StateVector) -> Result<(), KalmanError> {
        let before = (self.x.clone(), self.P.clone());
        let done = self.predict().and_then(|()| self.update(z));
        if done.is_err() {
            (self.x, self.P) = before;
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_estimation() {
        // Estimate a constant from noisy measurements
        let mut kf = KalmanFilter::new(1, 1);
        kf.F = CovarianceMatrix::identity(1); // State doesn't change
        kf.H = vec![vec![1.0]]; // Direct measurement
        kf.Q = CovarianceMatrix::from_elem(1, 1e-6);
        kf.R = CovarianceMatrix::from_elem(1, 0.1);
        kf.x = StateVector::zeros(1);

        for _ in 0..100 {
            let z = StateVector::from_vec(vec![5.0 + 0.3 * ((kf.x.data[0] * 17.0).sin())]);
            kf.step(&z).unwrap();
        }
        assert!((kf.x.data[0] - 5.0).abs() < 1.0, "got {}", kf.x.data[0]);
    }

    #[test]
    fn test_velocity_estimation() {
        // 2-state: [position, velocity], measure position only
        let mut kf = KalmanFilter::new(2, 1);
        let dt = 0.1;
        kf.F = CovarianceMatrix::from_vec(2, vec![1.0, dt, 0.0, 1.0]);
        kf.H = vec![vec![1.0, 0.0]];
        kf.Q = CovarianceMatrix::from_elem(2, 0.01);
        kf.R = CovarianceMatrix::from_elem(1, 1.0);
        kf.x = StateVector::zeros(2);

        let true_vel = 2.0;
        for i in 0..50 {
            let true_pos = true_vel * (i as f64) * dt;
            let noise = 0.5 * ((i as f64 * 0.7).sin());
            let z = StateVector::from_vec(vec![true_pos + noise]);
            kf.step(&z).unwrap();
        }
        assert!(
            (kf.x.data[1] - true_vel).abs() < 1.0,
            "velocity est: {}",
            kf.x.data[1]
        );
    }

    #[test]
    fn test_prediction_without_update() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.F = CovarianceMatrix::from_vec(1, vec![2.0]);
        kf.x = StateVector::from_vec(vec![1.0]);
        kf.predict().unwrap();
        assert!((kf.x.data[0] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_covariance_increases_on_predict() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.Q = CovarianceMatrix::from_elem(1, 0.1);
        let p_before = kf.P.data[0][0];
        kf.predict().unwrap();
        assert!(kf.P.data[0][0] > p_before);
    }

    #[test]
    fn test_covariance_decreases_on_update() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.H = vec![vec![1.0]];
        kf.R = CovarianceMatrix::from_elem(1, 0.01);
        kf.P = CovarianceMatrix::from_elem(1, 10.0);
        let p_before = kf.P.data[0][0];
        let z = StateVector::from_vec(vec![1.0]);
        kf.update(&z).unwrap();
        assert!(kf.P.data[0][0] < p_before);
    }

    #[test]
    fn test_noisy_measurement_filtering() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.F = CovarianceMatrix::identity(1);
        kf.H = vec![vec![1.0]];
        kf.Q = CovarianceMatrix::from_elem(1, 1e-6);
        kf.R = CovarianceMatrix::from_elem(1, 1.0);

        let true_val = 3.0;
        let mut estimates = Vec::new();
        for i in 0..200 {
            let noise = (i as f64 * 1.7).sin() * 2.0;
            let z = StateVector::from_vec(vec![true_val + noise]);
            kf.step(&z).unwrap();
            if i > 100 {
                estimates.push(kf.x.data[0]);
            }
        }
        let avg: f64 = estimates.iter().sum::<f64>() / estimates.len() as f64;
        assert!((avg - true_val).abs() < 0.5, "avg est: {}", avg);
    }
}
