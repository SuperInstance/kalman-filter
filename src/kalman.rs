//! Basic Kalman filter for linear state estimation.

#![allow(clippy::upper_case_acronyms, clippy::many_single_char_names, non_snake_case)]

use crate::state::StateVector;
use crate::covariance::CovarianceMatrix;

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

    /// Predict step: propagate state and covariance forward.
    pub fn predict(&mut self) {
        // x = F * x
        self.x = self.F.mul_state(&self.x);

        // P = F * P * F^T + Q
        let fp = self.F.mul_cov(&self.P);
        let ft = self.F.transpose();
        let fpft = fp.mul_cov(&ft);
        self.P = fpft.add(&self.Q);
    }

    /// Update step with a measurement.
    pub fn update(&mut self, z: &StateVector) {
        // y = z - H * x  (innovation)
        let hx = self.H_mul_state(&self.x);
        let y = StateVector::from_vec(
            z.data.iter().zip(hx.iter())
                .map(|(zi, hxi)| zi - hxi)
                .collect()
        );

        // S = H * P * H^T + R
        let ht = self.H_transpose();
        let pht = self.P.mul_matrix(&ht);
        let hph = self.H_mul_matrix(&pht.data);
        let s = add_matrices(&hph, &self.R.data);

        // K = P * H^T * S^-1
        let s_inv = invert_matrix(&s, self.m);
        let pht2 = self.P.mul_matrix(&ht);
        let k = pht2.mul_matrix(&s_inv);

        // x = x + K * y
        let ky = matrix_vec_mul(&k.data, &y.data);
        for i in 0..self.n {
            self.x.data[i] += ky[i];
        }

        // P = (I - K * H) * P
        let kh = mat_mul(&k.data, &self.H);
        let eye = identity_matrix(self.n);
        let ikh = sub_matrices(&eye, &kh);
        let new_p = mat_mul_cov(&ikh, &self.P.data);
        self.P = CovarianceMatrix { data: new_p, n: self.n };
    }

    /// Full step: predict then update.
    pub fn step(&mut self, z: &StateVector) {
        self.predict();
        self.update(z);
    }

    fn H_mul_state(&self, x: &StateVector) -> Vec<f64> {
        let mut result = vec![0.0; self.m];
        for i in 0..self.m {
            for j in 0..self.n {
                result[i] += self.H[i][j] * x.data[j];
            }
        }
        result
    }

    fn H_transpose(&self) -> Vec<Vec<f64>> {
        let mut ht = vec![vec![0.0; self.m]; self.n];
        for i in 0..self.m {
            for j in 0..self.n {
                ht[j][i] = self.H[i][j];
            }
        }
        ht
    }

    fn H_mul_matrix(&self, m: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        let rows = self.m;
        let cols = if m.is_empty() { 0 } else { m[0].len() };
        let mut result = vec![vec![0.0; cols]; rows];
        for i in 0..rows {
            for j in 0..cols {
                for k in 0..self.n {
                    result[i][j] += self.H[i][k] * m[k][j];
                }
            }
        }
        result
    }
}

// Helper functions
fn add_matrices(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = a.len();
    let cols = a[0].len();
    let mut r = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            r[i][j] = a[i][j] + b[i][j];
        }
    }
    r
}

fn sub_matrices(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = a.len();
    let cols = a[0].len();
    let mut r = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            r[i][j] = a[i][j] - b[i][j];
        }
    }
    r
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = a.len();
    let cols = if b.is_empty() { 0 } else { b[0].len() };
    let inner = if a.is_empty() { 0 } else { a[0].len() };
    let mut r = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            for k in 0..inner {
                r[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    r
}

fn mat_mul_cov(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    mat_mul(a, b)
}

fn matrix_vec_mul(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let rows = m.len();
    let mut r = vec![0.0; rows];
    for i in 0..rows {
        for j in 0..v.len() {
            r[i] += m[i][j] * v[j];
        }
    }
    r
}

fn identity_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    for i in 0..n {
        m[i][i] = 1.0;
    }
    m
}

fn invert_matrix(m: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    // Gauss-Jordan elimination
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = m[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = aug[col][col];
        if pivot.abs() < 1e-12 {
            continue;
        }
        for j in 0..2 * n {
            aug[col][j] /= pivot;
        }
        for row in 0..n {
            if row == col { continue; }
            let factor = aug[row][col];
            for j in 0..2 * n {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = aug[i][n + j];
        }
    }
    inv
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
            kf.step(&z);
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
            kf.step(&z);
        }
        assert!((kf.x.data[1] - true_vel).abs() < 1.0, "velocity est: {}", kf.x.data[1]);
    }

    #[test]
    fn test_prediction_without_update() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.F = CovarianceMatrix::from_vec(1, vec![2.0]);
        kf.x = StateVector::from_vec(vec![1.0]);
        kf.predict();
        assert!((kf.x.data[0] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_covariance_increases_on_predict() {
        let mut kf = KalmanFilter::new(1, 1);
        kf.Q = CovarianceMatrix::from_elem(1, 0.1);
        let p_before = kf.P.data[0][0];
        kf.predict();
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
        kf.update(&z);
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
            kf.step(&z);
            if i > 100 {
                estimates.push(kf.x.data[0]);
            }
        }
        let avg: f64 = estimates.iter().sum::<f64>() / estimates.len() as f64;
        assert!((avg - true_val).abs() < 0.5, "avg est: {}", avg);
    }
}
