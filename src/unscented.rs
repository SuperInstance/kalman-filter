//! Unscented Kalman Filter (UKF) basics using sigma points.

use crate::state::StateVector;
use crate::covariance::CovarianceMatrix;

/// Unscented Kalman Filter.
#[allow(non_snake_case)]
pub struct UnscentedKalmanFilter {
    pub n: usize,
    pub m: usize,
    /// UKF parameters
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    /// State transition function
    pub f: fn(&StateVector) -> StateVector,
    /// Measurement function
    pub h: fn(&StateVector) -> StateVector,
    /// Process noise covariance
    pub Q: CovarianceMatrix,
    /// Measurement noise covariance
    pub R: CovarianceMatrix,
    /// State estimate
    pub x: StateVector,
    /// Estimate covariance
    pub P: CovarianceMatrix,
}

impl UnscentedKalmanFilter {
    /// Create a new UKF.
    pub fn new(
        n: usize,
        m: usize,
        f: fn(&StateVector) -> StateVector,
        h: fn(&StateVector) -> StateVector,
    ) -> Self {
        Self {
            n, m,
            alpha: 1e-3,
            beta: 2.0,
            kappa: 0.0,
            f, h,
            Q: CovarianceMatrix::identity(n),
            R: CovarianceMatrix::identity(m),
            x: StateVector::zeros(n),
            P: CovarianceMatrix::identity(n),
        }
    }

    fn lambda(&self) -> f64 {
        self.alpha * self.alpha * (self.n as f64 + self.kappa) - self.n as f64
    }

    /// Generate sigma points from current state and covariance.
    pub fn generate_sigma_points(&self) -> Vec<StateVector> {
        let lambda = self.lambda();
        let n = self.n;
        let scale = (n as f64 + lambda).sqrt();

        // Cholesky decomposition of P
        let l = cholesky(&self.P.data, n);

        let mut sigma_points = Vec::with_capacity(2 * n + 1);
        // Mean point
        sigma_points.push(self.x.clone());

        for i in 0..n {
            let mut sp = self.x.data.clone();
            for j in 0..n {
                sp[j] += scale * l[j][i];
            }
            sigma_points.push(StateVector::from_vec(sp));
        }
        for i in 0..n {
            let mut sp = self.x.data.clone();
            for j in 0..n {
                sp[j] -= scale * l[j][i];
            }
            sigma_points.push(StateVector::from_vec(sp));
        }
        sigma_points
    }

    fn compute_weights(&self) -> (Vec<f64>, Vec<f64>) {
        let lambda = self.lambda();
        let n = self.n;
        let wm0 = lambda / (n as f64 + lambda);
        let wc0 = wm0 + (1.0 - self.alpha * self.alpha + self.beta);
        let wmi = 1.0 / (2.0 * (n as f64 + lambda));
        let wci = wmi;

        let mut wm = vec![wm0];
        let mut wc = vec![wc0];
        for _ in 0..2 * n {
            wm.push(wmi);
            wc.push(wci);
        }
        (wm, wc)
    }

    /// Predict step using sigma point transformation.
    pub fn predict(&mut self) {
        let sigma_points = self.generate_sigma_points();
        let (wm, wc) = self.compute_weights();

        // Propagate sigma points through f
        let propagated: Vec<StateVector> = sigma_points.iter().map(|sp| (self.f)(sp)).collect();

        // Weighted mean
        let mut x_pred = vec![0.0; self.n];
        for (i, sp) in propagated.iter().enumerate() {
            for j in 0..self.n {
                x_pred[j] += wm[i] * sp.data[j];
            }
        }

        // Weighted covariance
        let mut p_pred = vec![vec![0.0; self.n]; self.n];
        for (i, sp) in propagated.iter().enumerate() {
            let diff: Vec<f64> = sp.data.iter().zip(x_pred.iter()).map(|(a, b)| a - b).collect();
            for j in 0..self.n {
                for k in 0..self.n {
                    p_pred[j][k] += wc[i] * diff[j] * diff[k];
                }
            }
        }
        // Add process noise
        for j in 0..self.n {
            for k in 0..self.n {
                p_pred[j][k] += self.Q.data[j][k];
            }
        }

        self.x = StateVector::from_vec(x_pred);
        self.P = CovarianceMatrix { data: p_pred, n: self.n };
    }

    /// Update step using sigma points.
    pub fn update(&mut self, z: &StateVector) {
        let sigma_points = self.generate_sigma_points();
        let (wm, wc) = self.compute_weights();

        // Transform sigma points through h
        let measurements: Vec<StateVector> = sigma_points.iter().map(|sp| (self.h)(sp)).collect();

        // Measurement mean
        let mut z_pred = vec![0.0; self.m];
        for (i, m) in measurements.iter().enumerate() {
            for j in 0..self.m {
                z_pred[j] += wm[i] * m.data[j];
            }
        }

        // Innovation covariance S
        let mut s = vec![vec![0.0; self.m]; self.m];
        for (i, m) in measurements.iter().enumerate() {
            let diff: Vec<f64> = m.data.iter().zip(z_pred.iter()).map(|(a, b)| a - b).collect();
            for j in 0..self.m {
                for k in 0..self.m {
                    s[j][k] += wc[i] * diff[j] * diff[k];
                }
            }
        }
        for j in 0..self.m {
            for k in 0..self.m {
                s[j][k] += self.R.data[j][k];
            }
        }

        // Cross covariance C
        let mut c = vec![vec![0.0; self.m]; self.n];
        for i in 0..sigma_points.len() {
            let xdiff: Vec<f64> = sigma_points[i].data.iter().zip(self.x.data.iter()).map(|(a, b)| a - b).collect();
            let zdiff: Vec<f64> = measurements[i].data.iter().zip(z_pred.iter()).map(|(a, b)| a - b).collect();
            for j in 0..self.n {
                for k in 0..self.m {
                    c[j][k] += wc[i] * xdiff[j] * zdiff[k];
                }
            }
        }

        // K = C * S^-1
        let s_inv = invert_matrix_ukf(&s, self.m);
        let mut k = vec![vec![0.0; self.m]; self.n];
        for i in 0..self.n {
            for j in 0..self.m {
                for l in 0..self.m {
                    k[i][j] += c[i][l] * s_inv[l][j];
                }
            }
        }

        // Update state
        let innovation: Vec<f64> = z.data.iter().zip(z_pred.iter()).map(|(a, b)| a - b).collect();
        for i in 0..self.n {
            for j in 0..self.m {
                self.x.data[i] += k[i][j] * innovation[j];
            }
        }

        // Update covariance: P = P - K * S * K^T
        for i in 0..self.n {
            for j in 0..self.n {
                for l in 0..self.m {
                    for p in 0..self.m {
                        self.P.data[i][j] -= k[i][l] * s[l][p] * k[j][p];
                    }
                }
            }
        }
    }

    /// Full UKF step.
    pub fn step(&mut self, z: &StateVector) {
        self.predict();
        self.update(z);
    }
}

fn cholesky(m: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i][k] * l[j][k];
            }
            if i == j {
                let val = m[i][j] - sum;
                l[i][j] = if val > 0.0 { val.sqrt() } else { 1e-6 };
            } else {
                let denom = l[j][j];
                if denom.abs() < 1e-12 {
                    l[i][j] = 0.0;
                } else {
                    l[i][j] = (m[i][j] - sum) / denom;
                }
            }
        }
    }
    l
}

fn invert_matrix_ukf(m: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n { aug[i][j] = m[i][j]; }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = aug[col][col];
        if pivot.abs() < 1e-12 { continue; }
        for j in 0..2 * n { aug[col][j] /= pivot; }
        for row in 0..n {
            if row == col { continue; }
            let factor = aug[row][col];
            for j in 0..2 * n { aug[row][j] -= factor * aug[col][j]; }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n { inv[i][j] = aug[i][n + j]; }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_f(x: &StateVector) -> StateVector { x.clone() }
    fn constant_h(x: &StateVector) -> StateVector { x.clone() }

    #[test]
    fn test_ukf_sigma_points_count() {
        let ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        let sp = ukf.generate_sigma_points();
        assert_eq!(sp.len(), 5); // 2n + 1
    }

    #[test]
    fn test_ukf_sigma_points_symmetric() {
        let ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        let sp = ukf.generate_sigma_points();
        // Points 1..n and n+1..2n should be symmetric around mean
        for i in 0..ukf.n {
            for j in 0..2 {
                let diff_pos = sp[1 + i].data[j] - sp[0].data[j];
                let diff_neg = sp[1 + ukf.n + i].data[j] - sp[0].data[j];
                assert!((diff_pos + diff_neg).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn test_ukf_constant_estimation() {
        let mut ukf = UnscentedKalmanFilter::new(1, 1, constant_f, constant_h);
        ukf.Q = CovarianceMatrix::from_elem(1, 1e-6);
        ukf.R = CovarianceMatrix::from_elem(1, 0.1);
        ukf.P = CovarianceMatrix::from_elem(1, 1.0);

        for _ in 0..50 {
            let z = StateVector::from_vec(vec![5.0]);
            ukf.step(&z);
        }
        assert!((ukf.x.data[0] - 5.0).abs() < 0.1, "got {}", ukf.x.data[0]);
    }

    #[test]
    fn test_ukf_weights_sum_to_one() {
        let ukf = UnscentedKalmanFilter::new(3, 1, constant_f, constant_h);
        let (wm, _) = ukf.compute_weights();
        let sum: f64 = wm.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_ukf_nonlinear_estimation() {
        // Track with nonlinear measurement
        fn f(x: &StateVector) -> StateVector {
            StateVector::from_vec(vec![x.data[0] + 0.1, x.data[1]])
        }
        fn h(x: &StateVector) -> StateVector {
            StateVector::from_vec(vec![x.data[0].sqrt().max(0.0)])
        }

        let mut ukf = UnscentedKalmanFilter::new(2, 1, f, h);
        ukf.Q = CovarianceMatrix::from_elem(2, 0.01);
        ukf.R = CovarianceMatrix::from_elem(1, 0.1);
        ukf.x = StateVector::from_vec(vec![0.5, 0.0]);
        ukf.P = CovarianceMatrix::identity(2);

        for i in 0..30 {
            let true_pos = 0.5 + (i as f64 + 1.0) * 0.1;
            let z = StateVector::from_vec(vec![true_pos.sqrt()]);
            ukf.step(&z);
        }
        // Should be tracking something reasonable
        assert!(ukf.x.data[0] > 0.0);
    }

    #[test]
    fn test_ukf_covariance_positive_definite() {
        let mut ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        ukf.step(&StateVector::from_vec(vec![1.0, 1.0]));
        // Diagonal should be positive
        assert!(ukf.P.data[0][0] > 0.0);
        assert!(ukf.P.data[1][1] > 0.0);
    }
}
