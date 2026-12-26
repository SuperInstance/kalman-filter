//! Unscented Kalman Filter (UKF) basics using sigma points.

use crate::covariance::CovarianceMatrix;
use crate::linalg::{self, cholesky, gain, mul, shape, symmetrise, transpose, vector, MAX_DIM};
use crate::state::StateVector;
use crate::KalmanError;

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
            n,
            m,
            alpha: 1e-3,
            beta: 2.0,
            kappa: 0.0,
            f,
            h,
            Q: CovarianceMatrix::identity(n),
            R: CovarianceMatrix::identity(m),
            x: StateVector::zeros(n),
            P: CovarianceMatrix::identity(n),
        }
    }

    fn lambda(&self) -> f64 {
        self.alpha * self.alpha * (self.n as f64 + self.kappa) - self.n as f64
    }

    fn check(&self) -> Result<(), KalmanError> {
        let (n, m) = (self.n, self.m);
        if n == 0 || m == 0 || n > MAX_DIM || m > MAX_DIM {
            return Err(KalmanError::Invalid("dimension out of range"));
        }
        let spread = n as f64 + self.lambda();
        if !(spread.is_finite() && spread > 0.0 && self.beta.is_finite()) {
            return Err(KalmanError::Invalid("alpha, beta, kappa"));
        }
        shape(&self.Q.data, n, n, "Q must be n x n")?;
        shape(&self.R.data, m, m, "R must be m x m")?;
        shape(&self.P.data, n, n, "P must be n x n")?;
        vector(&self.x.data, n, "x must have n values")
    }

    /// Generate sigma points from current state and covariance.
    pub fn generate_sigma_points(&self) -> Result<Vec<StateVector>, KalmanError> {
        self.check()?;
        let scale = (self.n as f64 + self.lambda()).sqrt();
        // Its columns are the rows of the transpose.
        let columns = transpose(&cholesky(&self.P.data, true)?);
        let mut sigma_points = vec![self.x.clone()];
        for sign in [scale, -scale] {
            for column in &columns {
                sigma_points.push(StateVector::from_vec(
                    self.x
                        .data
                        .iter()
                        .zip(column)
                        .map(|(x, l)| x + sign * l)
                        .collect(),
                ));
            }
        }
        Ok(sigma_points)
    }

    fn compute_weights(&self) -> (Vec<f64>, Vec<f64>) {
        let lambda = self.lambda();
        let spread = self.n as f64 + lambda;
        let mut wm = vec![1.0 / (2.0 * spread); 2 * self.n + 1];
        let mut wc = wm.clone();
        wm[0] = lambda / spread;
        wc[0] = wm[0] + (1.0 - self.alpha * self.alpha + self.beta);
        (wm, wc)
    }

    /// Weighted mean, taken as offsets from the centre point to limit cancellation.
    fn mean(weights: &[f64], points: &[StateVector]) -> Vec<f64> {
        let centre = &points[0].data;
        (0..centre.len())
            .map(|j| {
                centre[j]
                    + weights
                        .iter()
                        .zip(points)
                        .map(|(w, p)| w * (p.data[j] - centre[j]))
                        .sum::<f64>()
            })
            .collect()
    }

    fn transform(
        points: &[StateVector],
        g: fn(&StateVector) -> StateVector,
        len: usize,
    ) -> Result<Vec<StateVector>, KalmanError> {
        let out: Vec<StateVector> = points.iter().map(g).collect();
        for p in &out {
            vector(&p.data, len, "f or h returned the wrong values")?;
        }
        Ok(out)
    }

    fn spread(
        weights: &[f64],
        a: &[StateVector],
        a_mean: &[f64],
        b: &[StateVector],
        b_mean: &[f64],
    ) -> Vec<Vec<f64>> {
        let mut c = vec![vec![0.0; b_mean.len()]; a_mean.len()];
        for ((w, a), b) in weights.iter().zip(a).zip(b) {
            for (j, row) in c.iter_mut().enumerate() {
                for (k, v) in row.iter_mut().enumerate() {
                    *v += w * (a.data[j] - a_mean[j]) * (b.data[k] - b_mean[k]);
                }
            }
        }
        c
    }

    /// Predict step using sigma point transformation.
    pub fn predict(&mut self) -> Result<(), KalmanError> {
        let sigma = self.generate_sigma_points()?;
        let (wm, wc) = self.compute_weights();
        let moved = Self::transform(&sigma, self.f, self.n)?;
        let x = Self::mean(&wm, &moved);
        let mut p = linalg::add(&Self::spread(&wc, &moved, &x, &moved, &x), &self.Q.data);
        symmetrise(&mut p);
        linalg::finite(&x, &p)?;
        cholesky(&p, true)?;
        self.x = StateVector::from_vec(x);
        self.P.data = p;
        self.P.n = self.n;
        Ok(())
    }

    /// Update step using sigma points.
    pub fn update(&mut self, z: &StateVector) -> Result<(), KalmanError> {
        let sigma = self.generate_sigma_points()?;
        vector(&z.data, self.m, "z must have m values")?;
        let (wm, wc) = self.compute_weights();
        let seen = Self::transform(&sigma, self.h, self.m)?;
        let z_mean = Self::mean(&wm, &seen);
        let s = linalg::add(
            &Self::spread(&wc, &seen, &z_mean, &seen, &z_mean),
            &self.R.data,
        );
        let c = Self::spread(&wc, &sigma, &self.x.data, &seen, &z_mean);
        let k = gain(&c, &s)?;

        let x: Vec<f64> = self
            .x
            .data
            .iter()
            .zip(&k)
            .map(|(x, row)| {
                x + row
                    .iter()
                    .zip(z.data.iter().zip(&z_mean))
                    .map(|(k, (z, m))| k * (z - m))
                    .sum::<f64>()
            })
            .collect();
        let ksk = mul(&mul(&k, &s), &transpose(&k));
        let mut p = self.P.data.clone();
        for (row, sub) in p.iter_mut().zip(&ksk) {
            row.iter_mut().zip(sub).for_each(|(a, b)| *a -= b);
        }
        symmetrise(&mut p);
        // A variance that the measurement removed entirely may round below zero.
        for i in 0..self.n {
            if p[i][i] < 0.0 && p[i][i] >= -1e-6 * self.P.data[i][i].abs() {
                for j in 0..self.n {
                    p[i][j] = 0.0;
                    p[j][i] = 0.0;
                }
            }
        }
        linalg::finite(&x, &p)?;
        cholesky(&p, true)?;
        self.x.data = x;
        self.P.data = p;
        Ok(())
    }

    /// Full UKF step. An error in either part leaves the filter unchanged.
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

    fn constant_f(x: &StateVector) -> StateVector {
        x.clone()
    }
    fn constant_h(x: &StateVector) -> StateVector {
        x.clone()
    }

    #[test]
    fn test_ukf_sigma_points_count() {
        let ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        let sp = ukf.generate_sigma_points().unwrap();
        assert_eq!(sp.len(), 5); // 2n + 1
    }

    #[test]
    fn test_ukf_sigma_points_symmetric() {
        let ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        let sp = ukf.generate_sigma_points().unwrap();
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
            ukf.step(&z).unwrap();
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
            ukf.step(&z).unwrap();
        }
        // Should be tracking something reasonable
        assert!(ukf.x.data[0] > 0.0);
    }

    #[test]
    fn test_ukf_covariance_positive_definite() {
        let mut ukf = UnscentedKalmanFilter::new(2, 2, constant_f, constant_h);
        ukf.step(&StateVector::from_vec(vec![1.0, 1.0])).unwrap();
        // Diagonal should be positive
        assert!(ukf.P.data[0][0] > 0.0);
        assert!(ukf.P.data[1][1] > 0.0);
    }
}
