//! Extended Kalman Filter (EKF) for nonlinear systems.

use crate::state::StateVector;
use crate::covariance::CovarianceMatrix;

/// Function type for state transition f(x)
pub type StateFn = fn(&StateVector) -> StateVector;
/// Function type for measurement prediction h(x)
pub type MeasureFn = fn(&StateVector) -> StateVector;
/// Jacobian function type (returns n x n or m x n matrix)
pub type JacobianFn = fn(&StateVector) -> Vec<Vec<f64>>;

/// Extended Kalman Filter for nonlinear state estimation.
#[allow(non_snake_case)]
pub struct ExtendedKalmanFilter {
    pub n: usize,
    pub m: usize,
    /// Nonlinear state transition function
    pub f: StateFn,
    /// Nonlinear measurement function
    pub h: MeasureFn,
    /// Jacobian of f w.r.t. state (∂f/∂x)
    pub fj: JacobianFn,
    /// Jacobian of h w.r.t. state (∂h/∂x)
    pub hj: JacobianFn,
    /// Process noise covariance
    pub Q: CovarianceMatrix,
    /// Measurement noise covariance
    pub R: CovarianceMatrix,
    /// State estimate
    pub x: StateVector,
    /// Estimate covariance
    pub P: CovarianceMatrix,
}

impl ExtendedKalmanFilter {
    /// Create a new EKF with given dimensions and functions.
    pub fn new(
        n: usize,
        m: usize,
        f: StateFn,
        h: MeasureFn,
        fj: JacobianFn,
        hj: JacobianFn,
    ) -> Self {
        Self {
            n, m, f, h, fj, hj,
            Q: CovarianceMatrix::identity(n),
            R: CovarianceMatrix::identity(m),
            x: StateVector::zeros(n),
            P: CovarianceMatrix::identity(n),
        }
    }

    /// Predict step: propagate nonlinear state and linearized covariance.
    pub fn predict(&mut self) {
        // x = f(x)
        self.x = (self.f)(&self.x);

        // F = Jacobian of f at x
        let fj = (self.fj)(&self.x);
        let fj_cov = CovarianceMatrix { data: fj, n: self.n };
        let ft = fj_cov.transpose();

        // P = F * P * F^T + Q
        let fp = fj_cov.mul_cov(&self.P);
        let fpft = fp.mul_cov(&ft);
        self.P = fpft.add(&self.Q);
    }

    /// Update step with measurement.
    pub fn update(&mut self, z: &StateVector) {
        let hj = (self.hj)(&self.x);

        // y = z - h(x)
        let hx = (self.h)(&self.x);
        let y: Vec<f64> = z.data.iter().zip(hx.data.iter())
            .map(|(zi, hxi)| zi - hxi)
            .collect();

        // HT = transpose of H (n x m)
        let mut ht = vec![vec![0.0; self.m]; self.n];
        for i in 0..self.m {
            for j in 0..self.n {
                ht[j][i] = hj[i][j];
            }
        }

        // P*HT (n x m)
        let pht = self.P.mul_matrix(&ht);

        // S = H * P * H^T + R (m x m)
        let mut hph = vec![vec![0.0; self.m]; self.m];
        for i in 0..self.m {
            for j in 0..self.m {
                for k in 0..self.n {
                    hph[i][j] += hj[i][k] * pht.data[k][j];
                }
            }
        }
        for i in 0..self.m {
            for j in 0..self.m {
                hph[i][j] += self.R.data[i][j];
            }
        }

        // K = P * H^T * S^-1 (n x m)
        let s_inv = invert_matrix_ekf(&hph, self.m);
        let mut k = vec![vec![0.0; self.m]; self.n];
        for i in 0..self.n {
            for j in 0..self.m {
                for l in 0..self.m {
                    k[i][j] += pht.data[i][l] * s_inv[l][j];
                }
            }
        }

        // x = x + K * y
        for i in 0..self.n {
            for j in 0..self.m {
                self.x.data[i] += k[i][j] * y[j];
            }
        }

        // P = (I - K * H) * P
        let mut kh = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                for l in 0..self.m {
                    kh[i][j] += k[i][l] * hj[l][j];
                }
            }
        }
        let mut ikh = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                ikh[i][j] = if i == j { 1.0 } else { 0.0 } - kh[i][j];
            }
        }
        let mut new_p = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                for l in 0..self.n {
                    new_p[i][j] += ikh[i][l] * self.P.data[l][j];
                }
            }
        }
        self.P = CovarianceMatrix { data: new_p, n: self.n };
    }

    /// Full EKF step.
    pub fn step(&mut self, z: &StateVector) {
        self.predict();
        self.update(z);
    }
}

fn invert_matrix_ekf(m: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = m[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = aug[col][col];
        if pivot.abs() < 1e-12 { continue; }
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

    fn linear_f(x: &StateVector) -> StateVector {
        StateVector::from_vec(vec![x.data[0] + 0.1 * x.data[1], x.data[1]])
    }
    fn linear_h(x: &StateVector) -> StateVector {
        StateVector::from_vec(vec![x.data[0]])
    }
    fn linear_fj(_x: &StateVector) -> Vec<Vec<f64>> {
        vec![vec![1.0, 0.1], vec![0.0, 1.0]]
    }
    fn linear_hj(_x: &StateVector) -> Vec<Vec<f64>> {
        vec![vec![1.0, 0.0]]
    }

    #[test]
    fn test_ekf_linear_system() {
        let mut ekf = ExtendedKalmanFilter::new(2, 1, linear_f, linear_h, linear_fj, linear_hj);
        ekf.Q = CovarianceMatrix::from_elem(2, 0.01);
        ekf.R = CovarianceMatrix::from_elem(1, 1.0);
        ekf.x = StateVector::from_vec(vec![0.0, 1.0]);

        for i in 0..50 {
            let true_pos = (i as f64) * 0.1;
            let z = StateVector::from_vec(vec![true_pos + 0.1 * (i as f64 * 0.3).sin()]);
            ekf.step(&z);
        }
        assert!((ekf.x.data[1] - 1.0).abs() < 1.0, "velocity est: {}", ekf.x.data[1]);
    }

    #[test]
    fn test_ekf_nonlinear_tracking() {
        // Track a rotating object
        fn rot_f(x: &StateVector) -> StateVector {
            let _angle = x.data[2];
            let dt = 0.1;
            StateVector::from_vec(vec![
                x.data[0] + x.data[2].cos() * x.data[3] * dt,
                x.data[1] + x.data[2].sin() * x.data[3] * dt,
                x.data[2],
                x.data[3],
            ])
        }
        fn rot_h(x: &StateVector) -> StateVector {
            StateVector::from_vec(vec![x.data[0], x.data[1]])
        }
        fn rot_fj(x: &StateVector) -> Vec<Vec<f64>> {
            let s = x.data[2].sin();
            let c = x.data[2].cos();
            let v = x.data[3];
            let dt = 0.1;
            vec![
                vec![1.0, 0.0, -s * v * dt, c * dt],
                vec![0.0, 1.0, c * v * dt, s * dt],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ]
        }
        fn rot_hj(_x: &StateVector) -> Vec<Vec<f64>> {
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]
        }

        let mut ekf = ExtendedKalmanFilter::new(4, 2, rot_f, rot_h, rot_fj, rot_hj);
        ekf.Q = CovarianceMatrix::from_elem(4, 0.01);
        ekf.R = CovarianceMatrix::from_elem(2, 0.5);
        ekf.x = StateVector::from_vec(vec![0.0, 0.0, 0.0, 1.0]);

        for i in 0..30 {
            let t = (i as f64) * 0.1;
            let px = t.cos() + 0.05 * (t * 3.0).sin();
            let py = t.sin() + 0.05 * (t * 2.0).cos();
            let z = StateVector::from_vec(vec![px, py]);
            ekf.step(&z);
        }
        // Should track roughly
        assert!(ekf.x.data[0].abs() < 5.0);
        assert!(ekf.x.data[1].abs() < 5.0);
    }

    #[test]
    fn test_ekf_covariance_evolution() {
        let mut ekf = ExtendedKalmanFilter::new(2, 1, linear_f, linear_h, linear_fj, linear_hj);
        ekf.Q = CovarianceMatrix::from_elem(2, 0.1);
        ekf.R = CovarianceMatrix::from_elem(1, 0.1);
        let p0 = ekf.P.data[0][0];
        ekf.predict();
        assert!(ekf.P.data[0][0] > p0);
    }

    #[test]
    fn test_ekf_update_reduces_uncertainty() {
        let mut ekf = ExtendedKalmanFilter::new(2, 1, linear_f, linear_h, linear_fj, linear_hj);
        ekf.R = CovarianceMatrix::from_elem(1, 0.01);
        ekf.P = CovarianceMatrix::from_elem(2, 10.0);
        let p_before = ekf.P.data[0][0];
        let z = StateVector::from_vec(vec![1.0]);
        ekf.update(&z);
        assert!(ekf.P.data[0][0] < p_before);
    }

    #[test]
    fn test_ekf_convergence() {
        let mut ekf = ExtendedKalmanFilter::new(2, 1, linear_f, linear_h, linear_fj, linear_hj);
        ekf.Q = CovarianceMatrix::from_elem(2, 0.001);
        ekf.R = CovarianceMatrix::from_elem(1, 0.1);
        ekf.x = StateVector::from_vec(vec![0.0, 0.0]);

        let true_vel = 2.0;
        for i in 0..100 {
            let true_pos = true_vel * (i as f64) * 0.1;
            let z = StateVector::from_vec(vec![true_pos]);
            ekf.step(&z);
        }
        assert!((ekf.x.data[1] - true_vel).abs() < 1.0, "vel est: {}", ekf.x.data[1]);
    }
}
