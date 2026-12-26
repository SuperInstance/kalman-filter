//! Extended Kalman Filter (EKF) for nonlinear systems.

use crate::covariance::CovarianceMatrix;
use crate::linalg::{self, add, mul, shape, symmetrise, transpose, vector, MAX_DIM};
use crate::state::StateVector;
use crate::KalmanError;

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
            n,
            m,
            f,
            h,
            fj,
            hj,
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
        shape(&self.Q.data, n, n, "Q must be n x n")?;
        shape(&self.R.data, m, m, "R must be m x m")?;
        shape(&self.P.data, n, n, "P must be n x n")?;
        vector(&self.x.data, n, "x must have n values")
    }

    /// Predict step: propagate nonlinear state and linearized covariance.
    pub fn predict(&mut self) -> Result<(), KalmanError> {
        self.check()?;
        // The Jacobian belongs at the estimate before the step.
        let fj = (self.fj)(&self.x);
        shape(&fj, self.n, self.n, "the Jacobian of f must be n x n")?;
        let x = (self.f)(&self.x);
        vector(&x.data, self.n, "f must return n finite values")?;
        let mut p = add(&mul(&mul(&fj, &self.P.data), &transpose(&fj)), &self.Q.data);
        symmetrise(&mut p);
        linalg::finite(&x.data, &p)?;
        self.x = x;
        self.P.data = p;
        self.P.n = self.n;
        Ok(())
    }

    /// Update step with measurement.
    pub fn update(&mut self, z: &StateVector) -> Result<(), KalmanError> {
        self.check()?;
        vector(&z.data, self.m, "z must have m values")?;
        let hj = (self.hj)(&self.x);
        shape(&hj, self.m, self.n, "the Jacobian of h must be m x n")?;
        let hx = (self.h)(&self.x);
        vector(&hx.data, self.m, "h must return m finite values")?;
        let innovation: Vec<f64> = z.data.iter().zip(&hx.data).map(|(z, h)| z - h).collect();
        let (x, p) = linalg::correct(&self.x.data, &self.P.data, &hj, &self.R.data, &innovation)?;
        self.x.data = x;
        self.P.data = p;
        self.P.n = self.n;
        Ok(())
    }

    /// Full EKF step. An error in either part leaves the filter unchanged.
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
            ekf.step(&z).unwrap();
        }
        assert!(
            (ekf.x.data[1] - 1.0).abs() < 1.0,
            "velocity est: {}",
            ekf.x.data[1]
        );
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
            ekf.step(&z).unwrap();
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
        ekf.predict().unwrap();
        assert!(ekf.P.data[0][0] > p0);
    }

    #[test]
    fn test_ekf_update_reduces_uncertainty() {
        let mut ekf = ExtendedKalmanFilter::new(2, 1, linear_f, linear_h, linear_fj, linear_hj);
        ekf.R = CovarianceMatrix::from_elem(1, 0.01);
        ekf.P = CovarianceMatrix::from_elem(2, 10.0);
        let p_before = ekf.P.data[0][0];
        let z = StateVector::from_vec(vec![1.0]);
        ekf.update(&z).unwrap();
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
            ekf.step(&z).unwrap();
        }
        assert!(
            (ekf.x.data[1] - true_vel).abs() < 1.0,
            "vel est: {}",
            ekf.x.data[1]
        );
    }
}
