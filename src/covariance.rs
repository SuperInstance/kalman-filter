//! Covariance matrix representation and operations.

use crate::state::StateVector;

/// Square matrix for covariance representation.
#[derive(Debug, Clone)]
pub struct CovarianceMatrix {
    pub data: Vec<Vec<f64>>,
    pub n: usize,
}

impl CovarianceMatrix {
    /// Create an identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut data = vec![vec![0.0; n]; n];
        for i in 0..n {
            data[i][i] = 1.0;
        }
        Self { data, n }
    }

    /// Create from row-major data.
    pub fn from_vec(n: usize, vals: Vec<f64>) -> Self {
        let mut data = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                data[i][j] = vals[i * n + j];
            }
        }
        Self { data, n }
    }

    /// Create with all elements equal to val.
    pub fn from_elem(n: usize, val: f64) -> Self {
        let mut data = vec![vec![val; n]; n];
        // Make it a proper covariance by setting diagonal to val and off-diagonal smaller
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    data[i][j] = val;
                } else {
                    data[i][j] = 0.0;
                }
            }
        }
        Self { data, n }
    }

    /// Multiply by a state vector: M * x
    pub fn mul_state(&self, x: &StateVector) -> StateVector {
        let mut result = vec![0.0; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                result[i] += self.data[i][j] * x.data[j];
            }
        }
        StateVector::from_vec(result)
    }

    /// Matrix multiply with another covariance matrix.
    pub fn mul_cov(&self, other: &CovarianceMatrix) -> CovarianceMatrix {
        let mut result = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                for k in 0..self.n {
                    result[i][j] += self.data[i][k] * other.data[k][j];
                }
            }
        }
        CovarianceMatrix { data: result, n: self.n }
    }

    /// Multiply with a general matrix (may have different dimensions).
    pub fn mul_matrix(&self, other: &Vec<Vec<f64>>) -> CovarianceMatrix {
        let rows = other.len();
        let cols = if other.is_empty() { 0 } else { other[0].len() };
        let inner = if self.data.is_empty() { 0 } else { self.data[0].len() };
        let mut result = vec![vec![0.0; cols]; self.n];
        for i in 0..self.n {
            for j in 0..cols {
                for k in 0..inner.min(rows) {
                    result[i][j] += self.data[i][k] * other[k][j];
                }
            }
        }
        CovarianceMatrix { data: result, n: self.n }
    }

    /// Transpose.
    pub fn transpose(&self) -> CovarianceMatrix {
        let mut result = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                result[j][i] = self.data[i][j];
            }
        }
        CovarianceMatrix { data: result, n: self.n }
    }

    /// Element-wise addition.
    pub fn add(&self, other: &CovarianceMatrix) -> CovarianceMatrix {
        let mut result = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                result[i][j] = self.data[i][j] + other.data[i][j];
            }
        }
        CovarianceMatrix { data: result, n: self.n }
    }

    /// Trace of the matrix.
    pub fn trace(&self) -> f64 {
        (0..self.n).map(|i| self.data[i][i]).sum()
    }

    /// Check if symmetric.
    pub fn is_symmetric(&self, tol: f64) -> bool {
        for i in 0..self.n {
            for j in 0..i {
                if (self.data[i][j] - self.data[j][i]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity() {
        let m = CovarianceMatrix::identity(3);
        for i in 0..3 {
            assert!((m.data[i][i] - 1.0).abs() < 1e-9);
            for j in 0..3 {
                if i != j {
                    assert!(m.data[i][j].abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn test_mul_state() {
        let m = CovarianceMatrix::from_vec(2, vec![2.0, 0.0, 0.0, 3.0]);
        let x = StateVector::from_vec(vec![1.0, 1.0]);
        let r = m.mul_state(&x);
        assert!((r.data[0] - 2.0).abs() < 1e-9);
        assert!((r.data[1] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_transpose() {
        let m = CovarianceMatrix::from_vec(2, vec![1.0, 2.0, 3.0, 4.0]);
        let t = m.transpose();
        assert!((t.data[0][1] - 3.0).abs() < 1e-9);
        assert!((t.data[1][0] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_trace() {
        let m = CovarianceMatrix::from_vec(2, vec![1.0, 2.0, 3.0, 4.0]);
        assert!((m.trace() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_symmetry() {
        let m = CovarianceMatrix::from_vec(2, vec![1.0, 2.0, 2.0, 1.0]);
        assert!(m.is_symmetric(1e-9));
        let m2 = CovarianceMatrix::from_vec(2, vec![1.0, 3.0, 2.0, 1.0]);
        assert!(!m2.is_symmetric(1e-9));
    }
}
