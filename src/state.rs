//! State vector representation.

/// A column vector for state estimation.
#[derive(Debug, Clone)]
pub struct StateVector {
    pub data: Vec<f64>,
}

impl StateVector {
    /// Create a zero vector of given dimension.
    pub fn zeros(n: usize) -> Self {
        Self { data: vec![0.0; n] }
    }

    /// Create from a Vec.
    pub fn from_vec(data: Vec<f64>) -> Self {
        Self { data }
    }

    /// Dimension of the vector.
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    /// Euclidean norm.
    pub fn norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Dot product. NaN if the dimensions differ.
    pub fn dot(&self, other: &StateVector) -> f64 {
        if self.dim() != other.dim() {
            return f64::NAN;
        }
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Element-wise addition.
    pub fn add(&self, other: &StateVector) -> StateVector {
        if self.dim() != other.dim() {
            return StateVector::from_vec(vec![f64::NAN; self.dim().max(other.dim())]);
        }
        StateVector::from_vec(
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a + b)
                .collect(),
        )
    }

    /// Element-wise subtraction.
    pub fn sub(&self, other: &StateVector) -> StateVector {
        if self.dim() != other.dim() {
            return StateVector::from_vec(vec![f64::NAN; self.dim().max(other.dim())]);
        }
        StateVector::from_vec(
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a - b)
                .collect(),
        )
    }

    /// Scale by a scalar.
    pub fn scale(&self, s: f64) -> StateVector {
        StateVector::from_vec(self.data.iter().map(|x| x * s).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let v = StateVector::zeros(3);
        assert_eq!(v.dim(), 3);
        assert!(v.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_norm() {
        let v = StateVector::from_vec(vec![3.0, 4.0]);
        assert!((v.norm() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_dot() {
        let a = StateVector::from_vec(vec![1.0, 2.0, 3.0]);
        let b = StateVector::from_vec(vec![4.0, 5.0, 6.0]);
        assert!((a.dot(&b) - 32.0).abs() < 1e-9);
    }

    #[test]
    fn test_add_sub() {
        let a = StateVector::from_vec(vec![1.0, 2.0]);
        let b = StateVector::from_vec(vec![3.0, 4.0]);
        let c = a.add(&b);
        assert!((c.data[0] - 4.0).abs() < 1e-9);
        assert!((c.data[1] - 6.0).abs() < 1e-9);
        let d = a.sub(&b);
        assert!((d.data[0] + 2.0).abs() < 1e-9);
        assert!((d.data[1] + 2.0).abs() < 1e-9);
    }
}
