//! Small dense matrix routines shared by the filters.

use crate::KalmanError;

pub(crate) type Matrix = Vec<Vec<f64>>;

/// Largest state or measurement dimension a filter accepts.
pub(crate) const MAX_DIM: usize = 1000;

/// `a` has `rows` rows of `cols` finite values.
pub(crate) fn shape(
    a: &[Vec<f64>],
    rows: usize,
    cols: usize,
    what: &'static str,
) -> Result<(), KalmanError> {
    let ok = a.len() == rows
        && a.iter()
            .all(|r| r.len() == cols && r.iter().all(|x| x.is_finite()));
    ok.then_some(()).ok_or(KalmanError::Invalid(what))
}

pub(crate) fn vector(v: &[f64], len: usize, what: &'static str) -> Result<(), KalmanError> {
    let ok = v.len() == len && v.iter().all(|x| x.is_finite());
    ok.then_some(()).ok_or(KalmanError::Invalid(what))
}

pub(crate) fn mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Matrix {
    let cols = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..cols)
                .map(|j| row.iter().zip(b).map(|(x, br)| x * br[j]).sum())
                .collect()
        })
        .collect()
}

pub(crate) fn transpose(a: &[Vec<f64>]) -> Matrix {
    let cols = a.first().map_or(0, Vec::len);
    (0..cols)
        .map(|j| a.iter().map(|r| r[j]).collect())
        .collect()
}

pub(crate) fn add(a: &[Vec<f64>], b: &[Vec<f64>]) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + y).collect())
        .collect()
}

pub(crate) fn symmetrise(p: &mut Matrix) {
    for i in 0..p.len() {
        for j in 0..i {
            let v = 0.5 * p[i][j] + 0.5 * p[j][i];
            p[i][j] = v;
            p[j][i] = v;
        }
    }
}

/// Lower triangular L with L L^T = a, for symmetric `a`.
/// With `semi`, zero pivots are allowed; without it `a` must be positive definite.
pub(crate) fn cholesky(a: &[Vec<f64>], semi: bool) -> Result<Matrix, KalmanError> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for j in 0..n {
        let done: f64 = l[j][..j].iter().map(|x| x * x).sum();
        let pivot = a[j][j] - done;
        // What rounding alone can leave of a pivot that is exactly zero.
        let noise = 16.0 * n as f64 * f64::EPSILON * a[j][j].abs();
        if pivot > noise {
            l[j][j] = pivot.sqrt();
        } else if !semi || pivot < -1e-9 * a[j][j].abs() {
            return Err(KalmanError::NotPositive);
        }
        for i in j + 1..n {
            let rest = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if l[j][j] > 0.0 {
                l[i][j] = rest / l[j][j];
            } else if rest.abs() > 1e-6 * (a[i][i].abs() * a[j][j].abs()).sqrt() {
                return Err(KalmanError::NotPositive);
            }
        }
    }
    Ok(l)
}

/// The gain K = C S^-1 for a symmetric positive definite S (C is n x m).
pub(crate) fn gain(c: &[Vec<f64>], s: &[Vec<f64>]) -> Result<Matrix, KalmanError> {
    let l = cholesky(s, false).map_err(|_| KalmanError::Singular)?;
    let m = s.len();
    Ok(c.iter()
        .map(|row| {
            let mut x = row.clone();
            for i in 0..m {
                for k in 0..i {
                    x[i] -= l[i][k] * x[k];
                }
                x[i] /= l[i][i];
            }
            for i in (0..m).rev() {
                for k in i + 1..m {
                    x[i] -= l[k][i] * x[k];
                }
                x[i] /= l[i][i];
            }
            x
        })
        .collect())
}

/// Every value finite, or the step is refused.
pub(crate) fn finite(x: &[f64], p: &[Vec<f64>]) -> Result<(), KalmanError> {
    let ok = x.iter().chain(p.iter().flatten()).all(|v| v.is_finite());
    ok.then_some(())
        .ok_or(KalmanError::Invalid("the result is not finite"))
}

/// Measurement update in Joseph form, shared by the linear and extended filters:
/// P = (I - K H) P (I - K H)^T + K R K^T.
pub(crate) fn correct(
    x: &[f64],
    p: &[Vec<f64>],
    h: &[Vec<f64>],
    r: &[Vec<f64>],
    innovation: &[f64],
) -> Result<(Vec<f64>, Matrix), KalmanError> {
    let pht = mul(p, &transpose(h));
    let s = add(&mul(h, &pht), r);
    let k = gain(&pht, &s)?;
    let x: Vec<f64> = x
        .iter()
        .zip(&k)
        .map(|(x, row)| x + row.iter().zip(innovation).map(|(k, y)| k * y).sum::<f64>())
        .collect();
    let mut ikh = mul(&k, h);
    for (i, row) in ikh.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = f64::from(u8::from(i == j)) - *v;
        }
    }
    let mut new_p = add(
        &mul(&mul(&ikh, p), &transpose(&ikh)),
        &mul(&mul(&k, r), &transpose(&k)),
    );
    symmetrise(&mut new_p);
    finite(&x, &new_p)?;
    Ok((x, new_p))
}
