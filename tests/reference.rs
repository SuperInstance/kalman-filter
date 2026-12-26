//! The filters against a dense textbook implementation on random linear systems.
use robo_kalman_filter::*;

type M = Vec<Vec<f64>>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    fn matrix(&mut self, r: usize, c: usize) -> M {
        (0..r)
            .map(|_| (0..c).map(|_| self.next()).collect())
            .collect()
    }
    fn spd(&mut self, n: usize) -> M {
        let a = self.matrix(n, n);
        let mut s = mul(&a, &t(&a));
        for (i, row) in s.iter_mut().enumerate() {
            row[i] += 0.3;
        }
        s
    }
}

fn mul(a: &M, b: &M) -> M {
    a.iter()
        .map(|r| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| r[k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}
fn t(a: &M) -> M {
    (0..a[0].len())
        .map(|j| a.iter().map(|r| r[j]).collect())
        .collect()
}
fn add(a: &M, b: &M, sign: f64) -> M {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + sign * y).collect())
        .collect()
}
/// Gauss-Jordan with row pivoting.
fn inverse(a: &M) -> M {
    let n = a.len();
    let mut m: M = a.clone();
    for (i, row) in m.iter_mut().enumerate() {
        row.extend((0..n).map(|j| f64::from(u8::from(i == j))));
    }
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap();
        m.swap(c, p);
        let d = m[c][c];
        m[c].iter_mut().for_each(|x| *x /= d);
        let pivot = m[c].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != c {
                let f = row[c];
                row.iter_mut().zip(&pivot).for_each(|(x, y)| *x -= f * y);
            }
        }
    }
    m.iter().map(|r| r[n..].to_vec()).collect()
}

fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= tol * (1.0 + b.abs()))
}

// Function pointers cannot capture, so the nonlinear filters read these.
thread_local! {
    static F: std::cell::RefCell<M> = const { std::cell::RefCell::new(Vec::new()) };
    static H: std::cell::RefCell<M> = const { std::cell::RefCell::new(Vec::new()) };
}
fn apply(m: &M, x: &StateVector) -> StateVector {
    StateVector::from_vec(
        m.iter()
            .map(|r| r.iter().zip(&x.data).map(|(a, b)| a * b).sum())
            .collect(),
    )
}
fn f(x: &StateVector) -> StateVector {
    F.with_borrow(|m| apply(m, x))
}
fn h(x: &StateVector) -> StateVector {
    H.with_borrow(|m| apply(m, x))
}
fn fj(_: &StateVector) -> M {
    F.with_borrow(Clone::clone)
}
fn hj(_: &StateVector) -> M {
    H.with_borrow(Clone::clone)
}

#[test]
fn all_three_filters_match_the_textbook_equations() {
    let mut rng = Rng(11);
    for case in 0..300 {
        let (n, m) = (1 + case % 4, 1 + case % 3);
        let (fm, hm, q, r) = (rng.matrix(n, n), rng.matrix(m, n), rng.spd(n), rng.spd(m));
        F.set(fm.clone());
        H.set(hm.clone());
        let mut kf = KalmanFilter::new(n, m);
        let mut ekf = ExtendedKalmanFilter::new(n, m, f, h, fj, hj);
        let mut ukf = UnscentedKalmanFilter::new(n, m, f, h);
        kf.F.data = fm.clone();
        kf.H = hm.clone();
        kf.Q.data = q.clone();
        kf.R.data = r.clone();
        ekf.Q.data = q.clone();
        ekf.R.data = r.clone();
        ukf.Q.data = q.clone();
        ukf.R.data = r.clone();
        let mut x: M = vec![vec![0.0]; n];
        let mut p: M = kf.P.data.clone();
        for _ in 0..4 {
            let z = rng.matrix(m, 1);
            x = mul(&fm, &x);
            p = add(&mul(&mul(&fm, &p), &t(&fm)), &q, 1.0);
            let s = add(&mul(&mul(&hm, &p), &t(&hm)), &r, 1.0);
            let k = mul(&mul(&p, &t(&hm)), &inverse(&s));
            x = add(&x, &mul(&k, &add(&z, &mul(&hm, &x), -1.0)), 1.0);
            p = add(&p, &mul(&mul(&k, &hm), &p), -1.0);

            let z = StateVector::from_vec(z.concat());
            kf.step(&z).unwrap();
            ekf.step(&z).unwrap();
            ukf.step(&z).unwrap();
            for (name, got_x, got_p, tol) in [
                ("kf", &kf.x, &kf.P, 1e-8),
                ("ekf", &ekf.x, &ekf.P, 1e-8),
                ("ukf", &ukf.x, &ukf.P, 1e-5),
            ] {
                assert!(
                    close(&got_x.data, &x.concat(), tol),
                    "{name} x, case {case}"
                );
                assert!(
                    close(&got_p.data.concat(), &p.concat(), tol),
                    "{name} P, case {case}"
                );
                assert!(got_p.is_symmetric(0.0), "{name} symmetry");
            }
        }
    }
}

#[test]
fn small_covariances_and_zero_pivots_are_not_mistaken_for_singular() {
    let mut kf = KalmanFilter::new(1, 1);
    kf.H = vec![vec![1.0]];
    kf.P.data = vec![vec![1e-13]];
    kf.R.data = vec![vec![1e-13]];
    kf.update(&StateVector::from_vec(vec![1.0])).unwrap();
    assert!((kf.x.data[0] - 0.5).abs() < 1e-12);
}

#[test]
fn ekf_linearises_before_the_step() {
    fn square(x: &StateVector) -> StateVector {
        StateVector::from_vec(vec![x.data[0] * x.data[0]])
    }
    fn slope(x: &StateVector) -> M {
        vec![vec![2.0 * x.data[0]]]
    }
    let mut ekf = ExtendedKalmanFilter::new(1, 1, square, square, slope, slope);
    ekf.x.data = vec![2.0];
    ekf.Q.data = vec![vec![0.0]];
    ekf.predict().unwrap();
    assert_eq!(ekf.P.data[0][0], 16.0);
}

#[test]
fn singular_and_impossible_input_is_an_error_and_changes_nothing() {
    let mut kf = KalmanFilter::new(2, 2);
    kf.H = vec![vec![1.0, 0.0], vec![1.0, 0.0]];
    kf.R.data = vec![vec![0.0; 2]; 2];
    let z = StateVector::from_vec(vec![1.0, 1.0]);
    assert_eq!(kf.update(&z), Err(KalmanError::Singular));
    assert_eq!(kf.step(&z), Err(KalmanError::Singular));
    assert_eq!((kf.x.data.clone(), kf.P.data[0][0]), (vec![0.0, 0.0], 1.0));
    assert!(kf
        .update(&StateVector::from_vec(vec![f64::NAN, 0.0]))
        .is_err());
    assert!(kf.update(&StateVector::from_vec(vec![0.0])).is_err());
    kf.H.pop();
    assert!(kf.predict().is_err());

    fn same(x: &StateVector) -> StateVector {
        x.clone()
    }
    let mut ukf = UnscentedKalmanFilter::new(2, 2, same, same);
    ukf.P = CovarianceMatrix::from_vec(2, vec![1.0, 2.0, 2.0, 1.0]);
    assert_eq!(ukf.predict(), Err(KalmanError::NotPositive));
    // A state known exactly is allowed.
    ukf.P = CovarianceMatrix::from_vec(2, vec![0.0, 0.0, 0.0, 1.0]);
    ukf.step(&StateVector::from_vec(vec![1.0, 1.0])).unwrap();
    assert!(CovarianceMatrix::from_vec(3, vec![1.0]).trace().is_nan());
}
