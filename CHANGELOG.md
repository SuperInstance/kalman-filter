# Changelog

## 0.2.0

Breaking: `predict`, `update`, `step` and `generate_sigma_points` return `Result<_, KalmanError>`.

- The extended filter linearised after moving the state; it now linearises before.
- A small or zero-leading-pivot innovation covariance was silently mis-inverted; it is now solved
  correctly, and a singular one is an error.
- The unscented filter replaced a bad covariance with a tiny value; it now reports it.
- The covariance update uses the Joseph form and stays symmetric.
- `UnscentedKalmanFilter` is exported at the root.
