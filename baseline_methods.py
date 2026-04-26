"""
baseline_methods.py
===================
Baseline estimators for ARX identification against which we compare
our proposed robust method.

Implemented baselines:
- OLS (ordinary least squares): non-robust reference
- IRLS-Huber: classical robust regression with Huber loss
- LAD (least absolute deviation / L1 regression)
- Lasso (L1-penalized OLS): sparse but not outlier-robust
- Huber-Lasso: L1-penalized Huber regression (closest to our approach
  but without thresholding and without outlier weighting)

Author: Research code for robust ARX identification
"""

import numpy as np
from scipy.optimize import minimize
from scipy import linalg


def ols(Phi, Y):
    """Ordinary least squares."""
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return theta


def lad(Phi, Y, max_iter=200, tol=1e-6):
    """
    Least absolute deviation (L1 regression) via iteratively reweighted
    least squares.

    Minimizes sum_i |y_i - phi_i^T theta|.
    """
    n, d = Phi.shape
    theta = ols(Phi, Y)
    eps = 1e-6
    for it in range(max_iter):
        r = Y - Phi @ theta
        w = 1.0 / np.maximum(np.abs(r), eps)
        W = np.sqrt(w)
        A = Phi * W[:, None]
        b = Y * W
        theta_new, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.linalg.norm(theta_new - theta) < tol * (1 + np.linalg.norm(theta)):
            theta = theta_new
            break
        theta = theta_new
    return theta


def huber_irls(Phi, Y, k=1.345, max_iter=200, tol=1e-6):
    """
    Huber M-estimator via iteratively reweighted least squares.

    Huber weight:  w(r) = 1 if |r| <= k*s, else k*s/|r|
    where s is a robust scale estimate (MAD / 0.6745).

    Parameters
    ----------
    k : float
        Huber threshold (1.345 gives 95% efficiency at Gaussian)
    """
    n, d = Phi.shape
    theta = ols(Phi, Y)
    for it in range(max_iter):
        r = Y - Phi @ theta
        s = np.median(np.abs(r - np.median(r))) / 0.6745
        if s < 1e-10:
            s = 1e-10
        w = np.where(np.abs(r) <= k * s, 1.0, k * s / np.maximum(np.abs(r), 1e-12))
        W = np.sqrt(w)
        A = Phi * W[:, None]
        b = Y * W
        theta_new, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.linalg.norm(theta_new - theta) < tol * (1 + np.linalg.norm(theta)):
            theta = theta_new
            break
        theta = theta_new
    return theta


def lasso(Phi, Y, lam, max_iter=500, tol=1e-6):
    """
    Lasso (L1-penalized OLS) via coordinate descent.

    Minimizes (1/2n) ||Y - Phi theta||^2 + lam ||theta||_1
    """
    n, d = Phi.shape
    # Precompute column norms
    col_sq = np.sum(Phi ** 2, axis=0) / n
    col_sq = np.maximum(col_sq, 1e-12)

    theta = np.zeros(d)
    r = Y.copy()
    for it in range(max_iter):
        theta_old = theta.copy()
        for j in range(d):
            r_j = r + Phi[:, j] * theta[j]
            rho_j = np.dot(Phi[:, j], r_j) / n
            # Soft thresholding
            if rho_j > lam:
                theta[j] = (rho_j - lam) / col_sq[j]
            elif rho_j < -lam:
                theta[j] = (rho_j + lam) / col_sq[j]
            else:
                theta[j] = 0.0
            r = r_j - Phi[:, j] * theta[j]
        if np.linalg.norm(theta - theta_old) < tol * (1 + np.linalg.norm(theta_old)):
            break
    return theta


def _huber_gradient(theta, Phi, Y, tau, lam_s):
    """Smooth part gradient for Huber-Lasso (without L1 term)."""
    n = len(Y)
    r = Y - Phi @ theta
    # Huber derivative:  rho'(r) = r if |r|<=tau, else tau*sign(r)
    h = np.where(np.abs(r) <= tau, r, tau * np.sign(r))
    grad = -Phi.T @ h / n
    return grad


def huber_lasso(Phi, Y, tau=None, lam_s=None, max_iter=500, tol=1e-6, verbose=False):
    """
    L1-penalized Huber regression via proximal gradient (ISTA-like).

    Minimizes (1/n) sum_i H_tau(y_i - phi_i^T theta) + lam_s ||theta||_1
    where H_tau is Huber loss with parameter tau.

    Parameters
    ----------
    tau : float, optional
        Huber parameter. If None, set adaptively to 1.345 * MAD.
    lam_s : float, optional
        L1 penalty. If None, set to sqrt(log(d)/n) * sigma_hat.
    """
    n, d = Phi.shape
    theta = ols(Phi, Y)

    if tau is None:
        r0 = Y - Phi @ theta
        s = np.median(np.abs(r0 - np.median(r0))) / 0.6745
        tau = 1.345 * max(s, 1e-6)

    if lam_s is None:
        r0 = Y - Phi @ theta
        s = np.median(np.abs(r0 - np.median(r0))) / 0.6745
        lam_s = s * np.sqrt(np.log(max(d, 2)) / n)

    # Lipschitz constant for gradient of smooth part
    L = np.linalg.eigvalsh(Phi.T @ Phi / n).max() + 1e-8
    step = 1.0 / L

    for it in range(max_iter):
        g = _huber_gradient(theta, Phi, Y, tau, lam_s)
        z = theta - step * g
        # Soft thresholding for L1
        theta_new = np.sign(z) * np.maximum(np.abs(z) - step * lam_s, 0.0)
        if np.linalg.norm(theta_new - theta) < tol * (1 + np.linalg.norm(theta)):
            theta = theta_new
            if verbose:
                print(f"  huber_lasso converged at iter {it}")
            break
        theta = theta_new
    return theta


if __name__ == '__main__':
    from data_generation import (generate_arx_data, build_regressor,
                                   inject_outliers)

    print("=" * 60)
    print("Self-test: baseline_methods.py")
    print("=" * 60)

    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    theta_true = np.concatenate([a_true, b_true])

    np.set_printoptions(precision=4, suppress=True)

    for scenario in ['clean', 'outliers', 'heavy_tailed', 'both']:
        print(f"\n--- Scenario: {scenario} ---")
        if scenario == 'clean':
            y, u, _ = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                          noise_type='gaussian', sigma=0.1, seed=42)
        elif scenario == 'outliers':
            y, u, _ = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                          noise_type='gaussian', sigma=0.1, seed=42)
            y, u, _ = inject_outliers(y, u, outlier_frac=0.05, seed=1)
        elif scenario == 'heavy_tailed':
            y, u, _ = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                          noise_type='student_t', df=3.0,
                                          sigma=0.1, seed=42)
        else:  # both
            y, u, _ = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                          noise_type='student_t', df=3.0,
                                          sigma=0.1, seed=42)
            y, u, _ = inject_outliers(y, u, outlier_frac=0.05, seed=1)

        Phi, Y = build_regressor(y, u, p=2, q=2)
        methods = {
            'OLS': ols(Phi, Y),
            'LAD': lad(Phi, Y),
            'Huber-IRLS': huber_irls(Phi, Y),
            'Lasso': lasso(Phi, Y, lam=0.01),
            'Huber-Lasso': huber_lasso(Phi, Y),
        }
        for name, th in methods.items():
            err = np.linalg.norm(th - theta_true)
            print(f"  {name:12s} err={err:.4f}  theta={th}")

    print("\nSelf-test completed.")
