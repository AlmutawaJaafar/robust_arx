"""
student_t_em.py
===============
Student-t recursive EM for ARX identification.

Implements the baseline from:
  Chen, Zhao & Liu (2020) "Robust identification of linear systems
  with Student's t-distribution using recursive EM algorithm"
  Journal of the Franklin Institute.

The idea: model the noise as Student-t with unknown degrees of freedom
and scale, then use EM where the E-step computes posterior weights for
each sample and the M-step updates the ARX parameters via weighted
least squares.

This is a batch (non-recursive) implementation for fair comparison
with the other methods in the paper.

Usage:
    from student_t_em import student_t_em_arx
    theta = student_t_em_arx(Phi, Y)

    # Or run standalone comparison:
    python3 student_t_em.py
"""

import numpy as np
from scipy.special import digamma, gammaln


def student_t_em_arx(Phi, Y, df_init=5.0, max_iter=100, tol=1e-6,
                     verbose=False):
    """
    ARX identification assuming Student-t innovation noise via EM.

    Model: Y = Phi @ theta + e, where e_t ~ Student-t(nu, 0, sigma^2)

    The Student-t is represented as a scale mixture of Gaussians:
        e_t | w_t ~ N(0, sigma^2 / w_t)
        w_t ~ Gamma(nu/2, nu/2)

    E-step: compute posterior E[w_t | e_t, nu, sigma^2]
    M-step: weighted least squares for theta, update sigma^2 and nu

    Parameters
    ----------
    Phi : ndarray, shape (n, d)
        Regressor matrix
    Y : ndarray, shape (n,)
        Output vector
    df_init : float
        Initial degrees of freedom (nu)
    max_iter : int
        Maximum EM iterations
    tol : float
        Convergence tolerance on parameter change
    verbose : bool

    Returns
    -------
    theta : ndarray, shape (d,)
        Estimated parameter vector
    """
    n, d = Phi.shape

    # Initialize via OLS
    theta = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    r = Y - Phi @ theta
    sigma2 = np.var(r)
    if sigma2 < 1e-12:
        sigma2 = 1e-6
    nu = float(df_init)

    for it in range(max_iter):
        theta_old = theta.copy()

        # --- E-step ---
        # Posterior expectation of the precision weights w_t
        # w_t | data ~ GIG or equivalently:
        # E[w_t | r_t, nu, sigma2] = (nu + 1) / (nu + r_t^2 / sigma2)
        r = Y - Phi @ theta
        w = (nu + 1.0) / (nu + r**2 / sigma2)

        # --- M-step ---
        # 1. Update theta via weighted least squares
        W = np.sqrt(w)
        Phi_w = Phi * W[:, None]
        Y_w = Y * W
        try:
            theta = np.linalg.lstsq(Phi_w, Y_w, rcond=None)[0]
        except np.linalg.LinAlgError:
            break

        # 2. Update sigma^2
        r = Y - Phi @ theta
        sigma2 = np.sum(w * r**2) / n
        if sigma2 < 1e-12:
            sigma2 = 1e-6

        # 3. Update nu (degrees of freedom) via fixed-point iteration
        # The ML equation for nu is:
        #   -digamma(nu/2) + log(nu/2) + 1 + (1/n)*sum(log(w_t) - w_t)
        #     + digamma((nu+1)/2) - log((nu+1)/2) = 0
        # We solve via simple fixed-point / bisection
        nu = _update_nu(w, nu)

        # Check convergence
        delta = np.linalg.norm(theta - theta_old) / (1 + np.linalg.norm(theta_old))
        if verbose:
            print(f"  EM iter {it}: delta={delta:.2e}, nu={nu:.2f}, "
                  f"sigma={np.sqrt(sigma2):.4f}")
        if delta < tol:
            break

    return theta


def _update_nu(w, nu_old, max_iter_nu=20):
    """
    Update degrees of freedom nu via bisection on the ML equation.

    The score equation for nu is:
      f(nu) = -psi(nu/2) + log(nu/2) + 1
              + (1/n)*sum(log(w_t) - w_t)
              + psi((nu+1)/2) - log((nu+1)/2) = 0

    where psi = digamma function.
    """
    n = len(w)
    # Sufficient statistics from E-step
    sum_log_w = np.sum(np.log(np.maximum(w, 1e-30)))
    sum_w = np.sum(w)
    c = 1.0 + (sum_log_w - sum_w) / n

    def f(nu):
        return (-digamma(nu / 2.0) + np.log(nu / 2.0)
                + c
                + digamma((nu + 1.0) / 2.0) - np.log((nu + 1.0) / 2.0))

    # Bisection in [0.1, 200]
    lo, hi = 0.1, 200.0
    f_lo = f(lo)
    f_hi = f(hi)

    # If f doesn't change sign, clamp to boundary
    if f_lo * f_hi > 0:
        return lo if abs(f_lo) < abs(f_hi) else hi

    for _ in range(max_iter_nu):
        mid = (lo + hi) / 2.0
        f_mid = f(mid)
        if abs(f_mid) < 1e-8 or (hi - lo) < 1e-6:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid

    return (lo + hi) / 2.0


def student_t_em_vb_arx(Phi, Y, df_init=5.0, max_iter=100, tol=1e-6,
                         verbose=False):
    """
    Variational Bayes version with conjugate priors on theta and sigma^2.

    This is closer to Dahlin et al. (2012) and provides slightly more
    regularization than pure ML-EM, which helps with outliers.

    Parameters are same as student_t_em_arx.
    """
    n, d = Phi.shape

    # Initialize
    theta = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    r = Y - Phi @ theta
    sigma2 = np.var(r)
    if sigma2 < 1e-12:
        sigma2 = 1e-6
    nu = float(df_init)

    # Prior hyperparameters (weakly informative)
    alpha0 = 1e-3  # prior precision scale for theta
    a0 = 1e-3      # shape for inverse-gamma on sigma^2
    b0 = 1e-3      # rate for inverse-gamma on sigma^2

    for it in range(max_iter):
        theta_old = theta.copy()

        # E-step: posterior weights
        r = Y - Phi @ theta
        w = (nu + 1.0) / (nu + r**2 / sigma2)

        # M-step with prior regularization
        # theta: weighted least squares with ridge
        W_diag = w
        PhiTWPhi = Phi.T @ (Phi * W_diag[:, None]) + alpha0 * np.eye(d)
        PhiTWY = Phi.T @ (Y * W_diag)
        try:
            theta = np.linalg.solve(PhiTWPhi, PhiTWY)
        except np.linalg.LinAlgError:
            break

        # sigma^2 update with prior
        r = Y - Phi @ theta
        sigma2 = (2 * b0 + np.sum(w * r**2)) / (2 * a0 + n)
        if sigma2 < 1e-12:
            sigma2 = 1e-6

        # nu update
        nu = _update_nu(w, nu)

        delta = np.linalg.norm(theta - theta_old) / (1 + np.linalg.norm(theta_old))
        if verbose:
            print(f"  VB iter {it}: delta={delta:.2e}, nu={nu:.2f}")
        if delta < tol:
            break

    return theta


# =====================================================================
# Standalone comparison
# =====================================================================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from data_generation import (generate_arx_data, build_regressor,
                                 inject_outliers)
    from baseline_methods import ols, lad, huber_irls, huber_lasso
    from proposed_method import robust_arx_I, robust_arx_II

    print("=" * 70)
    print("Student-t EM vs all methods — comparison on ARX(2,2)")
    print("=" * 70)

    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    theta_true = np.concatenate([a_true, b_true])
    n = 500
    n_reps = 20
    fracs = [0.0, 0.02, 0.05, 0.10]

    np.set_printoptions(precision=4, suppress=True)

    print(f"\nn={n}, n_reps={n_reps}, Gaussian noise sigma=0.1")
    print(f"{'Method':15s}", end='')
    for f in fracs:
        print(f" | frac={f:.2f}", end='')
    print()

    all_methods = ['OLS', 'LAD', 'Huber-IRLS', 'Huber-Lasso',
                   'Alg I', 'Alg II', 'Student-t EM', 'Student-t VB']

    results = {m: {f: [] for f in fracs} for m in all_methods}

    for rep in range(n_reps):
        for frac in fracs:
            seed = rep * 100 + int(frac * 1000)
            y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                        noise_type='gaussian', sigma=0.1,
                                        seed=seed)
            if frac > 0:
                y, u, _ = inject_outliers(y, u, outlier_frac=frac,
                                          seed=seed + 50000)

            Phi, Y = build_regressor(y, u, p=2, q=2)

            thetas = {
                'OLS':         ols(Phi, Y),
                'LAD':         lad(Phi, Y),
                'Huber-IRLS':  huber_irls(Phi, Y),
                'Huber-Lasso': huber_lasso(Phi, Y),
                'Alg I':       robust_arx_I(Phi, Y),
                'Alg II':      robust_arx_II(Phi, Y, y_full=y, u_full=u,
                                             p=2, q=2,
                                             epsilon=max(frac, 0.05)),
                'Student-t EM': student_t_em_arx(Phi, Y),
                'Student-t VB': student_t_em_vb_arx(Phi, Y),
            }

            for name, th in thetas.items():
                err = float(np.linalg.norm(th - theta_true))
                results[name][frac].append(err)

    # Print results table
    for m in all_methods:
        print(f"  {m:15s}", end='')
        for f in fracs:
            mean_err = np.mean(results[m][f])
            print(f" | {mean_err:.4f}", end='')
        print()

    print("\nDone.")
