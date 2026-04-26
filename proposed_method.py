"""
proposed_method.py (v3 - propagation-aware)
===========================================
Robust ARX identification with finite-kurtosis regressors and adversarial outliers.

KEY INSIGHT (the novelty for the paper):
  In ARX, an outlier at time t contaminates not only y_t but also
  the regressor rows phi_{t+1}, ..., phi_{t+p} that use y_t as lagged output.
  Effective fraction of contaminated regressor rows ~ (p+1) * (o/n).

ALGORITHMS:
  robust_arx_I      : thresholding + penalized Huber (heavy tail, no adv outliers)
  robust_arx_II     : iterative propagation-aware weighting
                      (optionally uses raw y,u,p,q to detect output outliers
                       and downweight ALL propagated regressor rows)
"""

import numpy as np


def threshold_rows(Phi, tau_row=None, q=0.99):
    row_norms = np.linalg.norm(Phi, axis=1)
    if tau_row is None:
        tau_row = np.quantile(row_norms, q)
    scale = np.minimum(1.0, tau_row / np.maximum(row_norms, 1e-12))
    return Phi * scale[:, None], scale


def _huber_grad(theta, Phi, Y, tau, weights=None):
    r = Y - Phi @ theta
    abs_r = np.abs(r)
    h = np.where(abs_r <= tau, r, tau * np.sign(r))
    n = len(Y)
    if weights is None:
        return -Phi.T @ h / n
    return -Phi.T @ (weights * h) / n


def penalized_huber_fista(Phi, Y, tau, lam_s, weights=None,
                           max_iter=2000, tol=1e-8, theta_init=None):
    n, d = Phi.shape
    theta = np.zeros(d) if theta_init is None else theta_init.copy()
    if weights is None:
        L = np.linalg.eigvalsh(Phi.T @ Phi / n).max() + 1e-8
    else:
        A = Phi * np.sqrt(np.maximum(weights, 0))[:, None]
        L = np.linalg.eigvalsh(A.T @ A / n).max() + 1e-8
    step = 1.0 / L
    theta_prev = theta.copy()
    z = theta.copy()
    t_k = 1.0
    for _ in range(max_iter):
        grad = _huber_grad(z, Phi, Y, tau, weights)
        v = z - step * grad
        theta_new = np.sign(v) * np.maximum(np.abs(v) - step * lam_s, 0.0)
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_k ** 2)) / 2.0
        z = theta_new + ((t_k - 1.0) / t_new) * (theta_new - theta_prev)
        if np.linalg.norm(theta_new - theta_prev) < tol * (1.0 + np.linalg.norm(theta_prev)):
            return theta_new
        theta_prev = theta_new
        t_k = t_new
    return theta_prev


def _lad_init(Phi, Y, max_iter=40, tol=1e-6):
    theta = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    for _ in range(max_iter):
        r = Y - Phi @ theta
        w = 1.0 / np.maximum(np.abs(r), 1e-6)
        W = np.sqrt(w)
        theta_new, *_ = np.linalg.lstsq(Phi * W[:, None], Y * W, rcond=None)
        if np.linalg.norm(theta_new - theta) < tol * (1 + np.linalg.norm(theta)):
            return theta_new
        theta = theta_new
    return theta


def robust_arx_I(Phi, Y, tau_h=None, lam_s=None, threshold_q=0.99,
                 verbose=False):
    n, d = Phi.shape
    Phi_t, _ = threshold_rows(Phi, q=threshold_q)
    th_init = _lad_init(Phi_t, Y, max_iter=10)
    r0 = Y - Phi_t @ th_init
    sigma_hat = max(np.median(np.abs(r0 - np.median(r0))) / 0.6745, 1e-6)
    if tau_h is None:
        tau_h = 1.345 * sigma_hat
    if lam_s is None:
        lam_s = 0.5 * sigma_hat * np.sqrt(np.log(max(d, 2)) / n)
    if verbose:
        print(f"  [Alg I] sigma_hat={sigma_hat:.4f} tau_h={tau_h:.4f} lam_s={lam_s:.4f}")
    return penalized_huber_fista(Phi_t, Y, tau_h, lam_s, theta_init=th_init)


def robust_arx_II(Phi, Y, y_full=None, u_full=None, p=None, q=None,
                   epsilon=0.1, n_outer=8, threshold_q=0.995,
                   tau_h_factor=1.345, lam_s_factor=0.3,
                   prop_threshold=3.0, prop_weight=0.05,
                   verbose=False):
    """
    Algorithm II (propagation-aware).

    If y_full,u_full,p,q provided: detect output outliers and downweight ALL
    propagated regressor rows (breaks the (p+1) propagation factor).

    Otherwise: falls back to residual-based weighting.
    """
    n, d = Phi.shape
    theta = _lad_init(Phi, Y)
    Phi_t, _ = threshold_rows(Phi, q=threshold_q)
    have_raw = all(v is not None for v in (y_full, u_full, p, q))

    for it in range(n_outer):
        r = Y - Phi_t @ theta
        sigma_hat = max(np.median(np.abs(r - np.median(r))) / 0.6745, 1e-6)

        if have_raw:
            start = max(p, q)
            z_abs = np.abs(r) / sigma_hat
            outlier_rows = np.where(z_abs > prop_threshold)[0]
            outlier_times = set(int(i + start) for i in outlier_rows)

            propagated = np.zeros(n, dtype=bool)
            for i in range(n):
                t = i + start
                if t in outlier_times:
                    propagated[i] = True
                    continue
                for k in range(1, p + 1):
                    if (t - k) in outlier_times:
                        propagated[i] = True
                        break

            weights = np.where(propagated, prop_weight, 1.0)
            if weights.sum() > 0:
                weights = weights * n / weights.sum()

            if verbose:
                print(f"  [Alg II-prop it {it}] sigma={sigma_hat:.4f} "
                      f"output_outliers={len(outlier_times)} "
                      f"propagated_rows={int(propagated.sum())}")
        else:
            c = 2.5
            z_abs = np.abs(r) / sigma_hat
            w_res = np.where(z_abs <= c, 1.0,
                              (c / np.maximum(z_abs, 1e-6)) ** 2)
            w = w_res / max(w_res.sum(), 1e-12)
            cap = 1.0 / (n * max(1.0 - epsilon, 1e-3))
            w = np.minimum(w, cap)
            w = w / max(w.sum(), 1e-12)
            weights = w * n
            if verbose:
                print(f"  [Alg II-res it {it}] sigma={sigma_hat:.4f} "
                      f"low_w={int((weights < 0.5).sum())}")

        tau_h = tau_h_factor * sigma_hat
        lam_s = lam_s_factor * sigma_hat * np.sqrt(np.log(max(d, 2)) / n)

        theta_new = penalized_huber_fista(Phi_t, Y, tau_h, lam_s,
                                            weights=weights, theta_init=theta)
        if np.linalg.norm(theta_new - theta) < 1e-7 * (1 + np.linalg.norm(theta)):
            theta = theta_new
            if verbose:
                print(f"  [Alg II] converged outer iter {it}")
            break
        theta = theta_new
    return theta


if __name__ == '__main__':
    from data_generation import (generate_arx_data, build_regressor,
                                   inject_outliers)
    from baseline_methods import ols, lad, huber_irls, huber_lasso

    print("=" * 70)
    print("Self-test: proposed_method.py (v3 propagation-aware)")
    print("=" * 70)

    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    theta_true = np.concatenate([a_true, b_true])
    p_true, q_true = len(a_true), len(b_true)
    np.set_printoptions(precision=4, suppress=True)

    scenarios = [
        ('clean',        dict(noise_type='gaussian',  sigma=0.1), 0.0),
        ('outliers_2',   dict(noise_type='gaussian',  sigma=0.1), 0.02),
        ('outliers_5',   dict(noise_type='gaussian',  sigma=0.1), 0.05),
        ('outliers_10',  dict(noise_type='gaussian',  sigma=0.1), 0.10),
        ('outliers_15',  dict(noise_type='gaussian',  sigma=0.1), 0.15),
        ('outliers_20',  dict(noise_type='gaussian',  sigma=0.1), 0.20),
        ('heavy_tailed', dict(noise_type='student_t', sigma=0.1, df=3.0), 0.0),
        ('ht+out_5',     dict(noise_type='student_t', sigma=0.1, df=3.0), 0.05),
        ('ht+out_10',    dict(noise_type='student_t', sigma=0.1, df=3.0), 0.10),
    ]

    for name, noise_kw, out_frac in scenarios:
        print(f"\n--- Scenario: {name} ---")
        errs = {meth: [] for meth in ['OLS', 'LAD', 'Huber-IRLS',
                                        'Huber-Lasso', 'Alg I',
                                        'Alg II (res)', 'Alg II (prop)']}
        for seed in range(10):
            y, u, _ = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                          seed=42 + seed, **noise_kw)
            if out_frac > 0:
                y, u, _ = inject_outliers(y, u, outlier_frac=out_frac,
                                            outlier_type='output',
                                            seed=seed + 100)
            Phi, Y = build_regressor(y, u, p=p_true, q=q_true)
            errs['OLS'].append(np.linalg.norm(ols(Phi, Y) - theta_true))
            errs['LAD'].append(np.linalg.norm(lad(Phi, Y) - theta_true))
            errs['Huber-IRLS'].append(np.linalg.norm(huber_irls(Phi, Y) - theta_true))
            errs['Huber-Lasso'].append(np.linalg.norm(huber_lasso(Phi, Y) - theta_true))
            errs['Alg I'].append(np.linalg.norm(robust_arx_I(Phi, Y) - theta_true))
            errs['Alg II (res)'].append(
                np.linalg.norm(
                    robust_arx_II(Phi, Y,
                                    epsilon=max(out_frac, 0.05)) - theta_true))
            errs['Alg II (prop)'].append(
                np.linalg.norm(
                    robust_arx_II(Phi, Y, y_full=y, u_full=u,
                                    p=p_true, q=q_true,
                                    epsilon=max(out_frac, 0.05)) - theta_true))
        for mname in errs:
            mean = np.mean(errs[mname])
            sd = np.std(errs[mname])
            marker = '**' if mname.startswith('Alg') else '  '
            print(f" {marker}{mname:16s} mean_err={mean:.4f} +/- {sd:.4f}")

    print("\nSelf-test completed.")
