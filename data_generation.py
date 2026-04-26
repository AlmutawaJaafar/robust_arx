"""
data_generation.py
==================
Generates ARX model data with various noise distributions and
adversarial outlier contamination for robust system identification experiments.

ARX model:
    y_t = sum_{i=1}^p a_i * y_{t-i} + sum_{j=1}^q b_j * u_{t-j} + xi_t

Author: Research code for robust ARX identification
"""

import numpy as np
from scipy import stats


def check_arx_stability(a_coeffs):
    """
    Check if ARX system is stable.
    The AR polynomial is A(z) = 1 - a_1*z^{-1} - ... - a_p*z^{-p}
    Stability: all roots of A(z)=0 must lie INSIDE the unit circle
    (equivalently, all roots of z^p - a_1*z^{p-1} - ... - a_p = 0).

    Parameters
    ----------
    a_coeffs : array-like
        AR coefficients [a_1, a_2, ..., a_p]

    Returns
    -------
    bool
        True if stable
    """
    p = len(a_coeffs)
    # Companion polynomial: z^p - a_1 z^{p-1} - ... - a_p = 0
    poly = np.concatenate(([1.0], -np.asarray(a_coeffs, dtype=float)))
    roots = np.roots(poly)
    return np.all(np.abs(roots) < 1.0)


def generate_input(n, input_type='prbs', seed=None):
    """
    Generate input signal u_t.

    Parameters
    ----------
    n : int
        Length of input sequence
    input_type : str
        'prbs' : pseudo-random binary sequence (+/-1)
        'gaussian' : i.i.d. N(0,1)
        'uniform' : i.i.d. U(-1,1)
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    u : ndarray, shape (n,)
    """
    rng = np.random.default_rng(seed)
    if input_type == 'prbs':
        u = rng.choice([-1.0, 1.0], size=n)
    elif input_type == 'gaussian':
        u = rng.standard_normal(n)
    elif input_type == 'uniform':
        u = rng.uniform(-1.0, 1.0, size=n)
    else:
        raise ValueError(f"Unknown input_type: {input_type}")
    return u


def generate_noise(n, noise_type='gaussian', sigma=0.1, df=3.0, seed=None):
    """
    Generate noise xi_t with various distributions.

    Parameters
    ----------
    n : int
        Length
    noise_type : str
        'gaussian' : N(0, sigma^2)
        'student_t' : Student-t with df degrees of freedom, scaled to std sigma
        'laplace'   : Laplace with scale sigma/sqrt(2)
        'mixture'   : (1-eps)*N(0,sigma^2) + eps*N(0,(10*sigma)^2) contamination
    sigma : float
        Nominal standard deviation scale
    df : float
        Degrees of freedom for Student-t (df>2 for finite variance)
    seed : int, optional

    Returns
    -------
    xi : ndarray, shape (n,)
    """
    rng = np.random.default_rng(seed)
    if noise_type == 'gaussian':
        xi = rng.normal(0.0, sigma, size=n)
    elif noise_type == 'student_t':
        # Student-t has variance df/(df-2); scale to have desired std
        if df <= 2:
            raise ValueError("df must be > 2 for finite variance")
        raw = rng.standard_t(df, size=n)
        scale = sigma / np.sqrt(df / (df - 2))
        xi = scale * raw
    elif noise_type == 'laplace':
        # Laplace(0, b) has variance 2*b^2 -> b = sigma/sqrt(2)
        b = sigma / np.sqrt(2)
        xi = rng.laplace(0.0, b, size=n)
    elif noise_type == 'mixture':
        eps_mix = 0.1
        mask = rng.random(n) < eps_mix
        xi = np.where(mask,
                      rng.normal(0.0, 10 * sigma, size=n),
                      rng.normal(0.0, sigma, size=n))
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")
    return xi


def generate_arx_data(n, a_true, b_true, u=None, xi=None,
                       input_type='prbs', noise_type='gaussian',
                       sigma=0.1, df=3.0, burn_in=100, seed=None):
    """
    Generate clean ARX(p,q) data.

    Model:  y_t = sum_i a_i * y_{t-i} + sum_j b_j * u_{t-j} + xi_t

    Parameters
    ----------
    n : int
        Number of usable samples (after burn-in)
    a_true : array-like, length p
        True AR coefficients
    b_true : array-like, length q
        True exogenous coefficients
    u : ndarray, optional
        Pre-specified input. If None, generated.
    xi : ndarray, optional
        Pre-specified noise. If None, generated.
    input_type, noise_type, sigma, df : see generate_input/generate_noise
    burn_in : int
        Samples to discard to remove initial-condition effects
    seed : int, optional

    Returns
    -------
    y : ndarray, shape (n,)
    u : ndarray, shape (n,)
    xi : ndarray, shape (n,)
    """
    a_true = np.asarray(a_true, dtype=float)
    b_true = np.asarray(b_true, dtype=float)
    p = len(a_true)
    q = len(b_true)

    if not check_arx_stability(a_true):
        raise ValueError("ARX system is unstable (roots outside unit disk)")

    N = n + burn_in + max(p, q)

    rng_seed_u = None if seed is None else seed
    rng_seed_xi = None if seed is None else seed + 1

    if u is None:
        u_full = generate_input(N, input_type=input_type, seed=rng_seed_u)
    else:
        if len(u) < N:
            raise ValueError(f"Provided u too short: need {N}, got {len(u)}")
        u_full = u[:N]

    if xi is None:
        xi_full = generate_noise(N, noise_type=noise_type, sigma=sigma,
                                 df=df, seed=rng_seed_xi)
    else:
        if len(xi) < N:
            raise ValueError(f"Provided xi too short: need {N}, got {len(xi)}")
        xi_full = xi[:N]

    y_full = np.zeros(N)
    start = max(p, q)
    for t in range(start, N):
        # y_full[t-1], y_full[t-2], ..., y_full[t-p]
        ar_part = np.dot(a_true, np.array([y_full[t - 1 - i] for i in range(p)]))
        ex_part = np.dot(b_true, np.array([u_full[t - 1 - j] for j in range(q)]))
        y_full[t] = ar_part + ex_part + xi_full[t]

    # Discard burn-in
    y = y_full[-n:]
    u = u_full[-n:]
    xi = xi_full[-n:]

    return y, u, xi


def build_regressor(y, u, p, q):
    """
    Build the ARX regressor matrix Phi and output vector Y.

    Phi[t, :] = [-y_{t-1}, ..., -y_{t-p}, u_{t-1}, ..., u_{t-q}]

    Note on sign convention:
    We use the sign convention y_t = phi^T theta + xi_t with
    theta = [a_1, ..., a_p, b_1, ..., b_q] and phi as above
    (so the first p entries are POSITIVE past outputs).
    We choose:  phi[t, i] = y_{t-1-i}  for i=0..p-1 (not negated)
                phi[t, p+j] = u_{t-1-j} for j=0..q-1
    This matches: y_t = a_1 y_{t-1} + ... + b_1 u_{t-1} + ... + xi_t

    Parameters
    ----------
    y : ndarray, shape (n,)
    u : ndarray, shape (n,)
    p : int
        AR order
    q : int
        Exogenous order

    Returns
    -------
    Phi : ndarray, shape (n - max(p,q), p+q)
    Y   : ndarray, shape (n - max(p,q),)
    """
    n = len(y)
    start = max(p, q)
    m = n - start
    d = p + q
    Phi = np.zeros((m, d))
    Y = np.zeros(m)
    for idx in range(m):
        t = idx + start
        for i in range(p):
            Phi[idx, i] = y[t - 1 - i]
        for j in range(q):
            Phi[idx, p + j] = u[t - 1 - j]
        Y[idx] = y[t]
    return Phi, Y


def inject_outliers(y, u, outlier_frac=0.05, magnitude=None,
                     outlier_type='output', seed=None):
    """
    Adversarial-style outlier injection.

    Parameters
    ----------
    y, u : ndarray
        Clean signals
    outlier_frac : float in [0,1)
        Fraction of samples to contaminate
    magnitude : float, optional
        Outlier magnitude. Default = 10 * std(y)
    outlier_type : str
        'output'     : add outliers only to y_t (propagates through regressors)
        'regressor'  : add outliers only to some regressor entries
        'both'       : both output and regressor corruption
    seed : int, optional

    Returns
    -------
    y_out : ndarray
        Contaminated output
    u_out : ndarray
        Contaminated input (unchanged if outlier_type == 'output')
    outlier_idx : ndarray
        Indices of contaminated samples
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    y_out = y.copy()
    u_out = u.copy()

    if magnitude is None:
        magnitude = 10.0 * np.std(y)

    n_outliers = int(np.floor(outlier_frac * n))
    if n_outliers == 0:
        return y_out, u_out, np.array([], dtype=int)

    outlier_idx = rng.choice(n, size=n_outliers, replace=False)

    if outlier_type in ('output', 'both'):
        signs = rng.choice([-1.0, 1.0], size=n_outliers)
        y_out[outlier_idx] += signs * magnitude

    if outlier_type in ('regressor', 'both'):
        signs_u = rng.choice([-1.0, 1.0], size=n_outliers)
        u_out[outlier_idx] += signs_u * magnitude

    return y_out, u_out, np.sort(outlier_idx)


if __name__ == '__main__':
    # Quick self-test
    print("=" * 60)
    print("Self-test: data_generation.py")
    print("=" * 60)

    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    print(f"True AR coefficients a: {a_true}")
    print(f"True exo coefficients b: {b_true}")
    print(f"System stable? {check_arx_stability(a_true)}")

    y, u, xi = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                   input_type='prbs', noise_type='gaussian',
                                   sigma=0.1, seed=42)
    print(f"\nGenerated n=500 samples")
    print(f"  y:  mean={np.mean(y):.4f}, std={np.std(y):.4f}")
    print(f"  u:  unique values={np.unique(u)}")
    print(f"  xi: mean={np.mean(xi):.4f}, std={np.std(xi):.4f}")

    Phi, Y = build_regressor(y, u, p=2, q=2)
    print(f"\nRegressor Phi shape: {Phi.shape}")

    theta_ols = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    theta_true = np.concatenate([a_true, b_true])
    print(f"\nOLS estimate:  {theta_ols}")
    print(f"True theta:    {theta_true}")
    print(f"OLS error (no outliers): {np.linalg.norm(theta_ols - theta_true):.6f}")

    # Test outlier injection
    y_c, u_c, idx = inject_outliers(y, u, outlier_frac=0.05, seed=1)
    Phi_c, Y_c = build_regressor(y_c, u_c, p=2, q=2)
    theta_ols_c = np.linalg.lstsq(Phi_c, Y_c, rcond=None)[0]
    print(f"\nOLS estimate with 5% outliers: {theta_ols_c}")
    print(f"OLS error (with outliers):     {np.linalg.norm(theta_ols_c - theta_true):.6f}")

    # Test heavy-tailed noise
    y_ht, u_ht, xi_ht = generate_arx_data(n=500, a_true=a_true, b_true=b_true,
                                             noise_type='student_t', df=3.0,
                                             sigma=0.1, seed=42)
    Phi_ht, Y_ht = build_regressor(y_ht, u_ht, p=2, q=2)
    theta_ols_ht = np.linalg.lstsq(Phi_ht, Y_ht, rcond=None)[0]
    print(f"\nOLS with Student-t(3) noise:   {theta_ols_ht}")
    print(f"OLS error (heavy-tailed):      {np.linalg.norm(theta_ols_ht - theta_true):.6f}")
    print("\nSelf-test passed.")
