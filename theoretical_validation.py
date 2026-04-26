"""
theoretical_validation.py
=========================
Experiments validating the theoretical error rates predicted by our analysis.

Our theory predicts:
  ||theta_hat - theta*||_2 <= C * ( sqrt(d*log(d/delta)/n) + sqrt((p+1)*o/n) )

Experiment TV-1: Rate vs n
  - Fix d, outlier fraction; vary n
  - Expected: slope ~ -1/2 on log-log plot (n^{-1/2} convergence)

Experiment TV-2: Rate vs dimension d (via model order p+q)
  - Fix n, outlier fraction; vary d = p+q
  - Expected: linear growth in sqrt(d)

Experiment TV-3: Outlier contribution sqrt(o/n)
  - Fix n, d; vary outlier fraction
  - Expected: linear growth in sqrt(o/n)

These are the figures referee will look for in Section "Numerical validation"
of the theoretical analysis.
"""

import numpy as np
import argparse
import pickle
import time
from pathlib import Path

from data_generation import (generate_arx_data, build_regressor,
                              inject_outliers, check_arx_stability)
from proposed_method import robust_arx_II


RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def _stable_a(p):
    """Generate stable AR coefficients of length p."""
    a = 0.6 / np.arange(1, p + 1)
    while not check_arx_stability(a):
        a *= 0.9
    return a


def tv1_rate_vs_n(n_reps=30,
                   out_fracs=(0.0, 0.05),
                   sample_sizes=(100, 200, 400, 800, 1500, 3000, 6000)):
    """Verify sqrt(1/n) rate (clean) and residual outlier floor (contaminated)."""
    p, q = 2, 2
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    theta_true = np.concatenate([a_true, b_true])

    print("=== TV-1: Error vs n ===")
    print("  Clean: expect slope -0.5 on log-log")
    print("  Contaminated: expect floor at sqrt((p+1)*o/n) asymptote")

    all_errs = {of: {n: [] for n in sample_sizes} for of in out_fracs}
    t0 = time.time()
    for of in out_fracs:
        print(f"\n  outlier fraction = {of}")
        for n in sample_sizes:
            print(f"    n = {n}")
            for seed in range(n_reps):
                y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                              noise_type='gaussian', sigma=0.1,
                                              seed=42 + seed)
                if of > 0:
                    y, u, _ = inject_outliers(y, u, outlier_frac=of,
                                                outlier_type='output',
                                                seed=seed + 5000)
                Phi, Y = build_regressor(y, u, p=p, q=q)
                th = robust_arx_II(Phi, Y, y_full=y, u_full=u, p=p, q=q,
                                     epsilon=max(of, 0.05))
                all_errs[of][n].append(np.linalg.norm(th - theta_true))
    print(f"\n  done in {time.time()-t0:.1f}s")

    # Fit slope for each fraction
    slopes = {}
    for of in out_fracs:
        x = np.log(np.array(sample_sizes))
        y_log = np.log(np.array([np.mean(all_errs[of][n]) for n in sample_sizes]))
        slope, intercept = np.polyfit(x, y_log, 1)
        slopes[of] = slope
        print(f"  out_frac={of}: slope = {slope:.3f}")

    out = {
        'name': 'tv_1',
        'sample_sizes': list(sample_sizes),
        'out_fracs': list(out_fracs),
        'errs': all_errs,
        'slopes': slopes,
        'p': p, 'q': q, 'n_reps': n_reps,
    }
    with open(RESULTS_DIR / 'tv_1.pkl', 'wb') as f_:
        pickle.dump(out, f_)
    print(f"  saved {RESULTS_DIR / 'tv_1.pkl'}")
    return out


def tv2_rate_vs_d(n=2000, n_reps=20, out_frac=0.05,
                    orders=((2, 2), (4, 4), (6, 6), (8, 8), (10, 10))):
    """Verify growth in sqrt(d) where d = p + q."""
    print("=== TV-2: Error vs d=p+q (expected growth ~ sqrt(d)) ===")
    ds = [p + q for p, q in orders]
    errs = {d: [] for d in ds}

    t0 = time.time()
    for (p, q), d in zip(orders, ds):
        print(f"  p={p}, q={q}, d={d}")
        a_true = _stable_a(p)
        b_true = 0.3 * np.ones(q)  # simple exogenous coefficients
        theta_true = np.concatenate([a_true, b_true])
        for seed in range(n_reps):
            y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                          noise_type='gaussian', sigma=0.1,
                                          seed=42 + seed)
            if out_frac > 0:
                y, u, _ = inject_outliers(y, u, outlier_frac=out_frac,
                                            outlier_type='output',
                                            seed=seed + 5000)
            Phi, Y = build_regressor(y, u, p=p, q=q)
            th = robust_arx_II(Phi, Y, y_full=y, u_full=u, p=p, q=q,
                                 epsilon=max(out_frac, 0.05))
            errs[d].append(np.linalg.norm(th - theta_true))
    print(f"  done in {time.time()-t0:.1f}s")

    # Fit: err ~ C * sqrt(d)
    means = np.array([np.mean(errs[d]) for d in ds])
    # Check the ratio err / sqrt(d): should be roughly constant
    ratios = means / np.sqrt(np.array(ds))
    print(f"  means: {means}")
    print(f"  err/sqrt(d): {ratios} (should be roughly constant)")

    out = {
        'name': 'tv_2',
        'ds': ds,
        'orders': [list(o) for o in orders],
        'errs': errs,
        'n': n,
        'out_frac': out_frac,
        'n_reps': n_reps,
    }
    with open(RESULTS_DIR / 'tv_2.pkl', 'wb') as f_:
        pickle.dump(out, f_)
    print(f"  saved {RESULTS_DIR / 'tv_2.pkl'}")
    return out


def tv3_rate_vs_outlier_sqrt(n=2000, n_reps=30,
                              fractions=(0.01, 0.02, 0.04, 0.06, 0.08, 0.10)):
    """Verify sqrt(o/n) growth with outlier fraction."""
    print("=== TV-3: Error vs sqrt(o/n) (expected linear growth) ===")
    p, q = 2, 2
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    theta_true = np.concatenate([a_true, b_true])

    errs = {f: [] for f in fractions}
    t0 = time.time()
    for f in fractions:
        print(f"  outlier_frac = {f}")
        for seed in range(n_reps):
            y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                          noise_type='gaussian', sigma=0.1,
                                          seed=42 + seed)
            y, u, _ = inject_outliers(y, u, outlier_frac=f,
                                        outlier_type='output',
                                        seed=seed + 5000)
            Phi, Y = build_regressor(y, u, p=p, q=q)
            th = robust_arx_II(Phi, Y, y_full=y, u_full=u, p=p, q=q,
                                 epsilon=max(f, 0.05))
            errs[f].append(np.linalg.norm(th - theta_true))
    print(f"  done in {time.time()-t0:.1f}s")

    # Fit err = C1 * sqrt(f) + C0
    x = np.sqrt(np.array(fractions))
    y_ = np.array([np.mean(errs[f]) for f in fractions])
    slope, intercept = np.polyfit(x, y_, 1)
    print(f"  fit: err = {slope:.3f} * sqrt(o/n) + {intercept:.3f}")

    out = {
        'name': 'tv_3',
        'fractions': list(fractions),
        'errs': errs,
        'slope_sqrt': slope,
        'intercept_sqrt': intercept,
        'n': n,
        'n_reps': n_reps,
    }
    with open(RESULTS_DIR / 'tv_3.pkl', 'wb') as f_:
        pickle.dump(out, f_)
    print(f"  saved {RESULTS_DIR / 'tv_3.pkl'}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tv', type=int, default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    n_reps = 5 if args.quick else 30

    if args.all:
        tv1_rate_vs_n(n_reps=n_reps)
        tv2_rate_vs_d(n_reps=max(n_reps // 2, 5))
        tv3_rate_vs_outlier_sqrt(n_reps=n_reps)
    elif args.tv == 1:
        tv1_rate_vs_n(n_reps=n_reps)
    elif args.tv == 2:
        tv2_rate_vs_d(n_reps=max(n_reps // 2, 5))
    elif args.tv == 3:
        tv3_rate_vs_outlier_sqrt(n_reps=n_reps)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
