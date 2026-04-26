"""
experiments.py
==============
Main experiment runner for robust ARX identification.

Experiments:
  exp_1: Error vs outlier fraction (Gaussian noise)
  exp_2: Error vs outlier fraction (Student-t noise)
  exp_3: Error vs sample size n
  exp_4: Error vs outlier magnitude
  exp_5: Error vs noise standard deviation
  exp_6: Outlier propagation: error vs AR order p

Usage:
    python3 experiments.py --exp 1
    python3 experiments.py --all
    python3 experiments.py --all --quick   # fewer reps for testing
"""

import numpy as np
import argparse
import pickle
import time
from pathlib import Path

from data_generation import (generate_arx_data, build_regressor,
                              inject_outliers, check_arx_stability)
from baseline_methods import ols, lad, huber_irls, huber_lasso
from proposed_method import robust_arx_I, robust_arx_II

RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# Factories that build estimators given (Phi, Y, raw_data_dict, problem_dict).
# Methods that need raw y,u,p,q get them through the raw_data dict.
def _run_methods(Phi, Y, y, u, p, q, out_frac):
    """Run all methods and return dict of method-name -> theta."""
    return {
        'OLS':         ols(Phi, Y),
        'LAD':         lad(Phi, Y),
        'Huber-IRLS':  huber_irls(Phi, Y),
        'Huber-Lasso': huber_lasso(Phi, Y),
        'Alg I':       robust_arx_I(Phi, Y),
        'Alg II':      robust_arx_II(Phi, Y, y_full=y, u_full=u, p=p, q=q,
                                       epsilon=max(out_frac, 0.05)),
    }

METHOD_NAMES = ['OLS', 'LAD', 'Huber-IRLS', 'Huber-Lasso', 'Alg I', 'Alg II']


def run_single_trial(n, a_true, b_true, noise_type, sigma, df, out_frac,
                      outlier_type, seed, outlier_magnitude=None):
    """One replication: return dict method -> error."""
    theta_true = np.concatenate([a_true, b_true])
    p = len(a_true)
    q = len(b_true)

    y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                  noise_type=noise_type, sigma=sigma, df=df,
                                  seed=seed)
    if out_frac > 0:
        y, u, _ = inject_outliers(y, u, outlier_frac=out_frac,
                                    magnitude=outlier_magnitude,
                                    outlier_type=outlier_type,
                                    seed=seed + 10000)

    Phi, Y = build_regressor(y, u, p=p, q=q)
    thetas = _run_methods(Phi, Y, y=y, u=u, p=p, q=q, out_frac=out_frac)
    errs = {name: float(np.linalg.norm(th - theta_true))
              for name, th in thetas.items()}
    return errs


def experiment_1(n=500, n_reps=30, sigma=0.1,
                  fractions=(0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20)):
    """Error vs outlier fraction (Gaussian noise)."""
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    results = {m: {f: [] for f in fractions} for m in METHOD_NAMES}

    print(f"\n=== Experiment 1: error vs outlier fraction (Gaussian) ===")
    print(f"  n={n}, n_reps={n_reps}")
    t0 = time.time()
    for f in fractions:
        print(f"  outlier_frac = {f}")
        for seed in range(n_reps):
            r = run_single_trial(n=n, a_true=a_true, b_true=b_true,
                                   noise_type='gaussian', sigma=sigma,
                                   df=3.0, out_frac=f,
                                   outlier_type='output', seed=42 + seed)
            for name, err in r.items():
                results[name][f].append(err)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_1',
        'fractions': list(fractions),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n': n, 'n_reps': n_reps, 'sigma': sigma,
                 'noise': 'gaussian',
                 'a_true': a_true.tolist(), 'b_true': b_true.tolist()}
    }
    with open(RESULTS_DIR / 'exp_1.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_1.pkl'}")
    return output


def experiment_2(n=500, n_reps=30, sigma=0.1, df=3.0,
                  fractions=(0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20)):
    """Error vs outlier fraction (Student-t noise)."""
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    results = {m: {f: [] for f in fractions} for m in METHOD_NAMES}

    print(f"\n=== Experiment 2: error vs outlier fraction (Student-t df={df}) ===")
    t0 = time.time()
    for f in fractions:
        print(f"  outlier_frac = {f}")
        for seed in range(n_reps):
            r = run_single_trial(n=n, a_true=a_true, b_true=b_true,
                                   noise_type='student_t', sigma=sigma,
                                   df=df, out_frac=f,
                                   outlier_type='output', seed=42 + seed)
            for name, err in r.items():
                results[name][f].append(err)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_2',
        'fractions': list(fractions),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n': n, 'n_reps': n_reps, 'sigma': sigma, 'df': df,
                 'noise': 'student_t',
                 'a_true': a_true.tolist(), 'b_true': b_true.tolist()}
    }
    with open(RESULTS_DIR / 'exp_2.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_2.pkl'}")
    return output


def experiment_3(n_reps=30, sigma=0.1, out_frac=0.05,
                  sample_sizes=(100, 200, 500, 1000, 2000, 5000)):
    """Error vs sample size."""
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    results = {m: {n_: [] for n_ in sample_sizes} for m in METHOD_NAMES}

    print(f"\n=== Experiment 3: error vs sample size (out_frac={out_frac}) ===")
    t0 = time.time()
    for n in sample_sizes:
        print(f"  n = {n}")
        for seed in range(n_reps):
            r = run_single_trial(n=n, a_true=a_true, b_true=b_true,
                                   noise_type='gaussian', sigma=sigma,
                                   df=3.0, out_frac=out_frac,
                                   outlier_type='output', seed=42 + seed)
            for name, err in r.items():
                results[name][n].append(err)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_3',
        'sample_sizes': list(sample_sizes),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n_reps': n_reps, 'sigma': sigma, 'out_frac': out_frac,
                 'noise': 'gaussian',
                 'a_true': a_true.tolist(), 'b_true': b_true.tolist()}
    }
    with open(RESULTS_DIR / 'exp_3.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_3.pkl'}")
    return output


def experiment_4(n=500, n_reps=30, sigma=0.1, out_frac=0.05,
                  magnitudes=(1.0, 2.0, 5.0, 10.0, 20.0, 50.0)):
    """Error vs outlier magnitude."""
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    results = {m: {mag: [] for mag in magnitudes} for m in METHOD_NAMES}

    print(f"\n=== Experiment 4: error vs outlier magnitude (out_frac={out_frac}) ===")
    t0 = time.time()
    for mag in magnitudes:
        print(f"  magnitude = {mag}")
        for seed in range(n_reps):
            r = run_single_trial(n=n, a_true=a_true, b_true=b_true,
                                   noise_type='gaussian', sigma=sigma,
                                   df=3.0, out_frac=out_frac,
                                   outlier_type='output',
                                   outlier_magnitude=mag,
                                   seed=42 + seed)
            for name, err in r.items():
                results[name][mag].append(err)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_4',
        'magnitudes': list(magnitudes),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n': n, 'n_reps': n_reps, 'sigma': sigma,
                 'out_frac': out_frac, 'noise': 'gaussian',
                 'a_true': a_true.tolist(), 'b_true': b_true.tolist()}
    }
    with open(RESULTS_DIR / 'exp_4.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_4.pkl'}")
    return output


def experiment_5(n=500, n_reps=30, out_frac=0.05,
                  sigmas=(0.01, 0.05, 0.1, 0.2, 0.5, 1.0)):
    """Error vs noise std (signal-to-noise sweep)."""
    a_true = np.array([0.7, -0.2])
    b_true = np.array([0.5, 0.3])
    results = {m: {s: [] for s in sigmas} for m in METHOD_NAMES}

    print(f"\n=== Experiment 5: error vs noise sigma (out_frac={out_frac}) ===")
    t0 = time.time()
    for s in sigmas:
        print(f"  sigma = {s}")
        for seed in range(n_reps):
            r = run_single_trial(n=n, a_true=a_true, b_true=b_true,
                                   noise_type='gaussian', sigma=s,
                                   df=3.0, out_frac=out_frac,
                                   outlier_type='output', seed=42 + seed)
            for name, err in r.items():
                results[name][s].append(err)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_5',
        'sigmas': list(sigmas),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n': n, 'n_reps': n_reps, 'out_frac': out_frac,
                 'noise': 'gaussian',
                 'a_true': a_true.tolist(), 'b_true': b_true.tolist()}
    }
    with open(RESULTS_DIR / 'exp_5.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_5.pkl'}")
    return output


def experiment_6(n=500, n_reps=30, sigma=0.1, out_frac=0.05,
                  orders=(1, 2, 3, 4, 5)):
    """Error vs AR order p (demonstrates (p+1) outlier propagation)."""
    results = {m: {pp: [] for pp in orders} for m in METHOD_NAMES}

    print(f"\n=== Experiment 6: outlier propagation vs AR order ===")
    t0 = time.time()
    for p in orders:
        # Scale-decreasing coefficients to keep stability for various p
        a_true = 0.55 / np.arange(1, p + 1)
        a_true[0] = 0.6
        while not check_arx_stability(a_true):
            a_true *= 0.9
        b_true = np.array([0.5, 0.3])
        q_loc = len(b_true)
        theta_true = np.concatenate([a_true, b_true])

        print(f"  p = {p}, a_true = {a_true}")
        for seed in range(n_reps):
            y, u, _ = generate_arx_data(n=n, a_true=a_true, b_true=b_true,
                                          noise_type='gaussian', sigma=sigma,
                                          seed=42 + seed)
            if out_frac > 0:
                y, u, _ = inject_outliers(y, u, outlier_frac=out_frac,
                                            outlier_type='output',
                                            seed=seed + 10000)
            Phi, Y = build_regressor(y, u, p=p, q=q_loc)
            thetas = _run_methods(Phi, Y, y=y, u=u, p=p, q=q_loc,
                                    out_frac=out_frac)
            for name, th in thetas.items():
                results[name][p].append(float(np.linalg.norm(th - theta_true)))
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    output = {
        'name': 'exp_6',
        'orders': list(orders),
        'method_names': METHOD_NAMES,
        'results': results,
        'meta': {'n': n, 'n_reps': n_reps, 'sigma': sigma,
                 'out_frac': out_frac, 'noise': 'gaussian'}
    }
    with open(RESULTS_DIR / 'exp_6.pkl', 'wb') as f_:
        pickle.dump(output, f_)
    print(f"  saved {RESULTS_DIR / 'exp_6.pkl'}")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=int, default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    n_reps = 5 if args.quick else 30

    experiments = {
        1: experiment_1, 2: experiment_2, 3: experiment_3,
        4: experiment_4, 5: experiment_5, 6: experiment_6,
    }

    if args.all:
        for k in sorted(experiments):
            experiments[k](n_reps=n_reps)
    elif args.exp in experiments:
        experiments[args.exp](n_reps=n_reps)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
