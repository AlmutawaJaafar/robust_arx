"""
exp_misspecification.py
=======================
Experiment: What happens when the assumed ARX order differs from the
true order? This tests robustness to model misspecification.

Setup:
  True system: ARX(p_true, q_true) with p_true, q_true varying
  Assumed model: ARX(p_assumed, q_assumed) — possibly wrong
  Contamination: 5% adversarial output outliers

We test:
  1. Under-specification: true order > assumed order (missing dynamics)
  2. Over-specification: true order < assumed order (extra parameters)
  3. Correct specification (baseline)

Usage:
    python3 exp_misspecification.py
    python3 exp_misspecification.py --quick    # fewer reps
"""

import numpy as np
import argparse
import pickle
from pathlib import Path

from data_generation import (generate_arx_data, build_regressor,
                             inject_outliers, check_arx_stability)
from baseline_methods import ols, lad, huber_irls, huber_lasso
from proposed_method import robust_arx_I, robust_arx_II

try:
    from student_t_em import student_t_em_arx
    HAS_EM = True
except ImportError:
    HAS_EM = False
    print("[warn] student_t_em.py not found; skipping EM baseline")

RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

METHOD_NAMES = ['OLS', 'LAD', 'Huber-IRLS', 'Huber-Lasso',
                'Alg I', 'Alg II']
if HAS_EM:
    METHOD_NAMES.append('Student-t EM')


def make_stable_coeffs(p, base_sum=0.6):
    """
    Generate stable AR coefficients of order p.
    Places coefficients so that sum |a_i| = base_sum and all roots
    are inside the unit disk.
    """
    if p == 0:
        return np.array([])
    # Simple decaying pattern
    raw = np.array([base_sum * (0.5 ** i) for i in range(p)])
    raw = raw / np.sum(np.abs(raw)) * base_sum
    # Verify stability
    if not check_arx_stability(raw):
        raw *= 0.8  # shrink if needed
    return raw


def run_trial(n, a_true, b_true, p_assumed, q_assumed,
              out_frac, seed):
    """
    Single trial: generate data from true system, fit with assumed orders.

    Returns prediction MSE on clean test data (more meaningful than
    parameter error when orders don't match).
    """
    p_true = len(a_true)
    q_true = len(b_true)
    theta_true = np.concatenate([a_true, b_true])

    # Generate 2*n data: first half train, second half test
    y_full, u_full, _ = generate_arx_data(
        n=2 * n, a_true=a_true, b_true=b_true,
        noise_type='gaussian', sigma=0.1, seed=seed)

    y_train, u_train = y_full[:n], u_full[:n]
    y_test, u_test = y_full[n:], u_full[n:]

    # Contaminate training data only
    if out_frac > 0:
        y_train, u_train, _ = inject_outliers(
            y_train, u_train, outlier_frac=out_frac, seed=seed + 50000)

    # Build regressors with ASSUMED orders
    Phi_train, Y_train = build_regressor(y_train, u_train,
                                          p=p_assumed, q=q_assumed)
    Phi_test, Y_test = build_regressor(y_test, u_test,
                                        p=p_assumed, q=q_assumed)

    # Fit all methods
    thetas = {
        'OLS':         ols(Phi_train, Y_train),
        'LAD':         lad(Phi_train, Y_train),
        'Huber-IRLS':  huber_irls(Phi_train, Y_train),
        'Huber-Lasso': huber_lasso(Phi_train, Y_train),
        'Alg I':       robust_arx_I(Phi_train, Y_train),
        'Alg II':      robust_arx_II(Phi_train, Y_train,
                                      y_full=y_train, u_full=u_train,
                                      p=p_assumed, q=q_assumed,
                                      epsilon=max(out_frac, 0.05)),
    }
    if HAS_EM:
        thetas['Student-t EM'] = student_t_em_arx(Phi_train, Y_train)

    # Evaluate prediction MSE on clean test set
    mse = {}
    for name, th in thetas.items():
        pred = Phi_test @ th
        mse[name] = float(np.mean((Y_test - pred) ** 2))

    # Also compute parameter error if orders match
    param_err = {}
    if p_assumed == p_true and q_assumed == q_true:
        for name, th in thetas.items():
            param_err[name] = float(np.linalg.norm(th - theta_true))
    else:
        for name in thetas:
            param_err[name] = np.nan  # not meaningful

    return mse, param_err


def experiment_misspecification(n=500, n_reps=20, out_frac=0.05):
    """
    Main experiment: vary (p_true, q_true) vs (p_assumed, q_assumed).
    """
    print(f"\n{'='*70}")
    print(f"Model Misspecification Experiment")
    print(f"n={n}, n_reps={n_reps}, outlier_frac={out_frac}")
    print(f"{'='*70}")

    # True system: ARX(3,2) with specific coefficients
    a_true_full = np.array([0.6, 0.275, -0.15])
    b_true_full = np.array([0.5, 0.3])

    assert check_arx_stability(a_true_full), "True system must be stable"

    # Cases to test
    cases = [
        # (p_assumed, q_assumed, description)
        (2, 2, "under-spec (p=2 vs true p=3)"),
        (3, 1, "under-spec (q=1 vs true q=2)"),
        (3, 2, "correct specification"),
        (4, 2, "over-spec (p=4 vs true p=3)"),
        (4, 3, "over-spec (p=4,q=3 vs true p=3,q=2)"),
        (5, 3, "heavy over-spec (p=5,q=3)"),
    ]

    all_results = {}
    for p_a, q_a, desc in cases:
        print(f"\n--- Case: p_assumed={p_a}, q_assumed={q_a} ({desc}) ---")

        mse_results = {m: [] for m in METHOD_NAMES}
        perr_results = {m: [] for m in METHOD_NAMES}

        for rep in range(n_reps):
            mse, perr = run_trial(
                n=n,
                a_true=a_true_full,
                b_true=b_true_full,
                p_assumed=p_a,
                q_assumed=q_a,
                out_frac=out_frac,
                seed=rep * 100 + p_a * 10 + q_a
            )
            for m in METHOD_NAMES:
                if m in mse:
                    mse_results[m].append(mse[m])
                    perr_results[m].append(perr[m])

        # Print table
        print(f"  {'Method':15s} | {'Pred MSE':>10s} | {'Param Err':>10s}")
        print(f"  {'-'*15}-+-{'-'*10}-+-{'-'*10}")
        for m in METHOD_NAMES:
            mean_mse = np.mean(mse_results[m])
            mean_perr = np.nanmean(perr_results[m])
            perr_str = f"{mean_perr:.4f}" if not np.isnan(mean_perr) else "N/A"
            marker = " *" if m in ('Alg I', 'Alg II') else "  "
            print(f"{marker}{m:15s} | {mean_mse:10.4f} | {perr_str:>10s}")

        all_results[(p_a, q_a)] = {
            'desc': desc,
            'mse': {m: np.array(mse_results[m]) for m in METHOD_NAMES},
            'param_err': {m: np.array(perr_results[m]) for m in METHOD_NAMES},
        }

    # Save results
    outpath = RESULTS_DIR / 'exp_misspecification.pkl'
    with open(outpath, 'wb') as f:
        pickle.dump({
            'cases': cases,
            'results': all_results,
            'a_true': a_true_full,
            'b_true': b_true_full,
            'n': n,
            'n_reps': n_reps,
            'out_frac': out_frac,
        }, f)
    print(f"\n  saved {outpath}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"SUMMARY: Prediction MSE at {out_frac*100:.0f}% contamination")
    print(f"{'='*70}")
    print(f"  {'Case':30s}", end='')
    for m in ['OLS', 'LAD', 'Alg II']:
        print(f" | {m:>10s}", end='')
    if HAS_EM:
        print(f" | {'St-t EM':>10s}", end='')
    print()
    print(f"  {'-'*30}", end='')
    for _ in range(3 + (1 if HAS_EM else 0)):
        print(f"-+-{'-'*10}", end='')
    print()

    for p_a, q_a, desc in cases:
        key = (p_a, q_a)
        r = all_results[key]
        label = f"p={p_a},q={q_a} ({desc[:18]})"
        print(f"  {label:30s}", end='')
        for m in ['OLS', 'LAD', 'Alg II']:
            v = np.mean(r['mse'][m])
            print(f" | {v:10.4f}", end='')
        if HAS_EM:
            v = np.mean(r['mse']['Student-t EM'])
            print(f" | {v:10.4f}", end='')
        print()

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true',
                        help='Fewer reps for quick testing')
    args = parser.parse_args()

    n_reps = 5 if args.quick else 20
    experiment_misspecification(n=500, n_reps=n_reps, out_frac=0.05)
