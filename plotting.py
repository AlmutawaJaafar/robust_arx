"""
plotting.py
===========
Plots for robust ARX identification experiments. All figures saved as EPS
(with PNG preview alongside).
"""

import numpy as np
import pickle
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.figsize': (6.0, 4.0),
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

FIGDIR = Path(__file__).parent / 'figures'
FIGDIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).parent / 'results'

STYLE = {
    'OLS':         dict(color='#888888', marker='o', linestyle='-',  label='OLS'),
    'LAD':         dict(color='#2ca02c', marker='s', linestyle='--', label='LAD'),
    'Huber-IRLS':  dict(color='#ff7f0e', marker='^', linestyle='-.', label='Huber-IRLS'),
    'Huber-Lasso': dict(color='#d62728', marker='v', linestyle=':',  label='Huber-Lasso'),
    'Alg I':       dict(color='#1f77b4', marker='D', linestyle='-',  label='Proposed Alg.~I'),
    'Alg II':      dict(color='#9467bd', marker='*', linestyle='-',  label='Proposed Alg.~II'),
}


def _save_fig(outfile):
    plt.savefig(outfile, format='eps')
    plt.savefig(str(outfile).replace('.eps', '.png'), format='png', dpi=150)
    plt.close()
    print(f"  saved {outfile}")


def _plot_mean_std(x, errors_dict, xlabel, ylabel, title=None,
                    logy=False, logx=False, outfile=None):
    fig, ax = plt.subplots()
    for name, errs_by_x in errors_dict.items():
        means = np.array([np.nanmean(errs_by_x[xi]) for xi in x])
        stds = np.array([np.nanstd(errs_by_x[xi]) for xi in x])
        st = STYLE.get(name, dict(marker='o', linestyle='-', label=name))
        ax.errorbar(x, means, yerr=stds, capsize=2, **st)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if logy:
        ax.set_yscale('log')
    if logx:
        ax.set_xscale('log')
    ax.legend(loc='best', frameon=True, framealpha=0.9)
    if outfile:
        _save_fig(outfile)


def plot_exp_1():
    with open(RESULTS_DIR / 'exp_1.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['fractions']
    errors = {m: data['results'][m] for m in data['method_names']}
    _plot_mean_std(x, errors,
                    xlabel=r'Outlier fraction $o/n$',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title='Gaussian noise, ARX(2,2)',
                    outfile=FIGDIR / 'exp_1_err_vs_outlier_gaussian.eps')


def plot_exp_2():
    with open(RESULTS_DIR / 'exp_2.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['fractions']
    errors = {m: data['results'][m] for m in data['method_names']}
    df = data['meta'].get('df', 3.0)
    _plot_mean_std(x, errors,
                    xlabel=r'Outlier fraction $o/n$',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title=f'Student-$t$ (df={df}) noise, ARX(2,2)',
                    outfile=FIGDIR / 'exp_2_err_vs_outlier_studentt.eps')


def plot_exp_3():
    with open(RESULTS_DIR / 'exp_3.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['sample_sizes']
    errors = {m: data['results'][m] for m in data['method_names']}
    out_frac = data['meta']['out_frac']
    _plot_mean_std(x, errors,
                    xlabel=r'Sample size $n$',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title=f'Error vs sample size (outlier frac = {out_frac})',
                    logx=True, logy=True,
                    outfile=FIGDIR / 'exp_3_err_vs_samplesize.eps')


def plot_exp_4():
    with open(RESULTS_DIR / 'exp_4.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['magnitudes']
    errors = {m: data['results'][m] for m in data['method_names']}
    out_frac = data['meta']['out_frac']
    _plot_mean_std(x, errors,
                    xlabel=r'Outlier magnitude',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title=f'Error vs outlier magnitude (fraction = {out_frac})',
                    logx=True,
                    outfile=FIGDIR / 'exp_4_err_vs_magnitude.eps')


def plot_exp_5():
    with open(RESULTS_DIR / 'exp_5.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['sigmas']
    errors = {m: data['results'][m] for m in data['method_names']}
    out_frac = data['meta']['out_frac']
    _plot_mean_std(x, errors,
                    xlabel=r'Noise standard deviation $\sigma$',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title=f'Error vs noise $\\sigma$ (outlier frac = {out_frac})',
                    logx=True, logy=True,
                    outfile=FIGDIR / 'exp_5_err_vs_sigma.eps')


def plot_exp_6():
    with open(RESULTS_DIR / 'exp_6.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['orders']
    errors = {m: data['results'][m] for m in data['method_names']}
    out_frac = data['meta']['out_frac']
    _plot_mean_std(x, errors,
                    xlabel=r'AR order $p$',
                    ylabel=r'$\|\hat{\theta} - \theta^*\|_2$',
                    title=f'Outlier propagation vs AR order (frac = {out_frac})',
                    outfile=FIGDIR / 'exp_6_outlier_propagation.eps')


def plot_real_data(name='dryer'):
    with open(RESULTS_DIR / f'real_{name}.pkl', 'rb') as f_:
        data = pickle.load(f_)
    x = data['fractions']
    errors = {m: data['results'][m] for m in data['method_names']}
    _plot_mean_std(
        x, errors,
        xlabel=r'Training-set outlier fraction',
        ylabel=r'Test-set one-step-ahead MSE',
        title=f'{name.capitalize()} dataset — test MSE vs contamination',
        logy=True,
        outfile=FIGDIR / f'real_{name}_test_mse.eps'
    )


def plot_tv_1():
    with open(RESULTS_DIR / 'tv_1.pkl', 'rb') as f_:
        data = pickle.load(f_)
    fig, ax = plt.subplots()
    sizes = data['sample_sizes']
    for of in data['out_fracs']:
        means = np.array([np.nanmean(data['errs'][of][n]) for n in sizes])
        stds = np.array([np.nanstd(data['errs'][of][n]) for n in sizes])
        label = f'$o/n={of}$  (slope {data["slopes"][of]:.2f})'
        ax.errorbar(sizes, means, yerr=stds, marker='o', capsize=2, label=label)
    # Reference line: slope -1/2
    ref_x = np.array(sizes, dtype=float)
    # Anchor to smallest-n value of clean curve
    of_clean = 0.0 if 0.0 in data['out_fracs'] else data['out_fracs'][0]
    anchor = np.mean(data['errs'][of_clean][sizes[0]])
    ref_y = anchor * np.sqrt(sizes[0]) / np.sqrt(ref_x)
    ax.plot(ref_x, ref_y, 'k--', linewidth=1, label=r'slope $-1/2$ reference')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Sample size $n$')
    ax.set_ylabel(r'$\|\hat{\theta} - \theta^*\|_2$')
    ax.set_title('Error vs $n$: convergence rate validation')
    ax.legend()
    outfile = FIGDIR / 'tv_1_rate_vs_n.eps'
    plt.savefig(outfile, format='eps')
    plt.savefig(str(outfile).replace('.eps', '.png'), format='png', dpi=150)
    plt.close(fig)
    print(f"  saved {outfile}")


def plot_tv_2():
    with open(RESULTS_DIR / 'tv_2.pkl', 'rb') as f_:
        data = pickle.load(f_)
    fig, ax = plt.subplots()
    ds = data['ds']
    means = np.array([np.mean(data['errs'][d]) for d in ds])
    stds = np.array([np.std(data['errs'][d]) for d in ds])
    ax.errorbar(ds, means, yerr=stds, marker='D', color='#1f77b4',
                 capsize=2, label='Alg II error')
    # Reference: sqrt(d) scaling
    ref_x = np.array(ds, dtype=float)
    ref_y = means[0] * np.sqrt(ref_x / ds[0])
    ax.plot(ref_x, ref_y, 'k--', linewidth=1,
             label=r'$\sqrt{d}$ reference')
    ax.set_xlabel(r'Model dimension $d = p + q$')
    ax.set_ylabel(r'$\|\hat{\theta} - \theta^*\|_2$')
    ax.set_title(r'Error vs dimension: $\sqrt{d}$ growth')
    ax.legend()
    outfile = FIGDIR / 'tv_2_rate_vs_d.eps'
    plt.savefig(outfile, format='eps')
    plt.savefig(str(outfile).replace('.eps', '.png'), format='png', dpi=150)
    plt.close(fig)
    print(f"  saved {outfile}")


def plot_tv_3():
    with open(RESULTS_DIR / 'tv_3.pkl', 'rb') as f_:
        data = pickle.load(f_)
    fig, ax = plt.subplots()
    fracs = data['fractions']
    sqrt_fracs = np.sqrt(np.array(fracs))
    means = np.array([np.mean(data['errs'][f]) for f in fracs])
    stds = np.array([np.std(data['errs'][f]) for f in fracs])
    ax.errorbar(sqrt_fracs, means, yerr=stds, marker='*', color='#9467bd',
                 capsize=2, label='Alg II error')
    # Linear fit reference
    slope = data['slope_sqrt']
    intercept = data['intercept_sqrt']
    ref_x = np.linspace(sqrt_fracs.min(), sqrt_fracs.max(), 50)
    ref_y = slope * ref_x + intercept
    ax.plot(ref_x, ref_y, 'k--', linewidth=1,
             label=f'linear fit: slope = {slope:.3f}')
    ax.set_xlabel(r'$\sqrt{o/n}$')
    ax.set_ylabel(r'$\|\hat{\theta} - \theta^*\|_2$')
    ax.set_title(r'Error grows linearly in $\sqrt{o/n}$')
    ax.legend()
    outfile = FIGDIR / 'tv_3_rate_vs_sqrt_outlier.eps'
    plt.savefig(outfile, format='eps')
    plt.savefig(str(outfile).replace('.eps', '.png'), format='png', dpi=150)
    plt.close(fig)
    print(f"  saved {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=int, default=None)
    parser.add_argument('--tv', type=int, default=None)
    parser.add_argument('--real', type=str, default=None,
                         choices=['dryer', 'ph'])
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()

    plots = {1: plot_exp_1, 2: plot_exp_2, 3: plot_exp_3,
              4: plot_exp_4, 5: plot_exp_5, 6: plot_exp_6}
    tv_plots = {1: plot_tv_1, 2: plot_tv_2, 3: plot_tv_3}

    if args.all:
        for k in sorted(plots):
            try:
                plots[k]()
            except FileNotFoundError as e:
                print(f"  skipping exp_{k}: {e}")
        for k in sorted(tv_plots):
            try:
                tv_plots[k]()
            except FileNotFoundError as e:
                print(f"  skipping tv_{k}: {e}")
        for name in ('dryer', 'ph'):
            try:
                plot_real_data(name)
            except FileNotFoundError as e:
                print(f"  skipping real_{name}: {e}")
    elif args.exp in plots:
        plots[args.exp]()
    elif args.tv in tv_plots:
        tv_plots[args.tv]()
    elif args.real:
        plot_real_data(args.real)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
