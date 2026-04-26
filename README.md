# Robust ARX Identification — Simulation Code

Code for robust ARX system identification under heavy-tailed covariates and
adversarial output outliers. Implements a propagation-aware extension of
Sasai-Fujisawa (2024) tailored to ARX models where outliers in y_t
contaminate p+1 consecutive regressor rows.

## Structure

```
robust_arx/
  data_generation.py          ARX data, noise models, outlier injection
  baseline_methods.py         OLS, LAD, Huber-IRLS, Lasso, Huber-Lasso
  proposed_method.py          Algorithms I and II (propagation-aware)
  experiments.py              6 synthetic experiments
  real_data_experiments.py    DaISy Dryer / pH datasets
  theoretical_validation.py   Rate verification (TV-1, TV-2, TV-3)
  plotting.py                 Publication plots, EPS output
  run_all.sh                  One-click pipeline
  results/                    Pickled experiment outputs
  figures/                    EPS (and PNG) figures
  data/                       Cached DaISy downloads
```

## Requirements

- Python 3.10 or newer
- numpy, scipy, matplotlib

```bash
pip3 install numpy scipy matplotlib
```

## Methods implemented

| Method           | Heavy tails | Output outliers | Propagation-aware |
|------------------|-------------|-----------------|-------------------|
| OLS              | no          | no              | no                |
| LAD              | partial     | partial         | no                |
| Huber-IRLS       | yes         | partial         | no                |
| Huber-Lasso      | yes         | partial         | no                |
| Proposed Alg. I  | yes         | partial         | no                |
| Proposed Alg. II | yes         | yes             | yes               |

## Quick verification

Each module self-tests:
```
python3 data_generation.py
python3 baseline_methods.py
python3 proposed_method.py
```

## Running experiments

Quick smoke test (5 replications, about 30 seconds total):
```
python3 experiments.py --all --quick
python3 real_data_experiments.py --dataset both --quick
python3 theoretical_validation.py --all --quick
python3 plotting.py --all
```

Full paper experiments (30 replications, about 10 minutes total):
```
python3 experiments.py --all
python3 real_data_experiments.py --dataset both
python3 theoretical_validation.py --all
python3 plotting.py --all
```

Or use the one-click script:
```
bash run_all.sh             # quick
bash run_all.sh --full      # full paper
```

## Main experiments

| Exp | Varies                     | Fixed                          | Purpose                 |
|-----|----------------------------|--------------------------------|-------------------------|
| 1   | Outlier fraction [0, 0.20] | Gaussian noise, ARX(2,2), n=500| Main robustness plot    |
| 2   | Outlier fraction [0, 0.20] | Student-t(3) noise             | Heavy-tailed variant    |
| 3   | Sample size n [100, 5000]  | 5% outliers                    | Convergence behaviour   |
| 4   | Outlier magnitude          | 5% outliers                    | Magnitude sensitivity   |
| 5   | Noise sigma                | 5% outliers                    | Noise-level robustness  |
| 6   | AR order p [1, 5]          | 5% outliers                    | Propagation effect      |

## Real-data experiments

- DaISy Dryer (hair-dryer SISO, about 1000 samples)
- DaISy pH (pH control process)
- Protocol: train on first half with injected outliers, test MSE on clean second half
- If download fails, uses synthetic fallback with similar statistics

## Theoretical validation

| Exp  | Verifies                                                    |
|------|-------------------------------------------------------------|
| TV-1 | log-log slope approx -1/2 on clean data; plateau under outliers |
| TV-2 | error grows as sqrt(d) with dimension d = p+q               |
| TV-3 | error grows linearly in sqrt(o/n)                           |

## Key empirical result

ARX(2,2), Gaussian noise, n = 500:

| Outlier frac | OLS   | LAD   | Huber-IRLS | Huber-Lasso | Alg I | Alg II |
|--------------|-------|-------|------------|-------------|-------|--------|
| 0%           | 0.015 | 0.016 | 0.016      | 0.089       | 0.048 | 0.048  |
| 2%           | 0.752 | 0.350 | 0.386      | 0.534       | 0.385 | 0.063  |
| 5%           | 0.779 | 0.489 | 0.754      | 0.746       | 0.722 | 0.129  |
| 10%          | 0.819 | 0.773 | 0.784      | 0.772       | 0.778 | 0.297  |
| 15%          | 0.864 | 0.789 | 0.793      | 0.780       | 0.786 | 0.361  |

Proposed Algorithm II is the only method that remains usable above 5%.

## Output figures

All saved as both EPS (for LaTeX) and PNG (for inspection):

- exp_1_err_vs_outlier_gaussian: main robustness plot
- exp_2_err_vs_outlier_studentt: Student-t variant
- exp_3_err_vs_samplesize: convergence with n
- exp_4_err_vs_magnitude: outlier magnitude sensitivity
- exp_5_err_vs_sigma: noise level sensitivity
- exp_6_outlier_propagation: effect of AR order
- tv_1_rate_vs_n: convergence rate
- tv_2_rate_vs_d: dimension scaling
- tv_3_rate_vs_sqrt_outlier: outlier-term scaling
- real_dryer_test_mse, real_ph_test_mse: DaISy results
