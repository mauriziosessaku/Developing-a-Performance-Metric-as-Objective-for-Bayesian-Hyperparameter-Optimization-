# Robustness analyses

## A. Classification performance
| dataset                   | predictor                                                  |   accuracy |   balanced_accuracy |   macro_f1 |   kappa |   weighted_kappa |
|:--------------------------|:-----------------------------------------------------------|-----------:|--------------------:|-----------:|--------:|-----------------:|
| 723 cases                 | GPT-5.2 baseline (T = 0)                                   |     0.6086 |              0.4435 |     0.4951 |  0.0868 |           0.0508 |
| 723 cases                 | Always 'Possible'                                          |     0.7939 |              0.5    |     0.4426 |  0      |           0      |
| Optimization subset (100) | GPT-5.2 baseline (T = 0)                                   |     0.45   |              0.3989 |     0.4725 |  0.0686 |           0.0987 |
| Optimization subset (100) | EWACS run                                                  |     0.72   |              0.7055 |     0.7128 |  0.4136 |           0.4262 |
| Optimization subset (100) | Always 'Possible'                                          |     0.65   |              0.5    |     0.3939 |  0      |           0      |
| Grid sweep sample (100)   | GPT-5.2 baseline run (T = 0)                               |     0.6    |              0.4308 |     0.4937 |  0.0783 |           0.0617 |
| Grid sweep sample (100)   | Fixed T = 0.00                                             |     0.64   |              0.5562 |     0.5468 |  0.1357 |           0.108  |
| Grid sweep sample (100)   | Majority vote across temperatures                          |     0.64   |              0.5562 |     0.5502 |  0.1396 |           0.1159 |
| Grid sweep sample (100)   | Cross-validated global temperature                         |     0.66   |              0.5686 |     0.5648 |  0.1752 |           0.1265 |
| Grid sweep sample (100)   | Cross-validated global temperature (fold-specific weights) |     0.66   |              0.5686 |     0.5648 |  0.1752 |           0.1265 |
| Grid sweep sample (100)   | Reference-informed: highest-IWAS run                       |     0.72   |              0.6257 |     0.6238 |  0.2618 |           0.2284 |
| Grid sweep sample (100)   | Always 'Possible'                                          |     0.81   |              0.5    |     0.4475 |  0      |           0      |

## B. Temperature effect
| analysis                                                     |   estimate |    ci_lo |    ci_hi |      p | unit                           |
|:-------------------------------------------------------------|-----------:|---------:|---------:|-------:|:-------------------------------|
| EWACS run: EWACS ~ T (OLS)                                   |     0.0061 |  -0.0857 |   0.0979 | 0.8952 | per 1.0 temperature            |
| EWACS run: category agreement ~ T (linear probability)       |     0.0193 |  -0.0749 |   0.1134 | 0.6859 | per 1.0 temperature            |
| iwas_q2_q5_q10: IWAS ~ T (OLS)                               |     0.0008 |  -0.0976 |   0.0993 | 0.9868 | per 1.0 temperature            |
| iwas_q5: IWAS ~ T (OLS)                                      |     0.0434 |  -0.0418 |   0.1286 | 0.3146 | per 1.0 temperature            |
| Grid: Cochran's Q across 10 temperatures (paired)            |     7.9383 | nan      | nan      | 0.5404 | chi-square, df = 9             |
| Grid: category agreement ~ T (GEE, exchangeable within case) |    -0.0155 |  -0.039  |   0.0079 | 0.1938 | proportion per 1.0 temperature |
| Grid: IWAS ~ T, mean of per-case slopes (two-stage)          |    -0.0089 |  -0.0234 |   0.0057 | 0.2284 | IWAS per 1.0 temperature       |

|   temperature |   agreement |   difference_vs_T0 |   ci_lo |   ci_hi |   mcnemar_exact_p |   iwas |   iwas_diff_vs_T0 |   iwas_ci_lo |   iwas_ci_hi |
|--------------:|------------:|-------------------:|--------:|--------:|------------------:|-------:|------------------:|-------------:|-------------:|
|         0.222 |        0.64 |               0    |   -0.06 |    0.06 |             1     |  0.68  |             0.01  |       -0.021 |        0.041 |
|         0.444 |        0.66 |               0.02 |   -0.02 |    0.06 |             0.625 |  0.695 |             0.025 |        0     |        0.054 |
|         0.667 |        0.63 |              -0.01 |   -0.06 |    0.03 |             1     |  0.678 |             0.008 |       -0.017 |        0.034 |
|         0.889 |        0.62 |              -0.02 |   -0.08 |    0.03 |             0.727 |  0.677 |             0.008 |       -0.027 |        0.041 |
|         1.111 |        0.63 |              -0.01 |   -0.07 |    0.05 |             1     |  0.677 |             0.007 |       -0.024 |        0.04  |
|         1.333 |        0.63 |              -0.01 |   -0.07 |    0.04 |             1     |  0.662 |            -0.008 |       -0.043 |        0.024 |
|         1.556 |        0.62 |              -0.02 |   -0.08 |    0.04 |             0.727 |  0.677 |             0.008 |       -0.026 |        0.041 |
|         1.778 |        0.65 |               0.01 |   -0.05 |    0.07 |             1     |  0.681 |             0.011 |       -0.022 |        0.047 |
|         2     |        0.59 |              -0.05 |   -0.12 |    0.01 |             0.227 |  0.648 |            -0.022 |       -0.064 |        0.019 |

## D. Output quality control (all files)
- 14232 scores: missing 0, not allowed 0, API-error text 0, 'Score:' field inside the stored reasoning 5 (all hypothetical statements on inspection; see output_qc docstring)
