# Revision analyses: summary
Entropy weights (bits): Q2 0.077, Q3 0.079, Q4 0.015, Q5 0.751, Q6 0.000, Q7 0.000, Q8 0.000, Q9 0.000, Q10 0.445

## A. 723-case baseline (T = 0)
- Classification agreement, expert and LLM both summed over Q2-Q10: 60.9%
- Classification agreement, expert Result_Outcome vs LLM Q2-Q10: 61.8%
- Expert mean total Result_Final_Score: 2.51; Q2-Q10 sum: 2.29; LLM Q2-Q10: 2.88
- Pearson r (Q2-Q10 totals): 0.03 (p = 0.375)
- Expert categories (Q2-Q10): Doubtful 148, Possible 574, Probable 1, Definite 0
- Max expert Q2-Q10 total: 5.0
- Question agreement (%): Q2 63.9, Q3 87.1, Q4 98.8, Q5 74.1, Q6 98.8, Q7 100.0, Q8 100.0, Q9 100.0, Q10 65.4
- Category agreement if the model's Q2 equalled the expert's: 74.7%
- Q5 zeros: expert 1, LLM 0 (values expert -1, 0, 2; LLM -1, 2)

## E. Semantic vs logical agreement (baseline, N = 723)
| question   |   n |   cos_mean_agree |   cos_mean_disagree |   n_disagree |   auc_cos_for_score_agreement |   pct_discordant_with_cos_ge_median_concordant |   spearman_cos_likert |   likert_mean |   pct_discordant_likert_ge4 |
|:-----------|----:|-----------------:|--------------------:|-------------:|------------------------------:|-----------------------------------------------:|----------------------:|--------------:|----------------------------:|
| Q2         | 723 |            0.675 |               0.371 |          261 |                         0.993 |                                          0     |                 0.083 |         4.462 |                       0.954 |
| Q3         | 723 |            0.57  |               0.326 |           93 |                         0.993 |                                          0.011 |                 0.021 |         4.553 |                       1     |
| Q4         | 723 |            0.565 |               0.392 |            9 |                         0.977 |                                          0     |                -0.006 |         4.932 |                       1     |
| Q5         | 723 |            0.561 |               0.453 |          187 |                         0.724 |                                          0.273 |                 0.102 |         4.517 |                       0.995 |
| Q6         | 723 |            0.69  |               0.678 |            9 |                         0.608 |                                          0.333 |                 0.133 |         4.947 |                       1     |
| Q7         | 723 |            0.412 |             nan     |            0 |                       nan     |                                        nan     |                 0.014 |         4.928 |                     nan     |
| Q8         | 723 |            0.645 |             nan     |            0 |                       nan     |                                        nan     |                 0.099 |         4.968 |                     nan     |
| Q9         | 723 |            0.65  |             nan     |            0 |                       nan     |                                        nan     |                 0.114 |         4.876 |                     nan     |
| Q10        | 723 |            0.498 |               0.419 |          250 |                         0.822 |                                          0.084 |                 0.276 |         4.734 |                       0.92  |
- Spearman EWACS vs mean Likert (Q5, Q10): 0.18

## D. EWACS 100-case file
- Agreement 72.0% (N = 100); baseline same cases 45.0%
- Selected T < 0.1: 45 cases (68.9% correct); T > 1.0: 50 (74.0%)
- Near-zero-T EWACS runs with same class as baseline batch: 46.7%

## G. Where the EWACS-run gain comes from (same 100 cases)
| question   |   agree_expert_baseline |   agree_expert_ewacs_run |   category_agree_baseline_plus_this_q_from_ewacs_run |   category_agree_ewacs_run_with_this_q_from_baseline |
|:-----------|------------------------:|-------------------------:|-----------------------------------------------------:|-----------------------------------------------------:|
| Q2         |                    0.46 |                     0.84 |                                                 0.66 |                                                 0.44 |
| Q3         |                    0.83 |                     0.96 |                                                 0.46 |                                                 0.67 |
| Q4         |                    1    |                     1    |                                                 0.45 |                                                 0.72 |
| Q5         |                    0.7  |                     0.7  |                                                 0.44 |                                                 0.68 |
| Q6         |                    0.97 |                     1    |                                                 0.45 |                                                 0.73 |
| Q7         |                    1    |                     1    |                                                 0.45 |                                                 0.72 |
| Q8         |                    1    |                     1    |                                                 0.45 |                                                 0.72 |
| Q9         |                    1    |                     1    |                                                 0.45 |                                                 0.72 |
| Q10        |                    0.83 |                     0.89 |                                                 0.42 |                                                 0.72 |
- Q2 transitions baseline->EWACS run: {(0, 0): 46, (2, 0): 38, (2, 2): 16}
- Q2 scored 0 by the model: T<0.1 42.2% -> 82.2%; T>1 48.0% -> 86.0% (experts: 100.0%)
- Category agreement: T<0.1 37.8% -> 68.9%; T>1 50.0% -> 74.0%
- Subset representativeness: baseline agreement other 623 cases 63.4%; Doubtful 35.0% in subset vs 20.5% overall; hypergeometric P(subset agreement this low | random draw) = 4.0e-04

## H. Phase 1 grid sweep (Q2, Q5, Q10 regenerated with the optimization prompt; other questions from baseline)
- 100 cases x 10 temperatures; baseline (same cases) category agreement 60.0%, baseline Q2=0 share 62.0%, Doubtful 19.0%
|   temperature |   category_agreement |   q2_zero |   mean_iwas |   q5_agree |   q10_agree |
|--------------:|---------------------:|----------:|------------:|-----------:|------------:|
|         0     |                 0.64 |      0.89 |       0.67  |       0.63 |        0.84 |
|         0.222 |                 0.64 |      0.88 |       0.68  |       0.65 |        0.84 |
|         0.444 |                 0.66 |      0.89 |       0.695 |       0.67 |        0.85 |
|         0.667 |                 0.63 |      0.88 |       0.678 |       0.64 |        0.85 |
|         0.889 |                 0.62 |      0.87 |       0.677 |       0.64 |        0.85 |
|         1.111 |                 0.63 |      0.86 |       0.677 |       0.64 |        0.85 |
|         1.333 |                 0.63 |      0.87 |       0.662 |       0.63 |        0.82 |
|         1.556 |                 0.62 |      0.87 |       0.677 |       0.64 |        0.85 |
|         1.778 |                 0.65 |      0.84 |       0.681 |       0.65 |        0.85 |
|         2     |                 0.59 |      0.87 |       0.648 |       0.61 |        0.81 |
- Fixed temperature: mean 63.1% (range 59.0-66.0), T=0 64.0%; Spearman -0.51 (p = 0.130)
- Global T by CV (IWAS): 66.0%; majority vote 64.0% (T<=1: 64.0%)
- Reference-informed: best IWAS run 72.0%; any run correct 72.0%; best-of-1/3/5/10: 63.1/68.6/70.4/72.0%
- Category changes across T in 24.0% of cases; stable 88 (67.0%), unstable 12 (41.7%), AUC 0.54

| expert_category   |   n_cases |   baseline_agreement |   fixed_T_mean_agreement |   agreement_T_le_0.5 |   agreement_T_ge_1.5 |   pct_cases_class_changes_across_T |   mean_within_case_SD_total |   majority_vote_agreement |   reference_informed_iwas |
|:------------------|----------:|---------------------:|-------------------------:|---------------------:|---------------------:|-----------------------------------:|----------------------------:|--------------------------:|--------------------------:|
| Doubtful          |        19 |                0.158 |                    0.416 |                0.439 |                0.404 |                              0.211 |                       0.207 |                     0.421 |                     0.474 |
| Possible          |        81 |                0.704 |                    0.681 |                0.695 |                0.671 |                              0.247 |                       0.39  |                     0.691 |                     0.778 |

## I. Runs on the same 100 cases: which questions were regenerated, Q2 behaviour and category agreement
| run                   |   n_cases | questions_regenerated               |   q2_scored_0_pct |   q2_agree_pct |   q5_agree_pct |   q10_agree_pct |   category_agree_pct | temperature_range   |
|:----------------------|----------:|:------------------------------------|------------------:|---------------:|---------------:|----------------:|---------------------:|:--------------------|
| baseline              |       100 | none                                |                46 |             46 |             70 |              83 |                   45 | 0.00-0.00           |
| iwas_bo_q5_100        |       100 | Q5                                  |                46 |             46 |             67 |              83 |                   47 | 0.00-2.00           |
| iwas_bo_q10_100       |       100 | Q10                                 |                46 |             46 |             70 |              90 |                   42 | 0.00-2.00           |
| iwas_bo_q2_100        |       100 | Q2                                  |                82 |             82 |             70 |              83 |                   66 | 0.01-2.00           |
| iwas_bo_q2_q5_q10_100 |       100 | Q2, Q5, Q10                         |                84 |             84 |             69 |              90 |                   68 | 0.00-2.00           |
| ewacs_run             |       100 | Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10 |                84 |             84 |             70 |              89 |                   72 | 0.00-2.00           |
