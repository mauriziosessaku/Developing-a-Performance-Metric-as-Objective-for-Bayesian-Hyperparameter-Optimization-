# Provenance: which code produced which file

The cell numbers refer to `notebooks/naranjo_bo_pipeline.ipynb`, counted from 0. Status:
- **in repo**: the code that produced the file is in this repository.
- **missing**: the code is not yet in the repository.
- **offline**: the step is rebuilt by `make reproduce`.

## Pipeline

| Step | Output | Code | Status |
|---|---|---|---|
| 1. FAERS 2025 Q1–Q2 download, deduplication, RxNorm/ATC and MedDRA mapping | merged FAERS tables | R (v4.5.1), described in manuscript Section 2.1 | missing |
| 2. Stratified sampling (ATC4 drug class × MedDRA HLGT) | `data/faers/demo_stratified_extract.csv.gz` (DEMO fields) | R | missing |
| 3. Structured narratives from FAERS fields | `narrative`, `narrative_clean` in `data/cases/cases_723.csv` | R | missing |
| 4. Expert assessments (SOP: manuscript Online Resource, Appendix 1) | `Cases_assessed.xlsx` (5,534 drug–event rows) | manual, consensus | file not deposited |
| 5. One drug–event pair per report; merge with narratives | `data/cases/cases_723.csv` | notebook cell 2 (`drop_duplicates('CASE_ID', keep='first')`) | in repo |
| 6. Baseline run, T = 0 (Batch API) and judge ratings | `data/model_outputs/baseline_T0_723.csv` | notebook cell 5; `scripts/generate_baseline.py` | in repo |
| 7. Reasoning cosine similarities, WCS | `baseline_T0_723_similarity.csv`, `baseline_T0_723_similarity_long.csv` | notebook cells 29–34 | in repo |
| 8. Phase 1 grid sweep (100 cases, seed 42 × 10 temperatures; Q2, Q5, Q10) | `iwas_grid_sweep_100x10.csv` | notebook cells 64–92 (grid runner). The IWAS columns of the deposited file come from the IWAS-era version of this code. | partly in repo |
| 9. IWAS Bayesian optimization (Q2/Q5/Q10; Q5; Q2; Q10) | `iwas_bo_*.csv` | GP functions in notebook cells 55/62. The IWAS objective loop is not in the notebook. | missing |
| 10. EWACS Bayesian optimization (pilot 25; run 100) | `ewacs_bo_pilot_25.csv`, `ewacs_bo_run_100.csv` | `notebooks/ewacs_bo_run.ipynb` (prompts: cell 6; loop: cell 12; run on the first 100 cases: cell 13). Its printed log matches `ewacs_bo_run_100.csv` for all 100 cases. The pilot code is not available. | run 100: in repo; pilot: missing |
| 11. CWCS re-runs: phase 2, within-case E1, Q5-only E2, GP and TPE on new data | `bo_cwcs_outputs/…` | notebook cells 112–171 | in repo; outputs not deposited |
| 12. Original results (Table 1, §3.2–3.4) | `results/original/` | `src/naranjo_bo/original.py` | offline |
| 13. Revision analyses (§3.2, §3.4, §4.6, and further analyses not reported in the manuscript) | `results/revision/`, `results/figures/` | `src/naranjo_bo/revision.py`, `figures.py` | offline |

## Prompts

`src/naranjo_bo/prompts.py` is generated from notebook cells 5 (baseline prompts and judge instruction) and 64 (shortened prompts and allowed scores) by `scripts/extract_prompts.py`. A test fails if the two differ.

- **Baseline prompts** (`BASELINE_PROMPTS`, `BASELINE_SYSTEM`, `BASELINE_USER`). Used by the baseline run and, verbatim, by the EWACS run (`notebooks/ewacs_bo_run.ipynb`, cells 6 and 12).
- **Shortened prompts** (`REVISED_PROMPTS`). Used by the CWCS re-runs in the main notebook (cells 64–171), which also add the allowed scores to the system message.
- **IWAS runs and grid sweep.** The prompt version is not documented, because their code is not available.

## Known issues found while preparing this repository

1. **Expert data-entry errors.** Question 2 was recorded as 1 in two cases; they are corrected in `data/cases/corrections.csv`.
2. **Judge ratings without the expert reasoning.** The judge ratings (`q*_likert`) were produced without the expert reasoning, because the code looked up `q{n}_reasoning` instead of `Q{n}_Reasoning` (cell 5, `parse_and_export_batch`).
3. **Unrepresentative optimization subset.** The 100-case optimization subset is the first 100 rows of the analysis file. According to the study protocol, cases were randomly assigned to their positions in this file. The subset nevertheless differs from the other cases in report age, follow-up versions and baseline agreement (see `data/README.md`).
4. **Totals including question 1.** The submitted manuscript reported the expert mean total including question 1 (`Result_Final_Score`), whereas the model's total excluded it. The revision uses questions 2–10 for both.
5. **Two IWAS definitions.** The "100-case pilot dataset" of manuscript §3.3 is the EWACS optimization run, and the IWAS values reported there (mean 0.771; r = 0.976 with EWACS) are computed over questions 5 and 10 only, whereas §2.5 and the t-tests of §3.4 weight all questions. See `results/original/checks.csv`.
6. **The baseline and the optimization runs used different API routes.**
   - The baseline (Batch API, T = 0) and the EWACS run (direct calls) used identical prompts and were performed on the same day (6 May 2026).
   - Their answers differ even at the same temperature: for example, curly quotation marks appear in none of the 6,507 baseline answers and in about half of the optimization-run answers.
   - The difference between the runs (45% vs. 72% on the same 100 cases) therefore likely reflects a difference between the two API routes, such as in the model version served under the `gpt-5.2` alias, in addition to any contribution of temperature.
   - The deposited files do not record which model snapshot answered each run.
