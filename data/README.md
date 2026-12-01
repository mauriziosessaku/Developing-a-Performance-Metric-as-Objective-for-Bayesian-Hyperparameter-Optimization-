# Data

All files are UTF-8 CSV. Row counts, SHA-256 checksums and the name of the working file each one was converted from are listed in `MANIFEST.csv`; `scripts/prepare_deposit.py` documents the conversion. `make test` verifies the checksums.

## Unit of analysis

One **case** is one FAERS report (`CASE_ID` = FAERS `primaryid`) and **one drug–event pair** within it (`Drug_Name`, `PT`). The experts assessed every suspect drug–event pair of a report. The analysis kept the first assessed pair of each report, giving 723 cases.

## Files

### `cases/cases_723.csv` (723 rows): expert reference and model input

| Columns | Content |
|---|---|
| `id` | Row number of the drug–event pair in the experts' assessment file (assessment order). |
| `CASE_ID`, `Drug_Name`, `PT` | FAERS primaryid; suspect drug; MedDRA preferred term of the event. |
| `Q1_Score` … `Q10_Score`, `Q1_Reasoning` … `Q10_Reasoning` | Consensus Naranjo score and written reasoning for each question. |
| `Result_Final_Score`, `Result_Outcome` | Total of **questions 1–10** and its category, as recorded by the experts. The analyses use totals over questions 2–10, because question 1 was not given to the model. |
| `primaryid` … `occr_country`, `pt`, `indi_pt` | FAERS fields (DRUG, DEMO, REAC, INDI tables), named as in the FAERS ASCII files. |
| `narrative`, `narrative_clean` | Structured case narrative built from the FAERS fields. `narrative_clean` is the text given to the model. |

Expert assessments: four assessors (three MSc candidates and a physician), at least two per case, with discrepancies resolved by consensus; September 2025 – June 2026. See the manuscript, Section 2.2.

### `cases/corrections.csv`: corrections to the expert reference

There are two data-entry errors in the recorded labels: question 2 is scored 1, which is not a valid Naranjo score. The reasoning in both cases states "Yes", which scores +2. The code applies the corrections by default (`naranjo_bo.data.apply_corrections`). The original-results check (`naranjo_bo.original`) uses the labels as recorded, because that is what the submitted manuscript used. The corrections leave the entropy weights and the 723-case category agreement unchanged.

### `model_outputs/`: GPT-5.2 outputs

Each file contains the expert columns above, merged with the model's columns: `q{n}_score` and `q{n}_reasoning` for questions 2–10.

**Unparsed replies.** In the study code, a baseline reply without a parsable score was stored as 0, which in the Naranjo algorithm means "do not know"; in the optimization runs it was stored as missing. Checks on the deposited files (`results/robustness/output_qc.csv`) found:
- no missing scores;
- no scores outside the allowed set;
- no API-error text;
- no stored reasoning carrying an unparsed score field.

Whether any stored 0 in the baseline came from an unparsed reply can only be settled from the raw Batch API output (`batch_output.jsonl`), which is not deposited. `scripts/generate_baseline.py` now stores such replies as missing.

| File | Rows | Run |
|---|---|---|
| `baseline_T0_723.csv` | 723 | Baseline: T = 0, Batch API (`/v1/chat/completions`), one request per case and question, verbatim prompts in `src/naranjo_bo/prompts.py` (`BASELINE_*`). |
| `baseline_T0_723_similarity.csv` | 723 | As above, plus the reasoning cosine similarity per question (`q{n}_cosine`; sentence encoder `paraphrase-multilingual-mpnet-base-v2`), agreement indicators and WCS components (`q{n}_wcosine`, `similarity` = WCS). |
| `baseline_T0_723_similarity_long.csv` | 6,507 | One row per case (`id`) and question: cosine, dot product, Euclidean and Manhattan distances, score difference, judge rating. |
| `ewacs_bo_run_100.csv` | 100 | EWACS Bayesian-optimization run. Each case was evaluated once, at the temperature proposed by the optimizer (`temperature`). All nine questions were regenerated with the baseline prompts (`BASELINE_PROMPTS`), by direct API calls; code and run log in `notebooks/ewacs_bo_run.ipynb`. `{n}_ewacs` holds the per-question terms and `similarity` holds EWACS. |
| `ewacs_bo_pilot_25.csv` | 25 | EWACS pilot run, same layout. The code for this run is not available. |
| `iwas_bo_q2_q5_q10_100.csv` | 100 | IWAS optimization run on questions 2, 5 and 10. Only these questions were regenerated; the others are copied from the baseline. `iwas` holds the objective; `q{n}_entropy_weight` and `q{n}_iwas_contrib` hold its terms. |
| `iwas_bo_q5_100.csv`, `iwas_bo_q2_100.csv`, `iwas_bo_q10_100.csv` | 100 each | IWAS runs regenerating only question 5, question 2 or question 10. The question 2 and question 10 runs were development runs. The code for the IWAS runs is not available. |
| `iwas_grid_sweep_100x10.csv` | 1,000 | Phase 1 grid sweep: 100 cases × 10 temperatures (0 to 2). Questions 2, 5 and 10 were regenerated; the other questions come from the baseline. The grid runner in the notebook (cells 64–92) uses the shortened prompts of cell 64, but the deposited file comes from an earlier version of that code, which is not available, so the prompt version of this run is not documented. |

**Case selection for the 100-case runs.**
- The EWACS and IWAS optimization runs used the **first 100 cases of the analysis file**. According to the study protocol, cases were randomly assigned to their positions in this file, so this subset is a random sample. It nevertheless differs from the remaining cases: its reports were older (51% first received by the FDA before 2020, against 4.8%) and had more follow-up versions, and the model's baseline agreement on them was lower (45.0% against 63.4%). In the deposited file, the order of cases is also correlated with the date of first FDA receipt (Spearman ρ = 0.54 within the first assessment batch).
- The grid sweep used a random sample (`DataFrame.sample(n=100, random_state=42)`); 18 of its cases overlap with the optimization subset.

**The `q{n}_likert` columns should not be interpreted.** These columns hold a 1–5 rating of reasoning alignment produced by GPT-5.2 used as a judge (instruction: `LIKERT_INSTRUCTION`). In the notebook code that produced the ratings (`parse_and_export_batch`, cell 5), the expert reasoning was looked up as `q{n}_reasoning`, but the column is named `Q{n}_Reasoning`. The judge therefore received the placeholder "No expert data provided." instead of the expert's reasoning. The ratings are kept because they are part of the stored output.

### `faers/demo_stratified_extract.csv.gz` (55,133 rows)

FAERS DEMO fields (one row per primaryid) for the stratified extract of 2025 Q1–Q2 reports from which the assessed cases were drawn. All 723 cases are included. The manuscript reports 55,177 reports for this extract; the 44-report difference has not been resolved.

## Not included

- **FAERS quarterly ASCII files.** These are public: https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html
- **MedDRA and WHO ATC terminology.** These are licensed: https://www.meddra.org, https://atcddd.fhi.no
- **The assessment file of 5,534 drug–event rows** from which the 723 cases were taken (`Cases_assessed.xlsx`), and the pre-consensus assessment forms.
- **The outputs of the CWCS re-runs:** GP and TPE runs on the 100 cases, the within-case experiment on 25 cases, and the question 5-only experiment on 723 cases.

## Licence

The expert reference labels and the model outputs are released under CC BY 4.0. FAERS data are in the public domain. Model outputs were generated with the OpenAI API, whose terms assign ownership of outputs to the user.
