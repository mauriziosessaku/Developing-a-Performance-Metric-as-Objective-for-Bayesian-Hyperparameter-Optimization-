# Optimizing LLMs for Causality Assessment in Pharmacovigilance

**Developing a Performance Metric as Objective for Bayesian Hyperparameter Optimization**

Nicole Sonne Heckmann\*, Arnault-Quentin Vermillet\*, Søren Norlin Mølgaard, Manuela Del Castillo Suero, Lars Melskens, Gerard Ompad\*\*, Maurizio Sessa\*\*
<br>\*Equal contribution as first authors. \*\*Equal contribution as last authors.
<br>*Department of Drug Design and Pharmacology, University of Copenhagen · Novo Nordisk · Pfizer*

This repository contains the data, model outputs and code for the study. The manuscript is under revision at *Drug Safety* (DRSA-D-26-00933).

**What one offline command rebuilds** (no OpenAI API key needed):
- the baseline agreement analyses;
- the IWAS and EWACS experiments;
- the phase 1 grid sweep;
- the analyses added in the revision, including the robustness analyses.

**What it does not rebuild:** the CWCS experiments reported in §3.4 and Online Resource Figures S4–S8, because their outputs are not deposited. See [Scope of the reproduction](#scope-of-the-reproduction).

[![reproduce](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml/badge.svg)](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml)

---

## What the study found (revised version)

1. **The metric-driven workflow identified the question that limited performance.** Bayesian optimization did not find a better temperature. The evaluation pipeline did, however, locate question 2 (temporal plausibility) as the main source of disagreement with the experts. With the revised prompt used in the optimization runs:
   - **Optimization subset (100 cases).**
     - Category agreement rose from 45.0% to 72.0%, and κ from 0.07 to 0.41.
     - Recall of Doubtful cases rose from 22.9% to 65.7%.
     - The EWACS run exceeded a constant "Possible" answer on the same cases (65.0%).
     - The change was the same at T < 0.1 and at T > 1.
   - **Grid sweep sample (100 cases, random draw with seed 42), both prompts at T = 0.**
     - κ rose from 0.08 to 0.14.
     - Recall of Doubtful cases rose from 15.8% to 42.1%.
     - Raw agreement rose from 60.0% to 64.0%.
   - **Caveats.** The revised prompt changed more than the question 2 wording. The randomly assigned optimization subset was also not representative: its baseline agreement was 45.0%, against 63.4% in the other 623 cases. The prompt effect therefore needs a controlled comparison.
2. **Temperature brought no systematic benefit, so a fixed setting suffices.** This held across a ten-point grid sweep, three Bayesian-optimization experiments and an independent TPE optimizer, for temperatures from 0 to 2. It does not prove that the effect is zero:
   - Across ten fixed temperatures on the same 100 cases, category agreement was 59–66% (Cochran's Q, p = 0.54).
   - Paired differences from T = 0 were −5 to +2 percentage points, with 95% CIs from −12 to +7.
   - Choosing among temperature runs reaches 72% only when the expert answer is known. Label-free policies (a fixed temperature, a cross-validated global temperature, or a majority vote) reach 63–66%.
3. **GPT-5.2 exceeded the biomedical LLMs of prior work on every Naranjo question.** Question-level agreement at T = 0 on the 723 cases was 63.9–100%: 74.1% for question 5 (alternative causes) and 65.4% for question 10 (objective evidence). With the baseline prompt, agreement on the overall causality category was modest:
   - 60.9% (κ = 0.09), below the 79.4% of a constant "Possible" answer in this imbalanced reference;
   - the constant answer, however, has κ = 0 and never identifies a Doubtful case;
   - chance-corrected and class-balanced metrics are in `results/robustness/`.
4. **EWACS is a workable Gaussian-process objective, and developing it showed that entropy is not importance.** EWACS (Entropy-Weighted Agreement and Cosine Similarity Score) concentrates the objective on the questions whose expert answers vary.
   - **Question 2 has low entropy but high influence.** It receives only 5.6% of the weight, because the experts almost always answered it the same way. Yet if the model had answered question 2 as the experts did, 35% of its category errors would have been resolved (60.9% → 74.7%).
   - **Questions 5 and 10 have high entropy but little influence.** Giving the expert answers on these two questions, which carry 87.5% of the weight, would raise agreement only to 64.9%.
   - **Correcting question 10 alone would lower agreement,** because its errors offset those of question 2.
   - **Reasoning cosine similarity is a semantic measure, not a logical one.** 27% of score-discordant question 5 pairs had cosines at or above the median of concordant pairs.
   - See `results/robustness/question_influence.csv` and manuscript §3.8 and Table 3.

## Reproduce the results (about one minute)

```bash
git clone https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-.git
cd Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-
python3.11 -m venv .venv && source .venv/bin/activate     # Python >= 3.11
make install      # pinned dependencies (requirements.txt) + this package
make reproduce    # rebuilds results/ from data/
make test         # checks data checksums and prompts, and that results/ is reproduced exactly
```

Without `make`: `pip install -r requirements.txt && pip install --no-deps -e . && python -m naranjo_bo.reproduce`.

The same check runs on every push (GitHub Actions, `.github/workflows/reproduce.yml`).

### What is rebuilt, and where to find it

| Manuscript item | Output |
|---|---|
| Table 1 (entropy, agreement, κ) | `results/revision/results.json` (`BASE723_AGREE_Q*`, `BASE723_KAPPA_Q*`) |
| §3.2 baseline values (60.9%, totals, correlation) | `results/revision/results.json` (`BASE723_*`) |
| §3.3 WCS and IWAS values | `results/original/checks.csv` |
| §3.4 grid sweep, IWAS, Q5-only and EWACS experiments (β, p, χ², t-tests) | `results/original/checks.csv` |
| §3.5 and Table 2 (source of the 45% → 72% difference) | `results/revision/gain_decomposition.csv`, `runs_comparison.csv`, `results.json` |
| §3.6, Online Resource Tables S8–S9 (fixed temperatures, label-free policies, by category) | `results/revision/grid_by_temperature.csv`, `grid_by_category.csv`, `grid_best_of_k.csv` |
| §3.7, Online Resource Table S10 (cosine vs score concordance) | `results/revision/semantic_vs_logical.csv` |
| Online Resource Figure S9 | `results/figures/FigureS9_best_of_k.png` |
| Majority-class baseline, balanced accuracy, macro-F1, κ, confusion matrices, bootstrap CIs (Online Resource Tables S11–S12) | `results/robustness/classification_metrics.csv`, `confusion_matrices.csv`, `question_constant_baseline.csv` |
| Temperature effect with uncertainty: slope CIs, Cochran's Q, GEE, paired comparisons with T = 0 (Online Resource Table S13) | `results/robustness/temperature_inference.csv`, `grid_paired_vs_T0.csv` |
| §3.8 and Table 3: entropy weight versus influence of each question on the final classification | `results/robustness/question_influence.csv` |
| Quality control of every model-output file (missing, invalid or unparsed scores, API errors) | `results/robustness/output_qc.csv` |

`results/original/checks.csv` compares 82 values reported in the originally submitted manuscript with the values recomputed from the deposited files. 80 match. The two that differ:
- The 723-case category agreement had been reported as 45.0%, which is the value of the 100-case subset; the correct value is 60.9%.
- One standard deviation (0.3246) was reported as 0.324, a rounding difference.

The checks also record two definitions that the manuscript did not state explicitly:
- The "100-case pilot dataset" of §3.3 is the EWACS optimization run, and the IWAS values there (mean 0.771; r = 0.976 with EWACS) are computed over questions 5 and 10 only.
- The expert mean total of 2.51 includes question 1.

## Data

See [`data/README.md`](data/README.md) for the data dictionary, provenance and licence. In brief:

| Folder | Content |
|---|---|
| `data/cases/` | The 723 assessed cases: expert Naranjo scores and reasoning, FAERS fields, and the structured narrative given to the model. Also `corrections.csv`, two documented corrections of expert data-entry errors. |
| `data/model_outputs/` | Every GPT-5.2 run used in the paper: the baseline (723 cases, T = 0), the EWACS and IWAS optimization runs, and the phase 1 grid sweep (100 cases × 10 temperatures). |
| `data/faers/` | FAERS DEMO fields of the stratified extract from which the cases were drawn. |
| `data/MANIFEST.csv` | Row counts, SHA-256 checksums and the original working-file name of every deposited file. |

FAERS data are public (US FDA). MedDRA and WHO ATC files are not redistributed because of their licences.

## Regenerating model outputs (requires an OpenAI API key)

- **Baseline run:** `python scripts/generate_baseline.py --help`. This uses the Batch API with the verbatim prompts in `src/naranjo_bo/prompts.py`. Model outputs are not deterministic, and the `gpt-5.2` alias may point to a newer snapshot (the study used `gpt-5.2-2025-12-11`), so a rerun will not reproduce the stored outputs exactly. That is why the outputs are deposited.
- **Optimization experiments:** these are in `notebooks/naranjo_bo_pipeline.ipynb`.
- **Which code produced which file:** [`docs/provenance.md`](docs/provenance.md) maps each deposited output to the notebook cells that produced it and lists the steps whose code is not yet in this repository.

## Repository structure

```
data/                 deposited inputs and model outputs (see data/README.md)
src/naranjo_bo/       reproduction package
  data.py             loaders; applies data/cases/corrections.csv
  naranjo.py          Naranjo categories and totals (questions 2-10)
  metrics.py          WCS, IWAS, EWACS
  prompts.py          verbatim prompts, generated from the notebook by scripts/extract_prompts.py
  original.py         recomputes and checks the originally reported values
  revision.py         post hoc analyses added in the revision
  figures.py          Online Resource Figure S9
  reproduce.py        runs all of the above
scripts/              generate_baseline.py (API), extract_prompts.py, prepare_deposit.py
results/              outputs of `make reproduce` (committed; tests check they are reproduced exactly)
notebooks/            original analysis notebooks (model calls, Bayesian optimization, figures)
figures/              figures from the original submission
docs/provenance.md    which code produced which output; known gaps
tests/                pytest suite run by `make test` and by CI
```

## Scope of the reproduction

Rebuilt offline:
- Table 1 and Table 2;
- §3.2, §3.3 and §3.5–3.7;
- the grid-sweep, IWAS and EWACS results of §3.4;
- Online Resource Tables S8–S13 and Figure S9.

Not rebuilt offline:
- the CWCS experiments of §3.4: phase 2, the within-case experiment on 25 cases, the question 5-only experiment on 723 cases, and the GP and TPE re-runs;
- Online Resource Figures S4–S8 and the CWCS rows of Table S6.

The code for these is in the notebook, but their outputs are not deposited. The steps upstream of the deposited cases (FAERS processing, sampling, narrative construction) are not reproducible from this repository either; see below.

## Known limitations of this repository

- **Not yet included:** the R code for the FAERS download, stratified sampling and narrative construction, and the file of 5,534 assessed drug–event rows (`Cases_assessed.xlsx`) from which the 723 analysed cases were taken. See `docs/provenance.md`.
- **Not deposited:** the outputs of the CWCS re-runs (GP and TPE, the within-case experiment and the question 5-only experiment on 723 cases). Online Resource Figures S4–S8 and the CWCS rows of Table S6 are therefore produced only by the notebook.
- **Do not interpret `q*_likert`.** The `q*_likert` columns of the baseline files are LLM-as-judge ratings. In the notebook code that produced them, the judge did not receive the expert reasoning; see `data/README.md`.

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the article once published.

## Licence

Code: MIT (see `LICENSE`). Data and model outputs: CC BY 4.0. FAERS source data are in the public domain.

Contact: Maurizio Sessa, maurizio.sessa@sund.ku.dk
