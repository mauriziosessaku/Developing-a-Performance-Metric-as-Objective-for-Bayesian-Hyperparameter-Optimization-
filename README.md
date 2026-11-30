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

- **No evidence of a systematic temperature effect.** Across a ten-point grid sweep, three Bayesian-optimization experiments and an independent TPE optimizer, agreement between GPT-5.2 and the expert reference showed no systematic variation with temperature in [0, 2]. This does not prove that the effect is zero:
  - Across ten fixed temperatures applied to the same 100 cases, category agreement was 59–66% (Cochran's Q, p = 0.54).
  - Paired differences from T = 0 ranged from −5 to +2 percentage points.
  - Their 95% CIs extended from −12 to +7 percentage points.
- **Baseline performance (T = 0, 723 cases).**
  - Question-level agreement was 63.9–100%. Question 5 (alternative causes) was 74.1% and question 10 (objective evidence) 65.4%.
  - Agreement on the overall causality category was 60.9% (κ = 0.09).
  - The reference is dominated by one category (79.4% Possible), so raw agreement must be read against chance-corrected and class-balanced metrics. A constant answer of "Possible" agrees on 79.4% of cases, but its κ is 0 and it never identifies a Doubtful case. See `results/robustness/`.
- **The rise from 45% to 72% in the EWACS optimization run was not a temperature effect.** In that run, each case was evaluated once, at the temperature proposed by the optimizer. Post hoc decomposition attributes the difference to question 2 (temporal plausibility):
  - The prompt used in the optimization runs differed from the baseline prompt in several respects, including a reworded question 2 instruction. Under that prompt, the model scored "do not know" when the dates did not establish the sequence of events, as the experts did. The design cannot separate the rewording from the other prompt changes; that needs a controlled comparison.
  - The effect was the same at T < 0.1 and at T > 1.
  - The 100 randomly assigned cases were not representative: baseline agreement in these cases was 45.0%, versus 63.4% in the other 623.
- **Choosing among temperature runs helps only when the expert answer is known.**
  - Reference-informed selection reaches 72% on the grid sample.
  - Label-free policies (a fixed temperature, a cross-validated global temperature, or a majority vote) reach 63–66%.
- **Entropy is not importance.** Entropy weighting gives question 2 only 5.6% of the weight, because the experts almost always answered it the same way. Yet if the model had answered question 2 as the experts did, 35% of its category errors would have been resolved (60.9% → 74.7%). Giving the expert answers on questions 5 and 10, which carry 87.5% of the weight, would have raised agreement only to 64.9%. Correcting question 10 alone would have lowered agreement, because its errors offset those of question 2. Entropy measures how variable the reference is, not how much a question matters for the final classification. See `results/robustness/question_influence.csv` and manuscript §3.8 and Table 3.
- **Metric development.** EWACS (Entropy-Weighted Agreement and Cosine Similarity Score) concentrates the objective on the informative Naranjo questions (5 and 10) and is a suitable Gaussian-process objective. Reasoning cosine similarity is a semantic, not a logical, measure: 27% of score-discordant question 5 pairs had cosines at or above the median of concordant pairs.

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
