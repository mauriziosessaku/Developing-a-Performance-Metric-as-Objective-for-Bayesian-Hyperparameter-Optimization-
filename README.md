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
- the post hoc analyses added in the revision.

**What it does not rebuild:** the CWCS experiments reported in §3.4 and Online Resource Figures S4–S8, because their outputs are not deposited. See [Scope of the reproduction](#scope-of-the-reproduction).

[![reproduce](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml/badge.svg)](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml)

---

## What the study found (revised version)

1. **GPT-5.2 at baseline (T = 0, 723 cases).** Agreement with the experts on individual Naranjo questions was 63.9–100%, including 74.1% for question 5 (alternative causes) and 65.4% for question 10 (objective evidence). These values are higher than those reported for biomedical LLMs in prior work. Agreement on the overall causality category was 60.9% (κ = 0.09). The experts classified 79.4% of cases as Possible, so a constant "Possible" answer would agree more often, although it would never identify a Doubtful case.
2. **Entropy identified the informative questions.** Questions 5 and 10 carry most of the information in the expert reference. Questions 6–9 carry none, because the experts gave every case the same score.
3. **No single temperature was optimal across cases.** Temperature had no systematic effect on agreement in any of the following:
   - the grid sweep: ten temperatures from 0 to 2 on the same 100 cases, with category agreement of 59–66%;
   - the IWAS and EWACS optimization runs (EWACS on temperature: β = 0.006, p = 0.895);
   - the CWCS re-runs with GP and TPE optimizers.

   **The best temperature may differ by case.** The answer for an individual case can change with temperature:
   - in the grid sweep, the causality category changed across temperatures in 24% of cases;
   - choosing for each case the run closest to the expert answer would give 72% agreement, against 59–66% at any fixed temperature.

   That choice needs the expert answer, so it is not yet operational, and part of the gain may reflect run-to-run variability. A fixed temperature is currently the practical choice; finding the best temperature for each case without the expert answer is a direction for future research.
4. **The rise from 45% to 72% cannot be attributed to temperature alone.** Category agreement was 72.0% in the EWACS optimization run, against 45.0% for the baseline run on the same 100 cases.
   - The gain was of similar size for the cases evaluated near T = 0 and those evaluated near T = 2: from 38% to 69%, and from 50% to 74%.
   - The two runs used identical prompts (`notebooks/ewacs_bo_run.ipynb`, cells 6 and 12) and were performed on the same day (6 May 2026), but through different API routes: the baseline was a Batch API job, while the EWACS run used direct calls.
   - The difference therefore likely reflects a difference between the two API routes, such as in the model version served under the `gpt-5.2` alias, in addition to any contribution of temperature.
5. **EWACS is a workable objective** for Gaussian-process Bayesian optimization of LLM hyperparameters on spontaneous reports.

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
| §3.2 baseline values (60.9%, totals, correlation; κ and the constant "Possible" answer) | `results/revision/results.json` (`BASE723_*`); `results/robustness/classification_metrics.csv` |
| §3.3 WCS and IWAS values | `results/original/checks.csv` |
| §3.4 grid sweep, IWAS, Q5-only and EWACS experiments (β, p, χ², t-tests) | `results/original/checks.csv` |
| §3.4 EWACS run vs. baseline by evaluated temperature (T < 0.1, T > 1.0) | `results/revision/results.json` (`EWACS_FILE_*`) |
| §3.4 question 2 agreement, baseline vs. EWACS run | `results/revision/gain_decomposition.csv` |
| §3.4 temperature sensitivity by expert category (grid sweep) | `results/revision/grid_by_category.csv` |
| §4.2 case-level temperature: category changes across temperatures (24%), best run per case (72.0%) vs. fixed temperatures (59–66%) | `results/revision/results.json` (`GRID_PCT_CASES_CLASS_CHANGES`, `GRID_ORACLE_CLASS_AGREE`, `GRID_FIXED_MIN`, `GRID_FIXED_MAX`); `results/revision/grid_by_temperature.csv` |
| §4.6 reasoning cosine vs. score concordance | `results/revision/semantic_vs_logical.csv` |
| Quality control of every model-output file (missing, invalid or unparsed scores, API errors) | `results/robustness/output_qc.csv` |

**Further analyses, not reported in the revised manuscript:**
- chance-corrected and class-balanced metrics with bootstrap CIs (`results/robustness/`);
- paired temperature analyses (`temperature_inference.csv`, `grid_paired_vs_T0.csv`);
- label-free selection policies and the best-of-k analysis (`results/revision/grid_*`, `results/figures/FigureS9_best_of_k.png`);
- the influence of each question on the final classification (`question_influence.csv`).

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

- **Baseline run:** `python scripts/generate_baseline.py --help`. This uses the Batch API with the verbatim prompts in `src/naranjo_bo/prompts.py`. Model outputs are not deterministic, and the `gpt-5.2` alias may point to a newer snapshot, so a rerun will not reproduce the stored outputs exactly. The deposited files do not record the snapshot that answered the baseline batch; a later run in the notebook (cell 69) reports `gpt-5.2-2025-12-11`. That is why the outputs are deposited.
- **Optimization experiments:**
  - The EWACS run is in `notebooks/ewacs_bo_run.ipynb`. Its printed log matches the deposited file for all 100 cases (case, temperature and EWACS value).
  - The CWCS re-runs are in `notebooks/naranjo_bo_pipeline.ipynb`.
  - The code for the IWAS runs and for the grid sweep is not available.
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
  figures.py          best-of-k figure (further analyses)
  reproduce.py        runs all of the above
scripts/              generate_baseline.py (API), extract_prompts.py, prepare_deposit.py
results/              outputs of `make reproduce` (committed; tests check they are reproduced exactly)
notebooks/            original analysis notebooks (model calls, EWACS run, CWCS re-runs, figures)
figures/              figures from the original submission
docs/provenance.md    which code produced which output; known gaps
tests/                pytest suite run by `make test` and by CI
```

## Scope of the reproduction

Rebuilt offline:
- Table 1;
- §3.2 and §3.3;
- the grid-sweep, IWAS and EWACS results of §3.4;
- the cosine analysis in §4.6.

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
