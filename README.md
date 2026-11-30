# Optimizing LLMs for Causality Assessment in Pharmacovigilance

**Developing a Performance Metric as Objective for Bayesian Hyperparameter Optimization**

Nicole Sonne Heckmann\*, Arnault-Quentin Vermillet\*, Søren Norlin Mølgaard, Manuela Del Castillo Suero, Lars Melskens, Gerard Ompad\*\*, Maurizio Sessa\*\*
<br>\*Equal contribution as first authors. \*\*Equal contribution as last authors.
<br>*Department of Drug Design and Pharmacology, University of Copenhagen · Novo Nordisk · Pfizer*

This repository contains the data, model outputs and code for the study. The manuscript is under revision at *Drug Safety* (DRSA-D-26-00933). **Every number in the revised manuscript that can be computed from stored model outputs is rebuilt by one command, offline, without an OpenAI API key.**

[![reproduce](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml/badge.svg)](https://github.com/mauriziosessaku/Developing-a-Performance-Metric-as-Objective-for-Bayesian-Hyperparameter-Optimization-/actions/workflows/reproduce.yml)

---

## What the study found (revised version)

- **No temperature effect.** Across a ten-point grid sweep, three Bayesian-optimization experiments and an independent TPE optimizer, agreement between GPT-5.2 and the expert reference did not vary systematically with temperature in [0, 2]. Category agreement ranged from 59% to 66% across ten fixed temperatures.
- **Baseline performance (T = 0, 723 cases).**
  - Question-level agreement was 63.9–100%. Question 5 (alternative causes) was 74.1% and question 10 (objective evidence) 65.4%.
  - Agreement on the overall causality category was 60.9%.
- **The rise from 45% to 72% in the EWACS optimization run was not a temperature effect.** In that run, each case was evaluated once, at the temperature proposed by the optimizer. Three things explain the difference:
  - The optimization prompt reworded the question 2 instruction (temporal plausibility). Under that wording, the model scored "do not know" when the dates did not establish the sequence of events, as the experts did.
  - The effect was the same at T < 0.1 and at T > 1.
  - The 100 cases (the first 100 cases of the analysis file) were not representative: baseline agreement in these cases was 45.0%, versus 63.4% in the other 623.
- **Choosing among temperature runs helps only when the expert answer is known.**
  - Reference-informed selection reaches 72% on the grid sample.
  - Label-free policies (a fixed temperature, a cross-validated global temperature, or a majority vote) reach 63–66%.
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

## Known limitations of this repository

- **Not yet included:** the R code for the FAERS download, stratified sampling and narrative construction, and the file of 5,534 assessed drug–event rows (`Cases_assessed.xlsx`) from which the 723 analysed cases were taken. See `docs/provenance.md`.
- **Not deposited:** the outputs of the CWCS re-runs (GP and TPE, the within-case experiment and the question 5-only experiment on 723 cases). Online Resource Figures S4–S8 and the CWCS rows of Table S6 are therefore produced only by the notebook.
- **Do not interpret `q*_likert`.** The `q*_likert` columns of the baseline files are LLM-as-judge ratings. In the notebook code that produced them, the judge did not receive the expert reasoning; see `data/README.md`.

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the article once published.

## Licence

Code: MIT (see `LICENSE`). Data and model outputs: CC BY 4.0. FAERS source data are in the public domain.

Contact: Maurizio Sessa, maurizio.sessa@sund.ku.dk
