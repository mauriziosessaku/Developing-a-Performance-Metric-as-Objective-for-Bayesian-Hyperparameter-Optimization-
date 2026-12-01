# Notebooks

These are the original analysis notebooks, kept unchanged as the record of how the model outputs were generated:

- `naranjo_bo_pipeline.ipynb` covers model calls, similarity scoring, Gaussian-process and TPE optimization, and the figures of the original submission. It was run in Google Colab.
- `ewacs_bo_run.ipynb` is the EWACS Bayesian-optimization run on the first 100 cases (`data/model_outputs/ewacs_bo_run_100.csv`). The API key has been removed and the figure outputs stripped; the printed log is kept.
- `anisotropy_diagnostic.ipynb` contains the embedding-anisotropy check (Online Resource, Figure S1).

To reproduce the results, run `make reproduce` at the repository root, which runs offline on the deposited files. The notebooks are only needed to regenerate model outputs; that requires an OpenAI API key.

See `../docs/provenance.md` for the cells that produced each deposited file.
