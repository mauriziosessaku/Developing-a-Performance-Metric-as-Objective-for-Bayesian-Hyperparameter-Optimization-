"""Convert the study's working files into the deposited CSV files under data/.

This script documents how the files in data/ were produced from the files used during the study.
It is not needed to reproduce the results; run it only to rebuild the deposit from the original
working files.

Usage:
    python scripts/prepare_deposit.py --src <folder with the original .xlsx/.csv files> --out data

Mapping (original working file -> deposited file) is defined in FILES below and recorded with SHA-256
checksums in data/MANIFEST.csv.
"""
import argparse
import hashlib
import os

import pandas as pd

# original file name -> (deposited path, description)
FILES = {
    "cases_with_narratives.xlsx": (
        "cases/cases_723.csv",
        "723 analysed cases: expert Naranjo scores and reasoning (one drug-event pair per case) merged with the "
        "FAERS fields and the structured narrative given to the model (narrative_clean)."),
    "naranjo_results_batch.xlsx": (
        "model_outputs/baseline_T0_723.csv",
        "Baseline run: GPT-5.2, T = 0, one Batch API request per case and question (Q2-Q10), plus the LLM-as-judge "
        "rating (q*_likert). Expert columns are copied from cases_with_narratives."),
    "df_with_similarity.xlsx": (
        "model_outputs/baseline_T0_723_similarity.csv",
        "Baseline run with reasoning cosine similarities (paraphrase-multilingual-mpnet-base-v2) and WCS components."),
    "naranjo_simdif_results.csv": (
        "model_outputs/baseline_T0_723_similarity_long.csv",
        "Baseline run, one row per case and question: cosine, dot product, Euclidean and Manhattan distances, rating."),
    "test_100_temp.xlsx": (
        "model_outputs/ewacs_bo_run_100.csv",
        "EWACS Bayesian-optimization run: first 100 cases of the analysis file (randomly assigned positions, per the study protocol), each evaluated once at the temperature "
        "proposed by the optimizer; all nine questions regenerated with the baseline prompts (notebooks/ewacs_bo_run.ipynb)."),
    "test_25_temp.xlsx": (
        "model_outputs/ewacs_bo_pilot_25.csv",
        "EWACS pilot run on 25 cases (same layout as ewacs_bo_run_100)."),
    "phase1_grid_sweep.xlsx": (
        "model_outputs/iwas_grid_sweep_100x10.csv",
        "Phase 1 grid sweep: 100 cases (random sample, seed 42) x 10 temperatures in [0, 2]; Q2, Q5 and Q10 "
        "regenerated (prompt version not documented), other questions from the baseline run."),
    "q2_5_10_iwas.xlsx": (
        "model_outputs/iwas_bo_q2_q5_q10_100.csv",
        "IWAS Bayesian-optimization run on Q2, Q5 and Q10 (same 100 cases as the EWACS run)."),
    "q5_iwas_1.xlsx": (
        "model_outputs/iwas_bo_q5_100.csv",
        "IWAS Bayesian-optimization run on Q5 only (same 100 cases)."),
    "q2_iwas_2.xlsx": (
        "model_outputs/iwas_bo_q2_100.csv",
        "IWAS Bayesian-optimization run on Q2 only (same 100 cases; development run)."),
    "q10_iwas_1.xlsx": (
        "model_outputs/iwas_bo_q10_100.csv",
        "IWAS Bayesian-optimization run on Q10 only (same 100 cases; development run)."),
    "overall.xlsx": (
        "faers/demo_stratified_extract.csv.gz",
        "FAERS DEMO fields for the stratified extract from which the assessed cases were drawn."),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rows = []
    for name, (dest, desc) in FILES.items():
        src = os.path.join(a.src, name)
        if not os.path.exists(src):
            print(f"missing: {src}")
            continue
        df = read(src)
        out = os.path.join(a.out, dest)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        comp = {"method": "gzip", "mtime": 0} if out.endswith(".gz") else None
        df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n", compression=comp)
        rows.append({"file": dest, "rows": len(df), "columns": df.shape[1], "source_file": name,
                     "source_sha256": sha256(src), "sha256": sha256(out), "description": desc})
        print(f"{name} -> {dest} ({len(df)} rows)")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "MANIFEST.csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
