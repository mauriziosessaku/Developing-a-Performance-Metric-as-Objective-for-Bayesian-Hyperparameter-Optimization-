"""Paths to the deposited data and loaders that apply the documented label corrections."""
import os
import pathlib

import pandas as pd

ROOT = pathlib.Path(os.environ.get("NARANJO_BO_ROOT", pathlib.Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RESULTS = ROOT / "results"

FILES = {
    "cases": "cases/cases_723.csv",
    "baseline": "model_outputs/baseline_T0_723.csv",
    "similarity": "model_outputs/baseline_T0_723_similarity.csv",
    "similarity_long": "model_outputs/baseline_T0_723_similarity_long.csv",
    "ewacs_run": "model_outputs/ewacs_bo_run_100.csv",
    "ewacs_pilot": "model_outputs/ewacs_bo_pilot_25.csv",
    "grid": "model_outputs/iwas_grid_sweep_100x10.csv",
    "iwas_q2_q5_q10": "model_outputs/iwas_bo_q2_q5_q10_100.csv",
    "iwas_q5": "model_outputs/iwas_bo_q5_100.csv",
    "iwas_q2": "model_outputs/iwas_bo_q2_100.csv",
    "iwas_q10": "model_outputs/iwas_bo_q10_100.csv",
    "demo": "faers/demo_stratified_extract.csv.gz",
    "corrections": "cases/corrections.csv",
}


def path(name):
    return DATA / FILES[name]


def corrections():
    """Documented corrections to the expert reference (data/cases/corrections.csv)."""
    return pd.read_csv(path("corrections"))


def apply_corrections(df, corr=None):
    """Apply expert-label corrections to every expert score column (``Q{n}_Score``) present in df.

    The expert totals stored in the original files (Result_Final_Score, Result_Outcome) are left unchanged;
    the analyses recompute totals from the question scores.
    """
    corr = corrections() if corr is None else corr
    if "CASE_ID" not in df.columns or corr.empty:
        return df
    df = df.copy()
    for _, c in corr.iterrows():
        col = c["column"]
        if col in df.columns:
            m = df["CASE_ID"] == c["CASE_ID"]
            if m.any():
                df.loc[m, col] = c["corrected_value"]
    return df


def load(name, corrected=True):
    """Load a deposited table by short name (see FILES). Expert-label corrections are applied by default."""
    df = pd.read_csv(path(name), low_memory=False)
    return apply_corrections(df) if corrected else df


def read_any(p, corrected=True):
    """Read a CSV or Excel file given by path (used by the command-line tools)."""
    p = str(p)
    df = pd.read_csv(p, low_memory=False) if p.endswith((".csv", ".csv.gz")) else pd.read_excel(p)
    return apply_corrections(df) if corrected else df
