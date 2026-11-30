"""Optimization metrics (manuscript Section 2.5).

Notation: a_q = 1 if the model's score equals the expert score for question q, else 0; cos_q is the cosine
similarity between the sentence embeddings of the model's and the expert's reasoning for question q
(paraphrase-multilingual-mpnet-base-v2). The manuscript writes the penalty as (1 - a_q)/2 with a_q in {+1, -1};
with a_q in {1, 0}, as here, the same penalty is (1 - a_q): 0 on agreement and 1 on disagreement.

    WCS   = mean_q [cos_q - (1 - a_q)]                       (equal weights over Q2-Q10)
    IWAS  = sum_q a_q * H(q) / sum_j H(j)                     (entropy-weighted binary agreement)
    EWACS = sum_q H(q) * [cos_q - (1 - a_q)]                  (raw-entropy weights)

H(q) is the Shannon entropy (bits) of the expert score distribution for question q over the 723 cases.
CWCS is implemented in notebooks/naranjo_bo_pipeline.ipynb (cell 45); no CWCS outputs are deposited.
"""
import numpy as np
import pandas as pd
from scipy.stats import entropy as _entropy

from .naranjo import QUESTIONS

# Entropy weights used in the study (Table 1), computed from the recorded expert labels of the 723 cases.
STUDY_ENTROPY = {2: 0.077, 3: 0.079, 4: 0.015, 5: 0.751, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.445}


def expert_entropy(df, questions=QUESTIONS, rounding=3):
    """Shannon entropy (bits) of the expert score distribution for each question."""
    out = {}
    for q in questions:
        p = df[f"Q{q}_Score"].dropna().value_counts(normalize=True)
        out[q] = round(float(_entropy(p, base=2)), rounding) if rounding is not None else float(_entropy(p, base=2))
    return out


def agreement(df, q):
    return (df[f"Q{q}_Score"] == df[f"q{q}_score"]).astype(float)


def wcs(df, questions=QUESTIONS):
    return np.mean([df[f"q{q}_cosine"] - (1 - agreement(df, q)) for q in questions], axis=0)


def iwas(df, H=STUDY_ENTROPY, questions=QUESTIONS):
    Hs = sum(H[q] for q in questions)
    return sum(agreement(df, q) * H[q] / Hs for q in questions)


def ewacs(df, H=STUDY_ENTROPY, questions=QUESTIONS):
    return sum(H[q] * (df[f"q{q}_cosine"] - (1 - agreement(df, q))) for q in questions)


def ewacs_components(df, H=STUDY_ENTROPY, questions=QUESTIONS):
    return pd.DataFrame({f"{q}_ewacs": H[q] * (df[f"q{q}_cosine"] - (1 - agreement(df, q))) for q in questions})
