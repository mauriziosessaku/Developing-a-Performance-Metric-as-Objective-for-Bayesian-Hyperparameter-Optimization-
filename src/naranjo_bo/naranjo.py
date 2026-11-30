"""Naranjo algorithm helpers. Totals are summed over questions 2-10 for both the experts and the model,
because question 1 was not submitted to the model."""
import numpy as np
import pandas as pd

QUESTIONS = list(range(2, 11))
CATEGORIES = ["Doubtful", "Possible", "Probable", "Definite"]


def expert_cols(questions=QUESTIONS):
    return [f"Q{q}_Score" for q in questions]


def llm_cols(questions=QUESTIONS):
    return [f"q{q}_score" for q in questions]


def classify(total):
    """Naranjo category from a total score: <=0 Doubtful, 1-4 Possible, 5-8 Probable, >=9 Definite."""
    t = np.asarray(total, dtype=float)
    out = np.select([t <= 0, t <= 4, t <= 8], CATEGORIES[:3], default=CATEGORIES[3]).astype(object)
    out[np.isnan(t)] = None
    return pd.Series(out, index=total.index if isinstance(total, pd.Series) else None)


def totals(df, questions=QUESTIONS):
    """Return (expert_total, llm_total) summed over the given questions.

    A total is missing (NaN) unless every question has a score, so that an incomplete answer set never receives a
    causality category."""
    n = len(questions)
    return (df[expert_cols(questions)].sum(axis=1, min_count=n),
            df[llm_cols(questions)].sum(axis=1, min_count=n))


def category_agreement(df, questions=QUESTIONS):
    """Proportion of cases whose categories agree, among cases with complete answer sets (as in naranjo_bo.revision).
    The number of incomplete cases in every deposited file is reported by naranjo_bo.robustness (output QC)."""
    e, m = totals(df, questions)
    ok = e.notna() & m.notna()
    return (classify(e[ok]) == classify(m[ok])).mean()
