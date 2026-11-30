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
    """Return (expert_total, llm_total) summed over the given questions."""
    return df[expert_cols(questions)].sum(axis=1), df[llm_cols(questions)].sum(axis=1)


def category_agreement(df, questions=QUESTIONS):
    e, m = totals(df, questions)
    return (classify(e) == classify(m)).mean()
