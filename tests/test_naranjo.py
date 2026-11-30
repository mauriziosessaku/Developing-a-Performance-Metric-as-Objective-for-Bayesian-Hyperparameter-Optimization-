import numpy as np
import pandas as pd

from naranjo_bo.naranjo import QUESTIONS, category_agreement, totals


def _frame(llm_q5=np.nan):
    row = {f"Q{q}_Score": 0 for q in QUESTIONS} | {f"q{q}_score": 0 for q in QUESTIONS}
    row["Q5_Score"], row["q5_score"] = 2, llm_q5
    return pd.DataFrame([row])


def test_incomplete_answer_set_has_no_total():
    e, m = totals(_frame())
    assert e.iloc[0] == 2 and np.isnan(m.iloc[0])


def test_incomplete_cases_excluded_from_agreement():
    df = pd.concat([_frame(2), _frame()], ignore_index=True)
    assert category_agreement(df) == 1.0
