import numpy as np
import pandas as pd

from naranjo_bo import metrics as M
from naranjo_bo.data import load
from naranjo_bo.naranjo import classify


def test_classify_thresholds():
    got = classify(pd.Series([-3, 0, 1, 4, 5, 8, 9]))
    assert list(got) == ["Doubtful", "Doubtful", "Possible", "Possible", "Probable", "Probable", "Definite"]


def test_ewacs_matches_stored_values():
    for name in ("ewacs_run", "ewacs_pilot"):
        d = load(name, corrected=False)
        assert np.max(np.abs(M.ewacs(d) - d["similarity"])) < 1e-6, name


def test_entropy_weights_match_table1():
    H = M.expert_entropy(load("baseline", corrected=False))
    assert H == M.STUDY_ENTROPY
    # the correction does not change the partition of question 2 scores, so the entropy is unchanged
    assert M.expert_entropy(load("baseline")) == M.STUDY_ENTROPY
