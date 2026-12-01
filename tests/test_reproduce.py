"""Rerun the offline analyses and compare with the committed outputs in results/."""
import json

import pandas as pd
import pytest

from naranjo_bo import original, revision, robustness
from naranjo_bo.data import RESULTS


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    original.main(["--out", str(out / "original")])
    revision.main(["--out", str(out / "revision")])
    robustness.main(["--out", str(out / "robustness")])
    return out


@pytest.mark.parametrize("rel", ["original/original_results.json", "revision/results.json", "robustness/results.json"])
def test_json_outputs_identical(fresh, rel):
    assert json.loads((fresh / rel).read_text()) == json.loads((RESULTS / rel).read_text())


@pytest.mark.parametrize("rel", ["original/checks.csv", "revision/runs_comparison.csv", "revision/grid_by_temperature.csv",
                                 "revision/grid_by_category.csv", "revision/grid_best_of_k.csv",
                                 "revision/gain_decomposition.csv", "revision/semantic_vs_logical.csv",
                                 "robustness/classification_metrics.csv", "robustness/confusion_matrices.csv",
                                 "robustness/temperature_inference.csv", "robustness/grid_paired_vs_T0.csv",
                                 "robustness/question_constant_baseline.csv", "robustness/output_qc.csv",
                                 "robustness/question_influence.csv"])
def test_tables_identical(fresh, rel):
    pd.testing.assert_frame_equal(pd.read_csv(fresh / rel), pd.read_csv(RESULTS / rel))


def test_published_values_reproduced(fresh):
    checks = pd.read_csv(fresh / "original" / "checks.csv")
    # Known differences, documented in results/original/checks.csv and in the README.
    assert set(checks.loc[~checks["match"], "item"]) == {
        "Category agreement, 723 cases (Q2-Q10 totals)",   # 45.0% was the 100-case subset value; correct is 60.9%
        "IWAS on the 100-case EWACS run: SD",                # 0.3246 reported as 0.324 (rounding)
    }


def test_no_missing_or_invalid_scores(fresh):
    qc = pd.read_csv(fresh / "robustness" / "output_qc.csv")
    assert qc["missing"].sum() == 0 and qc["not_allowed"].sum() == 0 and qc["api_error_text"].fillna(0).sum() == 0
