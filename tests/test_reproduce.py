"""Rerun the offline analyses and compare with the committed outputs in results/."""
import json

import pandas as pd
import pytest

from naranjo_bo import original, revision
from naranjo_bo.data import RESULTS


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    original.main(["--out", str(out / "original")])
    revision.main(["--out", str(out / "revision")])
    return out


@pytest.mark.parametrize("rel", ["original/original_results.json", "revision/results.json"])
def test_json_outputs_identical(fresh, rel):
    assert json.loads((fresh / rel).read_text()) == json.loads((RESULTS / rel).read_text())


@pytest.mark.parametrize("rel", ["original/checks.csv", "revision/runs_comparison.csv", "revision/grid_by_temperature.csv",
                                 "revision/grid_by_category.csv", "revision/grid_best_of_k.csv",
                                 "revision/gain_decomposition.csv", "revision/semantic_vs_logical.csv"])
def test_tables_identical(fresh, rel):
    pd.testing.assert_frame_equal(pd.read_csv(fresh / rel), pd.read_csv(RESULTS / rel))


def test_published_values_reproduced(fresh):
    checks = pd.read_csv(fresh / "original" / "checks.csv")
    # Known differences, documented in results/original/checks.csv and in the README.
    assert set(checks.loc[~checks["match"], "item"]) == {
        "Category agreement, 723 cases (Q2-Q10 totals)",   # 45.0% was the 100-case subset value; correct is 60.9%
        "IWAS on the 100-case EWACS run: SD",                # 0.3246 reported as 0.324 (rounding)
    }
