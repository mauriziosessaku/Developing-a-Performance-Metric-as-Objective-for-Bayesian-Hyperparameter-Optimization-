import hashlib

import pandas as pd

from naranjo_bo.data import DATA, apply_corrections, corrections, load


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifest_checksums():
    man = pd.read_csv(DATA / "MANIFEST.csv")
    for _, r in man.iterrows():
        assert sha256(DATA / r["file"]) == r["sha256"], r["file"]


def test_cases():
    c = load("cases", corrected=False)
    assert len(c) == 723 and c["CASE_ID"].is_unique


def test_corrections_touch_only_listed_cases():
    raw = load("baseline", corrected=False)
    fixed = apply_corrections(raw)
    corr = corrections()
    changed = ~((raw == fixed) | (raw.isna() & fixed.isna())).all(axis=1)
    assert set(raw.loc[changed, "CASE_ID"]) == set(corr["CASE_ID"])
    for _, r in corr.iterrows():
        row = raw[raw.CASE_ID == r.CASE_ID]
        assert (row[r.column] == r.recorded_value).all()
