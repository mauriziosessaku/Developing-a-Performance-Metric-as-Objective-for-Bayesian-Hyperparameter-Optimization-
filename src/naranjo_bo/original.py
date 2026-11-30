"""Reproduce the values reported in the originally submitted manuscript from the deposited files, and check them.

Uses the expert labels as recorded (no corrections), because that is what the original analyses used.
Writes results/original/original_results.json and results/original/checks.csv; each check lists the value reported
in the manuscript, the value recomputed here, and whether they agree at the reported precision.

    python -m naranjo_bo.original --out results/original
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from . import metrics as M
from .data import load
from .naranjo import QUESTIONS, classify, totals

# Values as reported in the submitted manuscript (DRSA-D-26-00933, version 1).
PUBLISHED = {
    "table1_entropy": {2: 0.077, 3: 0.079, 4: 0.015, 5: 0.751, 6: 0.000, 7: 0.000, 8: 0.000, 9: 0.000, 10: 0.445},
    "table1_agreement": {2: 63.6, 3: 87.1, 4: 98.8, 5: 74.1, 6: 98.8, 7: 100.0, 8: 100.0, 9: 100.0, 10: 65.4},
    "table1_kappa": {2: 0.011, 3: 0.098, 4: -0.002, 5: 0.180, 6: 0.000, 7: None, 8: None, 9: None, 10: 0.220},
}


def _round(x, nd):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


class Checks:
    def __init__(self):
        self.rows, self.values = [], {}

    def add(self, section, item, published, value, nd, note=""):
        v = _round(value, nd)
        self.values[f"{section} | {item}"] = v
        if published is None and v is None:
            match = True
        elif published is None or v is None:
            match = False
        else:
            match = abs(v - published) <= 0.5 * 10 ** (-nd) + 1e-9
        self.rows.append({"section": section, "item": item, "published": published, "reproduced": v,
                          "match": match, "note": note})


def table1(c, base):
    H = M.expert_entropy(base)
    for q in QUESTIONS:
        e, l = base[f"Q{q}_Score"], base[f"q{q}_score"]
        c.add("Table 1", f"Q{q} expert entropy (bits)", PUBLISHED["table1_entropy"][q], H[q], 3)
        c.add("Table 1", f"Q{q} agreement (%)", PUBLISHED["table1_agreement"][q], 100 * (e == l).mean(), 1)
        k = cohen_kappa_score(e, l) if e.nunique() > 1 or l.nunique() > 1 else None
        c.add("Table 1", f"Q{q} Cohen's kappa", PUBLISHED["table1_kappa"][q], k, 3)


def section32(c, base):
    llm = base[[f"q{q}_score" for q in QUESTIONS]].sum(axis=1, min_count=len(QUESTIONS))
    c.add("3.2", "Mean expert total (Result_Final_Score, includes Q1)", 2.51, base["Result_Final_Score"].mean(), 2,
          "Includes question 1; the revision reports totals over questions 2-10 (2.29).")
    c.add("3.2", "Mean LLM total (Q2-Q10)", 2.88, llm.mean(), 2)
    r, p = stats.pearsonr(base["Result_Final_Score"], llm)
    c.add("3.2", "Pearson r, Result_Final_Score vs LLM total", 0.08, r, 2)
    c.add("3.2", "p for that correlation", 0.030, p, 3)
    e, l = totals(base)
    c.add("3.2", "Category agreement, 723 cases (Q2-Q10 totals)", 45.0, 100 * (classify(e) == classify(l)).mean(), 1,
          "45.0% is the value for the 100-case optimization subset; corrected to 60.9% in the revision.")


def section33(c, sim):
    w = M.wcs(sim)
    c.add("3.3", "Mean WCS, 723 cases", 0.438, np.mean(w), 3)
    inf = M.wcs(sim, questions=[5, 10])
    c.add("3.3", "Mean WCS restricted to informative questions (Q5, Q10)", 0.200, np.mean(inf), 3)
    Hs = sum(M.STUDY_ENTROPY.values())
    c.add("3.3", "IWAS weight, Q5 (%)", 54.9, 100 * M.STUDY_ENTROPY[5] / Hs, 1)
    c.add("3.3", "IWAS weight, Q10 (%)", 32.6, 100 * M.STUDY_ENTROPY[10] / Hs, 1)


def _ols(y, x):
    m = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit()
    return m.params[1], m.pvalues[1]


def section34(c, grid, iwas3, iwas5, ew, base):
    g = grid.assign(T=grid["temperature"].round(3)).groupby("T")["iwas"].agg(["mean", "std"])
    c.add("3.4", "Grid sweep: lowest mean IWAS (T = 2.0)", 0.648, g.loc[2.0, "mean"], 3)
    c.add("3.4", "Grid sweep: highest mean IWAS (T = 0.444)", 0.695, g.loc[0.444, "mean"], 3)
    c.add("3.4", "Grid sweep: grand mean IWAS", 0.675, grid["iwas"].mean(), 3)
    c.add("3.4", "Grid sweep: smallest SD", 0.288, g["std"].min(), 3)
    c.add("3.4", "Grid sweep: largest SD", 0.306, g["std"].max(), 3)

    b, p = _ols(iwas3["iwas"], iwas3["temperature"])
    c.add("3.4", "IWAS Q2/Q5/Q10 run: beta (IWAS ~ T)", 0.001, b, 3)
    c.add("3.4", "IWAS Q2/Q5/Q10 run: p", 0.987, p, 3)
    c.add("3.4", "IWAS Q2/Q5/Q10 run: Pearson r", 0.002, stats.pearsonr(iwas3["temperature"], iwas3["iwas"])[0], 3)
    c.add("3.4", "IWAS Q2/Q5/Q10 run: grand mean IWAS", 0.719, iwas3["iwas"].mean(), 3)
    c.add("3.4", "IWAS Q2/Q5/Q10 run: maximum IWAS", 0.931, iwas3["iwas"].max(), 3)

    b, p = _ols(iwas5["iwas"], iwas5["temperature"])
    c.add("3.4", "Q5-only IWAS run: beta", 0.043, b, 3,
          "Reproduced as the regression of Q5-IWAS on T; the manuscript describes it as the probability of disagreement, "
          "for which the slope is -0.079 (same p).")
    c.add("3.4", "Q5-only IWAS run: p", 0.315, p, 3)
    fail = 1 - iwas5["q5_agree"]
    bins = pd.cut(iwas5["temperature"], np.linspace(0, 2, 9), include_lowest=True)
    chi2, pchi, dof, _ = stats.chi2_contingency(pd.crosstab(bins, fail))
    c.add("3.4", "Q5-only IWAS run: chi-square (8 equal-width bins)", 9.45, chi2, 2)
    c.add("3.4", "Q5-only IWAS run: chi-square p", 0.222, pchi, 3)
    c.add("3.4", "Q5-only IWAS run: failure rate (%)", 33, 100 * fail.mean(), 0)

    stored = ew["similarity"]
    c.add("2.5", "EWACS recomputed from components equals stored EWACS (max abs diff)", 0.0,
          float(np.max(np.abs(M.ewacs(ew) - stored))), 6)
    b, p = _ols(stored, ew["temperature"])
    c.add("3.4", "EWACS run: beta (EWACS ~ T)", 0.006, b, 3)
    c.add("3.4", "EWACS run: p", 0.895, p, 3)
    c.add("3.4", "EWACS run: cases evaluated at T < 0.1", 45, (ew["temperature"] < 0.1).sum(), 0)
    c.add("3.4", "EWACS run: cases evaluated at T > 1", 50, (ew["temperature"] > 1).sum(), 0)

    e, l = totals(ew)
    ok = (classify(e) == classify(l)).to_numpy()
    b100 = base.set_index("CASE_ID").loc[ew["CASE_ID"]].reset_index()
    eb, lb = totals(b100)
    okb = (classify(eb) == classify(lb)).to_numpy()
    c.add("3.4", "Category agreement, baseline on the same 100 cases (%)", 45.0, 100 * okb.mean(), 1)
    c.add("3.4", "Category agreement, EWACS run (%)", 72.0, 100 * ok.mean(), 1)
    ec = classify(e).to_numpy()
    for cat, pb, pe in [("Doubtful", 22.9, 65.7), ("Possible", 56.9, 75.4)]:
        m = ec == cat
        c.add("3.4", f"{cat} agreement, baseline (%)", pb, 100 * okb[m].mean(), 1)
        c.add("3.4", f"{cat} agreement, EWACS run (%)", pe, 100 * ok[m].mean(), 1)
    c.add("3.4", "Probable classifications by the LLM at baseline (100 cases)", 31,
          (classify(lb) == "Probable").sum(), 0)
    for name, v, pub in [("WCS", M.wcs(ew), (0.483, 0.373, 5.78)), ("IWAS", M.iwas(ew), (0.911, 0.471, 9.40)),
                         ("EWACS", stored.to_numpy(), (0.588, -0.068, 9.02))]:
        v = np.asarray(v)
        t = stats.ttest_ind(v[ok], v[~ok]).statistic
        c.add("3.4", f"{name}, correctly classified (mean)", pub[0], v[ok].mean(), 3)
        c.add("3.4", f"{name}, misclassified (mean)", pub[1], v[~ok].mean(), 3)
        c.add("3.4", f"{name}, t statistic", pub[2], t, 2)


def section33_pilot(c, ew):
    """Metric distributions on the 100-case EWACS run, which the manuscript calls the '100-case pilot dataset'.
    The IWAS values there are computed over the two informative questions (5 and 10) only."""
    note = "IWAS restricted to questions 5 and 10; with all questions the mean is {:.3f} and r = {:.3f}."
    iw = M.iwas(ew, questions=[5, 10])
    iw_all = M.iwas(ew)
    for name, v, pm, ps in [("WCS", M.wcs(ew), 0.452, 0.098), ("IWAS", iw, 0.771, 0.324),
                            ("EWACS", ew["similarity"], 0.404, 0.439)]:
        v = np.asarray(v, float)
        c.add("3.3", f"{name} on the 100-case EWACS run: mean", pm, v.mean(), 3,
              note.format(np.mean(iw_all), stats.pearsonr(iw_all, ew["similarity"])[0]) if name == "IWAS" else "")
        c.add("3.3", f"{name} on the 100-case EWACS run: SD", ps, v.std(ddof=1), 3,
              f"Unrounded {v.std(ddof=1):.4f}; differs from the reported value in rounding only." if name == "IWAS" else "")
    c.add("2.6/3.3", "Pearson r between IWAS and EWACS ('pilot dataset' = 100-case EWACS run)", 0.976,
          stats.pearsonr(iw, ew["similarity"])[0], 3, "IWAS restricted to questions 5 and 10.")


def section32_distributions(c, base):
    c.add("3.2", "Q2: experts scored 0 (%)", 99, 100 * (base["Q2_Score"] == 0).mean(), 0)
    d5 = base["Q5_Score"] != base["q5_score"]
    c.add("3.2", "Q5: bidirectional disagreements (expert -1/LLM 2 or expert 2/LLM -1)", 186,
          (d5 & base["Q5_Score"].isin([-1, 2]) & base["q5_score"].isin([-1, 2])).sum(), 0,
          "One further disagreement involves the single expert score of 0.")
    c.add("3.2", "Q10: LLM 0 where expert 1", 247, ((base["q10_score"] == 0) & (base["Q10_Score"] == 1)).sum(), 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/original")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    base = load("baseline", corrected=False)
    sim = load("similarity", corrected=False)
    ew = load("ewacs_run", corrected=False)
    c = Checks()
    table1(c, base)
    section32(c, base)
    section33(c, sim)
    section34(c, load("grid", False), load("iwas_q2_q5_q10", False), load("iwas_q5", False), ew, base)
    section32_distributions(c, base)
    section33_pilot(c, ew)
    df = pd.DataFrame(c.rows)
    df.to_csv(os.path.join(a.out, "checks.csv"), index=False, lineterminator="\n")
    with open(os.path.join(a.out, "original_results.json"), "w") as f:
        json.dump(c.values, f, indent=2)
    n_bad = int((~df["match"]).sum())
    print(df.to_string(index=False, max_colwidth=60))
    print(f"\n{len(df) - n_bad} of {len(df)} published values reproduced; {n_bad} differ (see notes).")


if __name__ == "__main__":
    main()
