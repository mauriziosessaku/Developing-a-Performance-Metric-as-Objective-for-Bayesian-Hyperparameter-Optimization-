"""Robustness analyses added before resubmission (manuscript Sections 2.8, 3.2, 3.4, 3.6, 3.8 and Table 3; Online
Resource Tables S11-S13). Offline; expert-label corrections applied.

  A. Classification performance under class imbalance: accuracy, majority-class ('always Possible') accuracy,
     balanced accuracy, macro-F1, Cohen's kappa (unweighted and linear-weighted), recall per category, confusion
     matrices, with case-level bootstrap 95% confidence intervals. Also the agreement of a constant answer (the
     experts' most frequent score) for each question.
  B. Temperature effect with uncertainty: 95% CIs for the regression slopes of the optimization runs; for the grid
     sweep (same 100 cases at 10 temperatures) Cochran's Q test, a GEE slope of category agreement on temperature
     (exchangeable correlation within case), paired comparisons with T = 0 for category agreement (exact McNemar,
     cluster-bootstrap CI) and IWAS (cluster-bootstrap CI), the mean of per-case IWAS slopes (two-stage), the number of
     cases whose output varies across temperatures, and a cluster-bootstrap CI for the range across temperatures.
     Intervals are not adjusted for multiple comparisons.
  C. Cross-validated global temperature with entropy weights recomputed on the training folds only.
  D. Entropy weight versus influence on the final classification (question_influence).
  E. Quality control of every model-output file: missing scores, scores outside the allowed set, API-error text and
     stored reasoning that contains a 'Score:' field.

    python -m naranjo_bo.robustness --out results/robustness
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import KFold
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar

from . import metrics as M
from .data import load

from .naranjo import CATEGORIES, QUESTIONS, classify, totals

SEED = 20260517
B = 2000
ALLOWED_BASELINE = {2: {-1, 0, 2}, 3: {-1, 0, 1}, 4: {-1, 0, 2}, 5: {-1, 0, 2}, 6: {-1, 0, 1},
                    7: {0, 1}, 8: {0, 1}, 9: {0, 1}, 10: {0, 1}}
ORD = {c: i for i, c in enumerate(CATEGORIES)}


def rnd(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def classes(df, prefix):
    cols = [f"{prefix}{q}_score" if prefix == "q" else f"Q{q}_Score" for q in QUESTIONS]
    return classify(df[cols].sum(axis=1, min_count=len(QUESTIONS))).to_numpy()


# --------------------------------------------------------------------------- A
MIN_CLASS_N = 5  # categories with fewer reference cases are reported but not averaged in balanced accuracy / macro-F1


def _cm(yi, pi, k=4):
    return np.bincount(yi * k + pi, minlength=k * k).reshape(k, k)


def _from_cm(cm, avg_labels):
    n = cm.sum()
    acc = np.trace(cm) / n
    pe = (cm.sum(1) * cm.sum(0)).sum() / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else np.nan
    w = 1 - np.abs(np.subtract.outer(np.arange(4), np.arange(4))) / 3
    po_w = (w * cm).sum() / n
    pe_w = (w * np.outer(cm.sum(1), cm.sum(0))).sum() / n ** 2
    wkappa = (po_w - pe_w) / (1 - pe_w) if pe_w < 1 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.diag(cm) / cm.sum(1)
        prec = np.diag(cm) / cm.sum(0)
        f1 = np.where(rec + np.nan_to_num(prec) > 0, 2 * np.nan_to_num(prec) * rec / (np.nan_to_num(prec) + rec), 0.0)
    return {"accuracy": acc, "balanced_accuracy": np.nanmean(rec[avg_labels]), "macro_f1": np.mean(f1[avg_labels]),
            "kappa": kappa, "weighted_kappa": wkappa, "recall": rec}


def clf_metrics(y, p):
    """Accuracy, balanced accuracy and macro-F1 (averaged over categories with >= MIN_CLASS_N reference cases),
    Cohen's kappa (unweighted and linear-weighted over the four ordered categories) and recall per category."""
    yi = np.array([ORD[v] for v in y]); pi = np.array([ORD[v] for v in p])
    avg = [ORD[c] for c in CATEGORIES if (yi == ORD[c]).sum() >= MIN_CLASS_N]
    m = _from_cm(_cm(yi, pi), avg)
    out = {k: v for k, v in m.items() if k != "recall"}
    out["n"] = len(yi)
    for c in CATEGORIES:
        if (yi == ORD[c]).any():
            out[f"recall_{c}"] = m["recall"][ORD[c]]
            out[f"n_{c}"] = int((yi == ORD[c]).sum())
    return out


def boot(y, p, rng, keys=("accuracy", "balanced_accuracy", "macro_f1", "kappa")):
    """Case-level bootstrap 95% percentile intervals (B resamples)."""
    yi = np.array([ORD[v] for v in y]); pi = np.array([ORD[v] for v in p])
    avg = [ORD[c] for c in CATEGORIES if (yi == ORD[c]).sum() >= MIN_CLASS_N]
    res = {k: np.empty(B) for k in keys}
    for b in range(B):
        i = rng.integers(0, len(yi), len(yi))
        m = _from_cm(_cm(yi[i], pi[i]), avg)
        for k in keys:
            res[k][b] = m[k]
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in res.items()}


def grid_predictions(base, grid, train_weights=False, H_full=None):
    """Per-case predicted categories in the grid sweep under each policy (same rules as naranjo_bo.revision)."""
    from .revision import mode_with_tiebreak
    keep = ["CASE_ID"] + [f"Q{q}_Score" for q in QUESTIONS] + [f"q{q}_score" for q in QUESTIONS if q not in (2, 5, 10)]
    g = grid[["CASE_ID", "temperature", "iwas", "q2_score", "q5_score", "q10_score"]].merge(
        base[keep], on="CASE_ID", how="left")
    g["temperature"] = g["temperature"].astype(float).round(4)
    g["llm_class"] = classes(g, "q")
    g["expert_class"] = classes(g, "Q")
    cases = sorted(g["CASE_ID"].unique())
    temps = sorted(g["temperature"].unique())
    by = {c: d.sort_values("temperature") for c, d in g.groupby("CASE_ID")}
    y = np.array([by[c]["expert_class"].iloc[0] for c in cases], dtype=object)
    preds = {}
    for t in temps:
        preds[f"Fixed T = {t:.2f}"] = np.array([by[c].loc[by[c]["temperature"] == t, "llm_class"].iloc[0] for c in cases],
                                               dtype=object)

    def vote(d):
        tot = sum(mode_with_tiebreak(d[f"q{q}_score"].tolist(), d["temperature"].tolist()) for q in QUESTIONS)
        return classify(pd.Series([tot])).iloc[0]
    preds["Majority vote across temperatures"] = np.array([vote(by[c]) for c in cases], dtype=object)
    preds["Reference-informed: highest-IWAS run"] = np.array(
        [by[c].sort_values(["iwas", "temperature"], ascending=[False, True])["llm_class"].iloc[0] for c in cases],
        dtype=object)
    # cross-validated global temperature (stored IWAS, as in the manuscript)
    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    arr = np.array(cases)
    cv_pred, cv_pred_fold = {}, {}
    for tr, te in kf.split(arr):
        sub = g[g["CASE_ID"].isin(arr[tr])]
        t_best = sub.groupby("temperature")["iwas"].mean().idxmax()
        # fold-specific entropy weights from the expert labels of the 723 cases outside the test fold
        Hf = M.expert_entropy(base[~base["CASE_ID"].isin(arr[te])], rounding=None)
        num = sum((sub[f"q{q}_score"] == sub[f"Q{q}_Score"]) * Hf[q] for q in (2, 5, 10)) / sum(Hf.values())
        t_best_f = sub.assign(iwas_f=num).groupby("temperature")["iwas_f"].mean().idxmax()
        for c in arr[te]:
            cv_pred[c] = by[c].loc[by[c]["temperature"] == t_best, "llm_class"].iloc[0]
            cv_pred_fold[c] = by[c].loc[by[c]["temperature"] == t_best_f, "llm_class"].iloc[0]
    preds["Cross-validated global temperature"] = np.array([cv_pred[c] for c in cases], dtype=object)
    preds["Cross-validated global temperature (fold-specific weights)"] = np.array([cv_pred_fold[c] for c in cases],
                                                                                    dtype=object)
    return g, cases, temps, y, preds


def analyse_classification(base, ew, grid, R, out, rng):
    rows, cms = [], []

    def add(dataset, name, y, p, ci=True):
        m = clf_metrics(y, p)
        ci_ = boot(y, p, rng) if ci else {}
        row = {"dataset": dataset, "predictor": name, **{k: rnd(v, 4) for k, v in m.items()}}
        for k, (lo, hi) in ci_.items():
            row[f"{k}_lo"], row[f"{k}_hi"] = rnd(lo, 4), rnd(hi, 4)
        rows.append(row)
        labs = [c for c in CATEGORIES if c in set(y) | set(p)]
        cm = confusion_matrix(y, p, labels=labs)
        for i, a in enumerate(labs):
            for j, b_ in enumerate(labs):
                cms.append({"dataset": dataset, "predictor": name, "expert": a, "model": b_, "n": int(cm[i, j])})
        return m

    y = classes(base, "Q")
    add("723 cases", "GPT-5.2 baseline (T = 0)", y, classes(base, "q"))
    add("723 cases", "Always 'Possible'", y, np.array(["Possible"] * len(y), dtype=object))
    sub = base.set_index("CASE_ID").loc[ew["CASE_ID"]].reset_index()
    ys = classes(sub, "Q")
    add("Optimization subset (100)", "GPT-5.2 baseline (T = 0)", ys, classes(sub, "q"))
    add("Optimization subset (100)", "EWACS run", ys, classes(ew, "q"))
    add("Optimization subset (100)", "Always 'Possible'", ys, np.array(["Possible"] * len(ys), dtype=object))
    g, cases, temps, yg, preds = grid_predictions(base, grid)
    bg = base.set_index("CASE_ID").loc[cases].reset_index()
    add("Grid sweep sample (100)", "GPT-5.2 baseline (T = 0, baseline prompt)", yg, classes(bg, "q"))
    for name in ["Fixed T = 0.00", "Majority vote across temperatures", "Cross-validated global temperature",
                 "Cross-validated global temperature (fold-specific weights)", "Reference-informed: highest-IWAS run"]:
        add("Grid sweep sample (100)", name, yg, preds[name])
    add("Grid sweep sample (100)", "Always 'Possible'", yg, np.array(["Possible"] * len(yg), dtype=object))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "classification_metrics.csv"), index=False)
    pd.DataFrame(cms).to_csv(os.path.join(out, "confusion_matrices.csv"), index=False)
    for _, r in t.iterrows():
        key = (r["dataset"].split(" (")[0].split(" ")[0] + "_" + r["predictor"]).upper()
        key = "".join(ch if ch.isalnum() else "_" for ch in key).strip("_")
        while "__" in key:
            key = key.replace("__", "_")
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "kappa", "weighted_kappa"):
            R[f"CLF_{key}_{k.upper()}"] = rnd(r[k], 3)
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "kappa"):
            if f"{k}_lo" in r and not pd.isna(r[f"{k}_lo"]):
                R[f"CLF_{key}_{k.upper()}_CI"] = f"{r[f'{k}_lo']:.3f}-{r[f'{k}_hi']:.3f}"
        for c in CATEGORIES:
            if f"recall_{c}" in r and not pd.isna(r[f"recall_{c}"]):
                R[f"CLF_{key}_RECALL_{c.upper()}"] = rnd(r[f"recall_{c}"], 3)
    R["CV_FOLDWEIGHTS_AGREE"] = rnd(100 * np.mean(preds["Cross-validated global temperature (fold-specific weights)"] == yg), 1)
    # per-question constant-answer baseline
    q_rows = []
    for q in QUESTIONS:
        e, m_ = base[f"Q{q}_Score"], base[f"q{q}_score"]
        mode = e.mode().iloc[0]
        q_rows.append({"question": f"Q{q}", "llm_agreement_pct": rnd(100 * (e == m_).mean(), 1),
                       "expert_most_frequent_score": int(mode), "constant_answer_agreement_pct": rnd(100 * (e == mode).mean(), 1),
                       "kappa": rnd(cohen_kappa_score(e, m_), 3) if e.nunique() > 1 or m_.nunique() > 1 else None,
                       "llm_distinct_scores": int(m_.nunique()), "expert_distinct_scores": int(e.nunique())})
        R[f"Q{q}_CONSTANT_AGREE"] = q_rows[-1]["constant_answer_agreement_pct"]
    pd.DataFrame(q_rows).to_csv(os.path.join(out, "question_constant_baseline.csv"), index=False)
    return t, g, cases, temps


# --------------------------------------------------------------------------- B
def analyse_temperature(ew, runs, g, cases, temps, R, out, rng):
    rows = []

    def ols(name, y, x):
        m = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit()
        lo, hi = m.conf_int()[1]
        rows.append({"analysis": name, "estimate": m.params[1], "ci_lo": lo, "ci_hi": hi, "p": m.pvalues[1],
                     "unit": "per 1.0 temperature"})
        return m.params[1], lo, hi, m.pvalues[1]

    b, lo, hi, p = ols("EWACS run: EWACS ~ T (OLS)", ew["similarity"], ew["temperature"])
    R["EWACS_BETA"], R["EWACS_BETA_CI"], R["EWACS_BETA_P"] = rnd(b), f"{lo:.3f} to {hi:.3f}", rnd(p)
    corr = (classes(ew, "Q") == classes(ew, "q")).astype(float)
    b, lo, hi, p = ols("EWACS run: category agreement ~ T (linear probability)", corr, ew["temperature"])
    R["EWACS_LPM_PP"], R["EWACS_LPM_CI"] = rnd(100 * b, 1), f"{100 * lo:.1f} to {100 * hi:.1f}"
    for name, d in runs.items():
        b, lo, hi, p = ols(f"{name}: IWAS ~ T (OLS)", d["iwas"], d["temperature"])
        R[f"{name.upper()}_BETA_CI"] = f"{lo:.3f} to {hi:.3f}"
    # grid: paired design
    Y = np.array([[g.loc[(g.CASE_ID == c) & (g.temperature == t), "expert_class"].iloc[0] ==
                   g.loc[(g.CASE_ID == c) & (g.temperature == t), "llm_class"].iloc[0] for t in temps] for c in cases],
                 dtype=float)
    q = cochrans_q(Y)
    R["GRID_COCHRAN_Q"], R["GRID_COCHRAN_DF"], R["GRID_COCHRAN_P"] = rnd(q.statistic, 2), len(temps) - 1, rnd(q.pvalue, 3)
    rows.append({"analysis": "Grid: Cochran's Q across 10 temperatures (paired)", "estimate": q.statistic,
                 "ci_lo": np.nan, "ci_hi": np.nan, "p": q.pvalue, "unit": f"chi-square, df = {len(temps) - 1}"})
    long = pd.DataFrame([{"case": i, "T": t, "y": Y[i, j]} for i in range(len(cases)) for j, t in enumerate(temps)])
    gee = smf.gee("y ~ T", "case", long, cov_struct=sm.cov_struct.Exchangeable(),
                  family=sm.families.Gaussian()).fit()
    lo, hi = gee.conf_int().loc["T"]
    R["GRID_GEE_PP"], R["GRID_GEE_CI"], R["GRID_GEE_P"] = rnd(100 * gee.params["T"], 1), f"{100 * lo:.1f} to {100 * hi:.1f}", rnd(gee.pvalues["T"], 3)
    rows.append({"analysis": "Grid: category agreement ~ T (GEE, exchangeable within case)",
                 "estimate": gee.params["T"], "ci_lo": lo, "ci_hi": hi, "p": gee.pvalues["T"],
                 "unit": "proportion per 1.0 temperature"})
    # paired comparisons with T = 0 and range across temperatures (cluster bootstrap over cases)
    idx = rng.integers(0, len(cases), (B, len(cases)))
    pr = []
    for j, t in enumerate(temps[1:], start=1):
        d = Y[:, j] - Y[:, 0]
        bt = np.array([d[i].mean() for i in idx])
        tab = [[np.sum((Y[:, 0] == 1) & (Y[:, j] == 1)), np.sum((Y[:, 0] == 1) & (Y[:, j] == 0))],
               [np.sum((Y[:, 0] == 0) & (Y[:, j] == 1)), np.sum((Y[:, 0] == 0) & (Y[:, j] == 0))]]
        pr.append({"temperature": t, "agreement": Y[:, j].mean(), "difference_vs_T0": d.mean(),
                   "ci_lo": np.percentile(bt, 2.5), "ci_hi": np.percentile(bt, 97.5),
                   "mcnemar_exact_p": mcnemar(tab, exact=True).pvalue})
    # the same comparisons for IWAS (continuous; paired within case)
    W = np.array([[g.loc[(g.CASE_ID == c) & (g.temperature == t), "iwas"].iloc[0] for t in temps] for c in cases],
                 dtype=float)
    for k, j in enumerate(range(1, len(temps))):
        d = W[:, j] - W[:, 0]
        bt = np.array([d[i].mean() for i in idx])
        pr[k].update({"iwas": W[:, j].mean(), "iwas_diff_vs_T0": d.mean(), "iwas_ci_lo": np.percentile(bt, 2.5),
                      "iwas_ci_hi": np.percentile(bt, 97.5)})
    pr = pd.DataFrame(pr)
    pr.to_csv(os.path.join(out, "grid_paired_vs_T0.csv"), index=False)
    R["GRID_IWAS_T0"] = rnd(W[:, 0].mean())
    for t_, key in ((0.444, "044"), (2.0, "200")):
        r_ = pr.loc[(pr.temperature - t_).abs() < 1e-3].iloc[0]
        R[f"GRID_IWAS_DIFF_T{key}"] = rnd(r_.iwas_diff_vs_T0, 4)
        R[f"GRID_IWAS_DIFF_T{key}_CI"] = f"{r_.iwas_ci_lo:.4f} to {r_.iwas_ci_hi:.4f}"
    hi_lo = W[:, len(temps) // 2:].mean(1) - W[:, :len(temps) // 2].mean(1)
    bt = np.array([hi_lo[i].mean() for i in idx])
    R["GRID_IWAS_HIGH_MINUS_LOW"], R["GRID_IWAS_HIGH_MINUS_LOW_CI"] = rnd(hi_lo.mean(), 4), f"{np.percentile(bt, 2.5):.4f} to {np.percentile(bt, 97.5):.4f}"
    # two-stage per-case slope of IWAS on temperature
    x = np.asarray(temps, float)
    slopes = np.array([np.polyfit(x, W[i], 1)[0] for i in range(len(cases))])
    tt = stats.ttest_1samp(slopes, 0)
    ci = tt.confidence_interval()
    R["GRID_IWAS_CASE_SLOPE"], R["GRID_IWAS_CASE_SLOPE_CI"], R["GRID_IWAS_CASE_SLOPE_P"] = (
        rnd(slopes.mean(), 4), f"{ci.low:.4f} to {ci.high:.4f}", rnd(tt.pvalue, 3))
    rows.append({"analysis": "Grid: IWAS ~ T, mean of per-case slopes (two-stage)", "estimate": slopes.mean(),
                 "ci_lo": ci.low, "ci_hi": ci.high, "p": tt.pvalue, "unit": "IWAS per 1.0 temperature"})
    R["GRID_N_CASES_IWAS_VARIES"] = int((W.max(1) - W.min(1) > 1e-12).sum())
    R["GRID_N_CASES_AGREEMENT_VARIES"] = int(((Y.max(1) - Y.min(1)) > 0).sum())  # agreement with experts changes
    R["GRID_PAIRED_DIFF_MIN"], R["GRID_PAIRED_DIFF_MAX"] = rnd(100 * pr.difference_vs_T0.min(), 1), rnd(100 * pr.difference_vs_T0.max(), 1)
    R["GRID_PAIRED_CI_MIN"], R["GRID_PAIRED_CI_MAX"] = rnd(100 * pr.ci_lo.min(), 1), rnd(100 * pr.ci_hi.max(), 1)
    R["GRID_PAIRED_MIN_P"] = rnd(pr.mcnemar_exact_p.min(), 3)
    rng_obs = Y.mean(0).max() - Y.mean(0).min()
    rng_bt = np.array([Y[i].mean(0).max() - Y[i].mean(0).min() for i in idx])
    R["GRID_RANGE_PP"], R["GRID_RANGE_CI"] = rnd(100 * rng_obs, 1), f"{100 * np.percentile(rng_bt, 2.5):.1f} to {100 * np.percentile(rng_bt, 97.5):.1f}"
    t_ = pd.DataFrame(rows)
    t_.to_csv(os.path.join(out, "temperature_inference.csv"), index=False)
    return t_, pr


# --------------------------------------------------------------------------- D
def question_influence(R, out):
    """Entropy weight versus influence on the final classification (723 cases, baseline run).

    For each question: its raw entropy and share of the IWAS weight; how often the model disagrees with the experts;
    how often it is discordant among misclassified cases; and the change in category agreement if the model's answers on
    that question alone are replaced by the experts' (cases newly correct, cases newly wrong, net change, and share of
    category errors resolved). Also the same counterfactual for sets of questions."""
    b = load("baseline")
    H = M.STUDY_ENTROPY
    Hs = sum(H.values())
    e, l = totals(b)
    ok = (classify(e) == classify(l)).to_numpy()
    base = ok.mean()
    rows = []
    for q in QUESTIONS:
        cf = b.copy()
        cf[f"q{q}_score"] = cf[f"Q{q}_Score"]
        e2, l2 = totals(cf)
        ok2 = (classify(e2) == classify(l2)).to_numpy()
        disc = (b[f"Q{q}_Score"] != b[f"q{q}_score"]).to_numpy()
        rows.append({"question": f"Q{q}", "entropy_bits": H[q], "iwas_weight_pct": 100 * H[q] / Hs,
                     "disagreement_pct": 100 * disc.mean(), "discordant_in_misclassified_pct": 100 * disc[~ok].mean(),
                     "agreement_if_expert_answer_pct": 100 * ok2.mean(), "change_pp": 100 * (ok2.mean() - base),
                     "cases_newly_correct": int((~ok & ok2).sum()), "cases_newly_wrong": int((ok & ~ok2).sum()),
                     "category_errors_resolved_pct": 100 * (ok2.mean() - base) / (1 - base)})
        R[f"INFL_Q{q}_CHANGE_PP"] = rnd(100 * (ok2.mean() - base), 1)
        R[f"INFL_Q{q}_RESOLVED_PCT"] = rnd(100 * (ok2.mean() - base) / (1 - base), 1)
        R[f"INFL_Q{q}_WEIGHT_PCT"] = rnd(100 * H[q] / Hs, 1)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "question_influence.csv"), index=False)
    sets = {"Q5_Q10": [5, 10], "Q2": [2], "Q2_Q5_Q10": [2, 5, 10], "Q2_Q3_Q4_Q5_Q10": [2, 3, 4, 5, 10]}
    for name, qs in sets.items():
        cf = b.copy()
        for q in qs:
            cf[f"q{q}_score"] = cf[f"Q{q}_Score"]
        e2, l2 = totals(cf)
        R[f"INFL_SET_{name}_AGREE"] = rnd(100 * (classify(e2) == classify(l2)).mean(), 1)
    R["INFL_SET_Q5_Q10_WEIGHT_PCT"] = rnd(100 * (H[5] + H[10]) / Hs, 1)
    R["INFL_BASE_AGREE"] = rnd(100 * base, 1)
    R["INFL_SPEARMAN_WEIGHT_VS_CHANGE"] = rnd(stats.spearmanr(t.iwas_weight_pct, t.change_pp).correlation, 2)
    return t


def output_qc(R, out):
    """Check every deposited model-output file before analysis: missing scores, scores outside the allowed set,
    API-error text, and stored reasoning that contains a 'Score:' field (which could indicate an unparsed reply).
    All such replies found (5, question 4 of the EWACS runs) were inspected: each is a hypothetical statement
    ('a positive rechallenge would warrant a Score: 2') in a reply whose score was parsed correctly.
    Questions that a file did not regenerate are checked too (their scores come from the baseline run)."""
    rows = []
    for name in ["baseline", "ewacs_run", "ewacs_pilot", "iwas_q2_q5_q10", "iwas_q5", "iwas_q2", "iwas_q10", "grid"]:
        d = load(name)
        for q in QUESTIONS:
            c = f"q{q}_score"
            if c not in d:
                continue
            s = pd.to_numeric(d[c], errors="coerce")
            rc = f"q{q}_reasoning"
            r = d[rc].astype(str) if rc in d else None
            rows.append({"file": name, "question": f"Q{q}", "n": len(d), "missing": int(s.isna().sum()),
                         "not_allowed": int((~s.dropna().isin(list(ALLOWED_BASELINE[q]))).sum()),
                         "api_error_text": int(r.str.contains("API error|Batch error", case=False).sum()) if r is not None else None,
                         "score_field_in_reasoning": int(r.str.contains(r"\bScore\s*:", regex=True).sum()) if r is not None else None,
                         "reasoning_stored": r is not None})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "output_qc.csv"), index=False)
    for k in ("missing", "not_allowed", "api_error_text", "score_field_in_reasoning"):
        R[f"QC_TOTAL_{k.upper()}"] = int(pd.to_numeric(t[k]).fillna(0).sum())
    R["QC_N_SCORES"] = int(t["n"].sum())
    return t


def main(argv=None):
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/robustness")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    R = {}
    base, ew, grid = load("baseline"), load("ewacs_run"), load("grid")
    runs = {"iwas_q2_q5_q10": load("iwas_q2_q5_q10"), "iwas_q5": load("iwas_q5")}
    clf, g, cases, temps = analyse_classification(base, ew, grid, R, a.out, rng)
    tinf, pr = analyse_temperature(ew, runs, g, cases, temps, R, a.out, rng)
    infl = question_influence(R, a.out)
    qc = output_qc(R, a.out)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2, sort_keys=True)
    show = ["dataset", "predictor", "accuracy", "balanced_accuracy", "macro_f1", "kappa", "weighted_kappa"]
    md = ["# Robustness analyses", "", "## A. Classification performance", clf[show].to_markdown(index=False), "",
          "## B. Temperature effect", tinf.round(4).to_markdown(index=False), "", pr.round(3).to_markdown(index=False), "",
          "## D. Output quality control (all files)",
          f"- {R['QC_N_SCORES']} scores: missing {R['QC_TOTAL_MISSING']}, not allowed {R['QC_TOTAL_NOT_ALLOWED']}, "
          f"API-error text {R['QC_TOTAL_API_ERROR_TEXT']}, 'Score:' field inside the stored reasoning "
          f"{R['QC_TOTAL_SCORE_FIELD_IN_REASONING']} (all hypothetical statements on inspection; see output_qc docstring)"]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
