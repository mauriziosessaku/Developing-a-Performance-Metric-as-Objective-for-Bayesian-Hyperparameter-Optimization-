"""Post hoc analyses added in the revision (manuscript Sections 2.8 and 3.2, 3.5-3.7, Table 2; Online Resource
Tables S8-S10 and Figure S9). Runs only on deposited model outputs; no model queries.

  - 723-case baseline: category agreement (questions 2-10 totals), mean totals, correlation, expert category
    distribution, non-zero rates per question.
  - Semantic vs logical agreement: reasoning cosine in score-concordant vs discordant pairs, and its relation to
    the LLM-as-judge rating.
  - EWACS run vs baseline on the same 100 cases: question-level agreement, swap decomposition by question,
    stratification by temperature, representativeness of the subset.
  - All runs on those 100 cases, by the questions each run regenerated (Table 2).
  - Phase 1 grid sweep (100 cases x 10 temperatures): fixed temperatures, label-free policies (cross-validated
    global temperature, majority vote), reference-informed selection, best-of-k, instability flag, results by
    expert category.
  - Optional: pre-consensus inter-assessor agreement (--raters, long format CASE_ID, ASSESSOR, Q2_Score..Q10_Score).

Expert-label corrections in data/cases/corrections.csv are applied on load unless --no-corrections is given.

Usage (all defaults point to data/):  python -m naranjo_bo.revision --out results/revision
"""

import argparse
import json
import os
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy as shannon_entropy

from .data import path as _data_path
from .data import read_any as _read_any

QUESTIONS = list(range(2, 11))
CLASSES = ["Doubtful", "Possible", "Probable", "Definite"]
# Raw Shannon entropy (bits) of expert scores, N = 723 (manuscript Table 1).
# Used only if --baseline is not supplied.
H_TABLE1 = {2: 0.077, 3: 0.079, 4: 0.015, 5: 0.751, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.445}
SEED = 20261129
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
CORRECTED = True


def read_any(path):
    if path is None:
        return None
    return _read_any(path, corrected=CORRECTED)


def naranjo_class(total):
    if pd.isna(total):
        return np.nan
    if total <= 0:
        return "Doubtful"
    if total <= 4:
        return "Possible"
    if total <= 8:
        return "Probable"
    return "Definite"


def exp_cols():
    return [f"Q{q}_Score" for q in QUESTIONS]


def llm_cols(suffix=""):
    return [f"q{q}_score{suffix}" for q in QUESTIONS]


def pct(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100.0 * float(x), nd)


def fmt_p(p):
    """p-value with its relation sign, for text such as 'p [[KEY]]' -> 'p = 0.034' or 'p < 0.001'."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return None
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def rnd(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def entropy_weights(baseline):
    if baseline is None:
        return dict(H_TABLE1)
    H = {}
    for q in QUESTIONS:
        s = baseline[f"Q{q}_Score"].dropna()
        p = np.array(list(Counter(s).values()), dtype=float) / len(s)
        H[q] = float(shannon_entropy(p, base=2))
    return H


def ewacs_row(row, H):
    """EWACS = sum_q H(q) * [cos_q - (1 - a_q)/2]; a_q = +1 agree, -1 disagree."""
    total = 0.0
    for q in QUESTIONS:
        if H[q] == 0:
            continue
        cos = row.get(f"q{q}_cosine", np.nan)
        e, l = row.get(f"Q{q}_Score", np.nan), row.get(f"q{q}_score", np.nan)
        if pd.isna(cos) or pd.isna(e) or pd.isna(l):
            return np.nan
        penalty = 0.0 if e == l else 1.0
        total += H[q] * (float(cos) - penalty)
    return total


def add_totals(df, llm_suffix=""):
    df = df.copy()
    df["expert_total"] = df[exp_cols()].sum(axis=1, min_count=len(QUESTIONS))
    df["expert_class"] = df["expert_total"].apply(naranjo_class)
    lc = llm_cols(llm_suffix)
    df["llm_total"] = df[lc].sum(axis=1, min_count=len(QUESTIONS))
    df["llm_class"] = df["llm_total"].apply(naranjo_class)
    df["correct"] = (df["llm_class"] == df["expert_class"]).astype(float)
    df.loc[df["llm_class"].isna(), "correct"] = np.nan
    return df


def mode_with_tiebreak(values, temps):
    """Most frequent score; ties broken by the score produced at the lowest temperature."""
    vals = [(v, t) for v, t in zip(values, temps) if not pd.isna(v)]
    if not vals:
        return np.nan
    c = Counter(v for v, _ in vals)
    top = max(c.values())
    cands = {v for v, n in c.items() if n == top}
    if len(cands) == 1:
        return cands.pop()
    for v, t in sorted(vals, key=lambda x: x[1]):
        if v in cands:
            return v
    return sorted(cands)[0]


# --------------------------------------------------------------------------
# A. 723-case baseline checks
# --------------------------------------------------------------------------
def analyse_baseline(base, R, lines):
    b = add_totals(base)
    R["BASE723_N"] = int(len(b))
    R["BASE723_AGREE_Q2Q10"] = pct(b["correct"].mean())
    if "Result_Outcome" in b.columns:
        exp_out = b["Result_Outcome"].astype(str).str.strip().str.capitalize()
        R["BASE723_AGREE_RESULTOUTCOME"] = pct((exp_out == b["llm_class"]).mean())
    if "Result_Final_Score" in b.columns:
        R["BASE723_EXPERT_MEAN_RESULTFINAL"] = rnd(b["Result_Final_Score"].mean(), 2)
    R["BASE723_EXPERT_MEAN_Q2Q10"] = rnd(b["expert_total"].mean(), 2)
    R["BASE723_LLM_MEAN_Q2Q10"] = rnd(b["llm_total"].mean(), 2)
    ok = b[["expert_total", "llm_total"]].dropna()
    r, p = stats.pearsonr(ok["expert_total"], ok["llm_total"])
    R["BASE723_PEARSON_R_Q2Q10"], R["BASE723_PEARSON_P_Q2Q10"] = rnd(r, 2), fmt_p(p)

    # FAERS/Naranjo ceiling: observed distribution of expert totals and categories
    R["EXPERT_TOTAL_MAX_Q2Q10"] = rnd(b["expert_total"].max(), 0)
    R["EXPERT_TOTAL_MIN_Q2Q10"] = rnd(b["expert_total"].min(), 0)
    for c in CLASSES:
        R[f"EXPERT_N_{c.upper()}"] = int((b["expert_class"] == c).sum())
        R[f"EXPERT_PCT_{c.upper()}"] = pct((b["expert_class"] == c).mean())
        R[f"LLM_N_{c.upper()}"] = int((b["llm_class"] == c).sum())
    if "Q1_Score" in b.columns:
        R["Q1_POSITIVE_PCT"] = pct((b["Q1_Score"] > 0).mean())
    for q in QUESTIONS:
        R[f"EXPERT_NONZERO_PCT_Q{q}"] = pct((b[f"Q{q}_Score"] != 0).mean())
        R[f"EXPERT_POSITIVE_PCT_Q{q}"] = pct((b[f"Q{q}_Score"] > 0).mean())

    # Question-level agreement and Cohen's kappa (Table 1), and the counterfactual of expert-matching Q2 answers
    from sklearn.metrics import cohen_kappa_score
    for q in QUESTIONS:
        e_, l_ = b[f"Q{q}_Score"], b[f"q{q}_score"]
        R[f"BASE723_AGREE_Q{q}"] = pct((e_ == l_).mean())
        R[f"BASE723_KAPPA_Q{q}"] = rnd(cohen_kappa_score(e_, l_), 3) if e_.nunique() > 1 or l_.nunique() > 1 else None
    cf = b.copy()
    cf["q2_score"] = cf["Q2_Score"]
    cf = add_totals(cf)
    R["BASE723_AGREE_IF_Q2_EXPERT"] = pct(cf["correct"].mean())

    # Editorial comment 5: use of 0 on Q5
    R["Q5_EXPERT_ZERO_N"] = int((b["Q5_Score"] == 0).sum())
    R["Q5_LLM_ZERO_N"] = int((b["q5_score"] == 0).sum())
    R["Q5_EXPERT_VALUES"] = ", ".join(str(int(v)) for v in sorted(b["Q5_Score"].dropna().unique()))
    R["Q5_LLM_VALUES"] = ", ".join(str(int(v)) for v in sorted(b["q5_score"].dropna().unique()))

    lines += [
        "## A. 723-case baseline (T = 0)",
        f"- Classification agreement, expert and LLM both summed over Q2-Q10: {R['BASE723_AGREE_Q2Q10']}%",
        f"- Classification agreement, expert Result_Outcome vs LLM Q2-Q10: {R.get('BASE723_AGREE_RESULTOUTCOME')}%",
        f"- Expert mean total Result_Final_Score: {R.get('BASE723_EXPERT_MEAN_RESULTFINAL')}; Q2-Q10 sum: {R['BASE723_EXPERT_MEAN_Q2Q10']}; LLM Q2-Q10: {R['BASE723_LLM_MEAN_Q2Q10']}",
        f"- Pearson r (Q2-Q10 totals): {R['BASE723_PEARSON_R_Q2Q10']} (p {R['BASE723_PEARSON_P_Q2Q10']})",
        f"- Expert categories (Q2-Q10): " + ", ".join(f"{c} {R['EXPERT_N_' + c.upper()]}" for c in CLASSES),
        f"- Max expert Q2-Q10 total: {R['EXPERT_TOTAL_MAX_Q2Q10']}",
        f"- Question agreement (%): " + ", ".join(f"Q{q} {R['BASE723_AGREE_Q' + str(q)]}" for q in QUESTIONS),
        f"- Category agreement if the model's Q2 equalled the expert's: {R['BASE723_AGREE_IF_Q2_EXPERT']}%",
        f"- Q5 zeros: expert {R['Q5_EXPERT_ZERO_N']}, LLM {R['Q5_LLM_ZERO_N']} (values expert {R['Q5_EXPERT_VALUES']}; LLM {R['Q5_LLM_VALUES']})",
        "",
    ]
    return b


# --------------------------------------------------------------------------
# E. semantic vs logical agreement (baseline)
# --------------------------------------------------------------------------
def analyse_semantic(base, sim, H, R, lines, out):
    from sklearn.metrics import roc_auc_score

    df = base.copy()
    if sim is not None:
        keep = ["CASE_ID"] + [c for c in sim.columns if c.endswith("_cosine")]
        df = df.merge(sim[keep].drop_duplicates("CASE_ID"), on="CASE_ID", how="left", suffixes=("", "_sim"))
    if not any(f"q{q}_cosine" in df.columns for q in QUESTIONS):
        lines += ["## E. Semantic vs logical agreement", "- skipped: no q{q}_cosine columns (supply --similarity)", ""]
        return
    rows = []
    for q in QUESTIONS:
        cc, lk = f"q{q}_cosine", f"q{q}_likert"
        if cc not in df.columns:
            continue
        d = df[[cc, f"Q{q}_Score", f"q{q}_score"] + ([lk] if lk in df.columns else [])].dropna()
        agree = (d[f"Q{q}_Score"] == d[f"q{q}_score"])
        row = {"question": f"Q{q}", "n": len(d), "cos_mean_agree": d.loc[agree, cc].mean(),
               "cos_mean_disagree": d.loc[~agree, cc].mean(), "n_disagree": int((~agree).sum())}
        if agree.nunique() == 2:
            row["auc_cos_for_score_agreement"] = roc_auc_score(agree.astype(int), d[cc])
            thr = d.loc[agree, cc].median()
            row["pct_discordant_with_cos_ge_median_concordant"] = (d.loc[~agree, cc] >= thr).mean()
        if lk in d.columns:
            lkv = pd.to_numeric(d[lk], errors="coerce")
            row["spearman_cos_likert"] = stats.spearmanr(d[cc], lkv, nan_policy="omit").correlation
            row["likert_mean"] = lkv.mean()
            if (~agree).any():
                row["pct_discordant_likert_ge4"] = (lkv[~agree] >= 4).mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "semantic_vs_logical.csv"), index=False)
    for q in (5, 10):
        r = t[t["question"] == f"Q{q}"]
        if r.empty:
            continue
        r = r.iloc[0]
        R[f"COS_Q{q}_AGREE"] = rnd(r.get("cos_mean_agree"))
        R[f"COS_Q{q}_DISAGREE"] = rnd(r.get("cos_mean_disagree"))
        R[f"AUC_COS_Q{q}"] = rnd(r.get("auc_cos_for_score_agreement"), 2)
        R[f"Q{q}_DISCORDANT_HIGHCOS_PCT"] = pct(r.get("pct_discordant_with_cos_ge_median_concordant"))
        R[f"RHO_COS_LIKERT_Q{q}"] = rnd(r.get("spearman_cos_likert"), 2)
        R[f"Q{q}_DISCORDANT_LIKERT4_PCT"] = pct(r.get("pct_discordant_likert_ge4"))
        R[f"Q{q}_N_DISCORDANT"] = int(r.get("n_disagree", 0))
    # case-level EWACS vs mean Likert on informative questions
    if all(f"q{q}_likert" in df.columns for q in (5, 10)):
        df["ewacs"] = df.apply(lambda r: ewacs_row(r, H), axis=1)
        df["likert_inf"] = df[["q5_likert", "q10_likert"]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        d = df[["ewacs", "likert_inf"]].dropna()
        if len(d) > 10:
            R["RHO_EWACS_LIKERT"] = rnd(stats.spearmanr(d["ewacs"], d["likert_inf"]).correlation, 2)
    lines += ["## E. Semantic vs logical agreement (baseline, N = 723)", t.round(3).to_markdown(index=False),
              f"- Spearman EWACS vs mean Likert (Q5, Q10): {R.get('RHO_EWACS_LIKERT')}", ""]


# --------------------------------------------------------------------------
# C. multi-temperature runs
# --------------------------------------------------------------------------
def prepare_runs(runs, H, exp_ref=None):
    r = runs.copy()
    # Expert columns may be absent in some exports; merge them from the EWACS/baseline file
    if exp_ref is not None and not all(c in r.columns for c in exp_cols()):
        r = r.drop(columns=[c for c in exp_cols() if c in r.columns]).merge(
            exp_ref[["CASE_ID"] + exp_cols()].drop_duplicates("CASE_ID"), on="CASE_ID", how="left")
    r = add_totals(r)
    r["valid"] = r["llm_total"].notna()
    r["ewacs"] = r.apply(lambda x: ewacs_row(x, H), axis=1)
    if "similarity_cwcs" not in r.columns and "cwcs" in r.columns:
        r["similarity_cwcs"] = r["cwcs"]
    r["temperature"] = r["temperature"].astype(float)
    return r


def analyse_runs(r, base100, R, lines, out, tag=""):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold

    K = tag
    rng = np.random.default_rng(SEED)
    v = r[r["valid"]].copy()
    temps = sorted(v["temperature"].unique())
    cases = sorted(v["CASE_ID"].unique())
    R[f"RUNS_N_CASES{K}"] = len(cases)
    R[f"RUNS_N_TEMPS{K}"] = len(temps)
    R[f"RUNS_T_MIN{K}"] = rnd(min(temps), 2)
    R[f"RUNS_T_MAX{K}"] = rnd(max(temps), 2)
    R[f"RUNS_INVALID_ROWS{K}"] = int((~r["valid"]).sum())

    # C1 fixed-temperature policies (same prompt format as the optimisation runs)
    ft = v.groupby("temperature").agg(agreement=("correct", "mean"), n=("correct", "size"),
                                       mean_cwcs=("similarity_cwcs", "mean"), mean_ewacs=("ewacs", "mean")).reset_index()
    ft.to_csv(os.path.join(out, f"fixed_temperature{K}.csv"), index=False)
    R[f"FIXED_T_MEAN{K}"] = pct(ft["agreement"].mean())
    R[f"FIXED_T_MIN{K}"] = pct(ft["agreement"].min())
    R[f"FIXED_T_MAX{K}"] = pct(ft["agreement"].max())
    R[f"FIXED_T_ARGMAX{K}"] = rnd(ft.loc[ft["agreement"].idxmax(), "temperature"], 2)
    low = ft.loc[ft["temperature"].idxmin()]
    R[f"FIXED_T_LOWEST_T{K}"] = rnd(low["temperature"], 2)
    R[f"FIXED_T_LOWEST_AGREE{K}"] = pct(low["agreement"])
    rho = stats.spearmanr(ft["temperature"], ft["agreement"])
    R[f"FIXED_T_SPEARMAN{K}"], R[f"FIXED_T_SPEARMAN_P{K}"] = rnd(rho.correlation, 2), fmt_p(rho.pvalue)

    # per-case matrix helpers
    by_case = {c: g.sort_values("temperature") for c, g in v.groupby("CASE_ID")}
    exp_cls = {c: g["expert_class"].iloc[0] for c, g in by_case.items()}

    # C3 label-free majority vote (self-consistency) across temperatures
    def vote(g):
        s = {q: mode_with_tiebreak(g[f"q{q}_score"].tolist(), g["temperature"].tolist()) for q in QUESTIONS}
        return naranjo_class(sum(s.values()))
    mv = {c: vote(g) for c, g in by_case.items()}
    R[f"MV_AGREE{K}"] = pct(np.mean([mv[c] == exp_cls[c] for c in cases]))
    mv_low = {c: vote(g[g["temperature"] <= 1.0]) if (g["temperature"] <= 1.0).any() else np.nan for c, g in by_case.items()}
    R[f"MV_LOWT_AGREE{K}"] = pct(np.nanmean([float(mv_low[c] == exp_cls[c]) if isinstance(mv_low[c], str) else np.nan for c in cases]))
    medtot = {c: naranjo_class(np.median(g["llm_total"])) for c, g in by_case.items()}
    R[f"MEDTOT_AGREE{K}"] = pct(np.mean([medtot[c] == exp_cls[c] for c in cases]))

    # Label-free instability flag: share of runs whose class equals the modal class
    stab = {c: Counter(g["llm_class"]).most_common(1)[0][1] / len(g) for c, g in by_case.items()}
    mv_correct = np.array([mv[c] == exp_cls[c] for c in cases], dtype=int)
    stab_arr = np.array([stab[c] for c in cases])
    R[f"STABILITY_MEDIAN{K}"] = rnd(np.median(stab_arr), 2)
    stable = stab_arr >= 0.8
    R[f"STABLE_N{K}"], R[f"UNSTABLE_N{K}"] = int(stable.sum()), int((~stable).sum())
    R[f"STABLE_AGREE{K}"] = pct(mv_correct[stable].mean()) if stable.any() else None
    R[f"UNSTABLE_AGREE{K}"] = pct(mv_correct[~stable].mean()) if (~stable).any() else None
    R[f"INSTAB_AUC{K}"] = rnd(roc_auc_score(1 - mv_correct, 1 - stab_arr), 2) if len(set(mv_correct)) == 2 else None

    # C4 selections against the expert reference (retrospective ceilings)
    def pick(g, col):
        g = g.dropna(subset=[col])
        return g.loc[g[col].idxmax()] if len(g) else None
    sel_cwcs = {c: pick(g, "similarity_cwcs") for c, g in by_case.items()}
    sel_ewacs = {c: pick(g, "ewacs") for c, g in by_case.items()}
    R[f"ORACLE_CWCS_AGREE{K}"] = pct(np.mean([s["correct"] for s in sel_cwcs.values() if s is not None]))
    R[f"ORACLE_EWACS_AGREE{K}"] = pct(np.mean([s["correct"] for s in sel_ewacs.values() if s is not None]))
    R[f"ORACLE_CLASS_AGREE{K}"] = pct(np.mean([g["correct"].max() for g in by_case.values()]))
    tstar = pd.Series({c: s["temperature"] for c, s in sel_ewacs.items() if s is not None})
    R[f"EWACS_TSTAR_MEDIAN{K}"] = rnd(tstar.median(), 2)
    R[f"EWACS_TSTAR_PCT_LE01{K}"] = pct((tstar <= 0.1).mean())
    R[f"EWACS_TSTAR_PCT_GE19{K}"] = pct((tstar >= 1.9).mean())

    # C5 best-of-k ceiling: choose the run with the highest EWACS among k random runs
    kmax = min(len(temps), 20)
    # pad per-case arrays to (n_cases, max_runs); missing metric -> -inf so it is never selected
    mx = max(len(g) for g in by_case.values())
    n_c = len(cases)
    E = np.full((n_c, mx), -np.inf)
    Cw = np.full((n_c, mx), -np.inf)
    Y = np.zeros((n_c, mx))
    L = np.zeros(n_c, dtype=int)
    for i, c in enumerate(cases):
        g = by_case[c]
        m = len(g)
        L[i] = m
        E[i, :m] = np.nan_to_num(g["ewacs"].to_numpy(dtype=float), nan=-np.inf)
        Cw[i, :m] = np.nan_to_num(g["similarity_cwcs"].to_numpy(dtype=float), nan=-np.inf)
        Y[i, :m] = g["correct"].to_numpy(dtype=float)
    curve = []
    n_rep = 500
    rows_idx = np.arange(n_c)[:, None]
    for k in range(1, kmax + 1):
        accs_e, accs_c = np.empty(n_rep), np.empty(n_rep)
        for rep in range(n_rep):
            key = rng.random((n_c, mx))
            key[np.arange(mx)[None, :] >= L[:, None]] = np.inf  # padded slots never drawn
            draw = np.argsort(key, axis=1)[:, :k]
            de, dc = E[rows_idx, draw], Cw[rows_idx, draw]
            be = draw[np.arange(n_c), np.argmax(de, axis=1)]
            bc_ = draw[np.arange(n_c), np.argmax(dc, axis=1)]
            accs_e[rep] = Y[np.arange(n_c), be].mean()
            accs_c[rep] = Y[np.arange(n_c), bc_].mean()
        curve.append({"k": k, "agree_ewacs_select": accs_e.mean(), "agree_cwcs_select": accs_c.mean(),
                      "sd_ewacs": accs_e.std()})
    cv = pd.DataFrame(curve)
    cv.to_csv(os.path.join(out, f"best_of_k{K}.csv"), index=False)
    for k in (1, 2, 3, 5, 10, kmax):
        row = cv[cv["k"] == k]
        if len(row):
            R[f"BESTOF{k}_EWACS{K}" if k != kmax else f"BESTOFMAX_EWACS{K}"] = pct(row["agree_ewacs_select"].iloc[0])
    R[f"BESTOF_KMAX{K}"] = kmax
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(cv["k"], 100 * cv["agree_ewacs_select"], marker="o", label="Select run with highest EWACS")
        ax.plot(cv["k"], 100 * cv["agree_cwcs_select"], marker="s", label="Select run with highest CWCS")
        ax.axhline(R[f"MV_AGREE{K}"], ls="--", color="grey", label="Label-free majority vote (all runs)")
        if base100 is not None:
            ax.axhline(R.get("BASE100_AGREE", np.nan), ls=":", color="black", label="Baseline batch, T = 0")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Number of temperature runs available per case (k)")
        ax.set_ylabel("Classification agreement (%)")
        ax.legend(fontsize=7, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"bestofk{K}.png"), dpi=300)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)

    # C2 cross-validated global temperature (choose T on training folds by mean metric)
    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    cases_arr = np.array(cases)
    acc_cw, acc_ew = [], []
    for tr, te in kf.split(cases_arr):
        trd = v[v["CASE_ID"].isin(cases_arr[tr])]
        ted = v[v["CASE_ID"].isin(cases_arr[te])]
        for col, acc in (("similarity_cwcs", acc_cw), ("ewacs", acc_ew)):
            m = trd.groupby("temperature")[col].mean()
            if m.dropna().empty:
                continue
            tbest = m.idxmax()
            acc.extend(ted[ted["temperature"] == tbest]["correct"].tolist())
    R[f"CV_GLOBAL_T_CWCS_AGREE{K}"] = pct(np.mean(acc_cw)) if acc_cw else None
    R[f"CV_GLOBAL_T_EWACS_AGREE{K}"] = pct(np.mean(acc_ew)) if acc_ew else None

    # C7 predicted case-specific temperature from observable, label-free features
    feats = []
    for c, g in by_case.items():
        txt = str(g["narrative_clean"].iloc[0]) if "narrative_clean" in g.columns else ""
        lowrun = g.iloc[0]  # lowest-temperature run of the same format
        feats.append({
            "CASE_ID": c, "n_chars": len(txt), "n_words": len(txt.split()),
            "low_total": lowrun["llm_total"], "low_q2": lowrun["q2_score"], "low_q5": lowrun["q5_score"],
            "low_q10": lowrun["q10_score"], "stability": stab[c],
        })
    F = pd.DataFrame(feats).set_index("CASE_ID").loc[tstar.index]
    X = F.fillna(F.median()).values
    X = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    y = tstar.values
    pred = np.zeros_like(y, dtype=float)
    for tr, te in kf.split(X):
        mdl = Ridge(alpha=1.0).fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    R[f"PRED_T_RHO{K}"] = rnd(stats.spearmanr(pred, y).correlation, 2)
    acc_pred = []
    for c, tp in zip(tstar.index, pred):
        g = by_case[c]
        acc_pred.append(g.loc[(g["temperature"] - tp).abs().idxmin(), "correct"])
    R[f"PRED_T_AGREE{K}"] = pct(np.mean(acc_pred))

    # C8 sensitivity by expert Naranjo category
    rows = []
    for cat in CLASSES:
        cs = [c for c in cases if exp_cls[c] == cat]
        if not cs:
            continue
        sub = v[v["CASE_ID"].isin(cs)]
        lo = sub[sub["temperature"] <= 0.5]["correct"].mean()
        hi = sub[sub["temperature"] >= 1.5]["correct"].mean()
        sd_tot = sub.groupby("CASE_ID")["llm_total"].std().mean()
        flip = np.mean([by_case[c]["llm_class"].nunique() > 1 for c in cs])
        rows.append({"expert_category": cat, "n_cases": len(cs),
                     "fixed_T_mean_agreement": sub.groupby("temperature")["correct"].mean().mean(),
                     "agreement_T_le_0.5": lo, "agreement_T_ge_1.5": hi,
                     "mean_within_case_SD_total": sd_tot, "pct_cases_class_changes_across_T": flip,
                     "oracle_ewacs_agreement": np.mean([sel_ewacs[c]["correct"] for c in cs if sel_ewacs[c] is not None]),
                     "majority_vote_agreement": np.mean([mv[c] == cat for c in cs])})
    bc = pd.DataFrame(rows)
    bc.to_csv(os.path.join(out, f"by_category{K}.csv"), index=False)
    for _, rr in bc.iterrows():
        P = rr["expert_category"].upper()
        R[f"{P}_N{K}"] = int(rr["n_cases"])
        R[f"{P}_FIXED_MEAN{K}"] = pct(rr["fixed_T_mean_agreement"])
        R[f"{P}_LOWT{K}"] = pct(rr["agreement_T_le_0.5"])
        R[f"{P}_HIGHT{K}"] = pct(rr["agreement_T_ge_1.5"])
        R[f"{P}_SD_TOTAL{K}"] = rnd(rr["mean_within_case_SD_total"], 2)
        R[f"{P}_FLIP_PCT{K}"] = pct(rr["pct_cases_class_changes_across_T"])
        R[f"{P}_ORACLE{K}"] = pct(rr["oracle_ewacs_agreement"])
        R[f"{P}_MV{K}"] = pct(rr["majority_vote_agreement"])

    lines += [
        f"## C. Multi-temperature runs{(' ' + K) if K else ''}",
        f"- {len(cases)} cases x {len(temps)} temperatures (T {R[f'RUNS_T_MIN{K}']} to {R[f'RUNS_T_MAX{K}']}); invalid rows {R[f'RUNS_INVALID_ROWS{K}']}",
        f"- Fixed-temperature agreement: mean {R[f'FIXED_T_MEAN{K}']}% (range {R[f'FIXED_T_MIN{K}']}-{R[f'FIXED_T_MAX{K}']}%); lowest T {R[f'FIXED_T_LOWEST_T{K}']}: {R[f'FIXED_T_LOWEST_AGREE{K}']}%; Spearman(T, agreement) {R[f'FIXED_T_SPEARMAN{K}']} (p {R[f'FIXED_T_SPEARMAN_P{K}']})",
        f"- Cross-validated global T: CWCS-chosen {R[f'CV_GLOBAL_T_CWCS_AGREE{K}']}%, EWACS-chosen {R[f'CV_GLOBAL_T_EWACS_AGREE{K}']}%",
        f"- Label-free majority vote: all runs {R[f'MV_AGREE{K}']}%, runs T<=1 {R[f'MV_LOWT_AGREE{K}']}%; median total {R[f'MEDTOT_AGREE{K}']}%",
        f"- Predicted case temperature (ridge, 10-fold): rho {R[f'PRED_T_RHO{K}']}, agreement {R[f'PRED_T_AGREE{K}']}%",
        f"- Instability flag (modal-class share < 0.8): stable {R[f'STABLE_N{K}']} cases ({R[f'STABLE_AGREE{K}']}% correct), unstable {R[f'UNSTABLE_N{K}']} ({R[f'UNSTABLE_AGREE{K}']}%), AUC {R.get(f'INSTAB_AUC{K}')}",
        f"- Selection against the reference: by CWCS {R[f'ORACLE_CWCS_AGREE{K}']}%, by EWACS {R[f'ORACLE_EWACS_AGREE{K}']}%, any run correct {R[f'ORACLE_CLASS_AGREE{K}']}%",
        f"- Best-of-k (EWACS): k=1 {R.get(f'BESTOF1_EWACS{K}')}%, k=3 {R.get(f'BESTOF3_EWACS{K}')}%, k=5 {R.get(f'BESTOF5_EWACS{K}')}%, k={kmax} {R.get(f'BESTOFMAX_EWACS{K}')}%",
        f"- EWACS-selected T*: median {R[f'EWACS_TSTAR_MEDIAN{K}']}, <=0.1 {R[f'EWACS_TSTAR_PCT_LE01{K}']}%, >=1.9 {R[f'EWACS_TSTAR_PCT_GE19{K}']}%",
        "", "By expert category:", bc.round(3).to_markdown(index=False), "",
    ]


# --------------------------------------------------------------------------
# D. reproduce the EWACS 100-case result
# --------------------------------------------------------------------------
def analyse_ewacs_file(ew, base, R, lines):
    e = add_totals(ew)
    R["EWACS_FILE_N"] = int(len(e))
    R["EWACS_FILE_AGREE"] = pct(e["correct"].mean())
    if "temperature" in e.columns:
        t = e["temperature"].astype(float)
        R["EWACS_FILE_T_LT01_N"] = int((t < 0.1).sum())
        R["EWACS_FILE_T_GT10_N"] = int((t > 1.0).sum())
        R["EWACS_FILE_AGREE_T_LT01"] = pct(e.loc[t < 0.1, "correct"].mean())
        R["EWACS_FILE_AGREE_T_GT10"] = pct(e.loc[t > 1.0, "correct"].mean())
    base100 = None
    if base is not None:
        b = add_totals(base)
        base100 = b[b["CASE_ID"].isin(e["CASE_ID"])]
        R["BASE100_N"] = int(len(base100))
        R["BASE100_AGREE"] = pct(base100["correct"].mean())
        # does the baseline batch agree with the EWACS-run case at near-zero T?
        m = e[["CASE_ID", "temperature", "llm_class"]].merge(base100[["CASE_ID", "llm_class"]], on="CASE_ID",
                                                              suffixes=("_ewacs", "_base"))
        near0 = m[m["temperature"].astype(float) < 0.1]
        if len(near0):
            R["EWACS_NEAR0_SAMECLASS_AS_BASELINE_PCT"] = pct((near0["llm_class_ewacs"] == near0["llm_class_base"]).mean())
    lines += ["## D. EWACS 100-case file",
              f"- Agreement {R['EWACS_FILE_AGREE']}% (N = {R['EWACS_FILE_N']}); baseline same cases {R.get('BASE100_AGREE')}%",
              f"- Selected T < 0.1: {R.get('EWACS_FILE_T_LT01_N')} cases ({R.get('EWACS_FILE_AGREE_T_LT01')}% correct); T > 1.0: {R.get('EWACS_FILE_T_GT10_N')} ({R.get('EWACS_FILE_AGREE_T_GT10')}%)",
              f"- Near-zero-T EWACS runs with same class as baseline batch: {R.get('EWACS_NEAR0_SAMECLASS_AS_BASELINE_PCT')}%",
              ""]
    return base100


# --------------------------------------------------------------------------
# G. where does the EWACS-run gain come from? (question-level decomposition)
# --------------------------------------------------------------------------
def analyse_gain_decomposition(ew, base, R, lines, out):
    from collections import Counter
    from scipy.stats import hypergeom
    b = base[["CASE_ID"] + llm_cols()].rename(columns={c: c + "_b" for c in llm_cols()})
    m = ew.merge(b, on="CASE_ID")
    exp_cls = m[exp_cols()].sum(axis=1).apply(naranjo_class)
    bcols = [c + "_b" for c in llm_cols()]
    ecols = llm_cols()

    def agree(cols):
        return (m[cols].sum(axis=1).apply(naranjo_class) == exp_cls).mean()

    rows = []
    for q in QUESTIONS:
        swap_in = [f"q{k}_score" if k == q else f"q{k}_score_b" for k in QUESTIONS]
        swap_out = [f"q{k}_score_b" if k == q else f"q{k}_score" for k in QUESTIONS]
        rows.append({"question": f"Q{q}",
                     "agree_expert_baseline": (m[f"q{q}_score_b"] == m[f"Q{q}_Score"]).mean(),
                     "agree_expert_ewacs_run": (m[f"q{q}_score"] == m[f"Q{q}_Score"]).mean(),
                     "category_agree_baseline_plus_this_q_from_ewacs_run": agree(swap_in),
                     "category_agree_ewacs_run_with_this_q_from_baseline": agree(swap_out)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "gain_decomposition.csv"), index=False)
    q2 = t[t.question == "Q2"].iloc[0]
    R["Q2_AGREE_BASE100"] = pct(q2["agree_expert_baseline"])
    R["Q2_AGREE_EWACSRUN"] = pct(q2["agree_expert_ewacs_run"])
    R["SWAP_Q2_IN"] = pct(q2["category_agree_baseline_plus_this_q_from_ewacs_run"])
    R["SWAP_Q2_OUT"] = pct(q2["category_agree_ewacs_run_with_this_q_from_baseline"])
    for q in (5, 10):
        r_ = t[t.question == f"Q{q}"].iloc[0]
        R[f"Q{q}_AGREE_BASE100"] = pct(r_["agree_expert_baseline"])
        R[f"Q{q}_AGREE_EWACSRUN"] = pct(r_["agree_expert_ewacs_run"])
    tr = Counter(zip(m["q2_score_b"], m["q2_score"]))
    R["Q2_N_2TO0"] = int(tr.get((2, 0), 0))
    R["Q2_N_0TO2"] = int(tr.get((0, 2), 0))
    R["EXPERT_Q2_ZERO_PCT_100"] = pct((m["Q2_Score"] == 0).mean())
    tt = m["temperature"].astype(float)
    for lab, mask in (("LT01", tt < 0.1), ("GT10", tt > 1.0)):
        R[f"Q2_ZERO_BASE_{lab}"] = pct((m.loc[mask, "q2_score_b"] == 0).mean())
        R[f"Q2_ZERO_EWACSRUN_{lab}"] = pct((m.loc[mask, "q2_score"] == 0).mean())
        R[f"CAT_AGREE_BASE_{lab}"] = pct((m.loc[mask, bcols].sum(axis=1).apply(naranjo_class) == exp_cls[mask]).mean())
        R[f"CAT_AGREE_EWACSRUN_{lab}"] = pct((m.loc[mask, ecols].sum(axis=1).apply(naranjo_class) == exp_cls[mask]).mean())
    # representativeness of the 100-case subset
    bb = add_totals(base)
    inside = bb["CASE_ID"].isin(m["CASE_ID"])
    R["BASE_OTHER623_AGREE"] = pct(bb.loc[~inside, "correct"].mean())
    R["SUBSET_DOUBTFUL_PCT"] = pct((bb.loc[inside, "expert_class"] == "Doubtful").mean())
    R["FULL_DOUBTFUL_PCT"] = pct((bb["expert_class"] == "Doubtful").mean())
    k_correct = int(bb["correct"].sum())
    n_sub_correct = int(bb.loc[inside, "correct"].sum())
    R["P_SUBSET_AGREE_AS_LOW"] = f"{hypergeom.cdf(n_sub_correct, len(bb), k_correct, int(inside.sum())):.1e}"
    lines += ["## G. Where the EWACS-run gain comes from (same 100 cases)", t.round(3).to_markdown(index=False),
              f"- Q2 transitions baseline->EWACS run: {dict(tr)}",
              f"- Q2 scored 0 by the model: T<0.1 {R['Q2_ZERO_BASE_LT01']}% -> {R['Q2_ZERO_EWACSRUN_LT01']}%; "
              f"T>1 {R['Q2_ZERO_BASE_GT10']}% -> {R['Q2_ZERO_EWACSRUN_GT10']}% (experts: {R['EXPERT_Q2_ZERO_PCT_100']}%)",
              f"- Category agreement: T<0.1 {R['CAT_AGREE_BASE_LT01']}% -> {R['CAT_AGREE_EWACSRUN_LT01']}%; "
              f"T>1 {R['CAT_AGREE_BASE_GT10']}% -> {R['CAT_AGREE_EWACSRUN_GT10']}%",
              f"- Subset representativeness: baseline agreement other 623 cases {R['BASE_OTHER623_AGREE']}%; Doubtful "
              f"{R['SUBSET_DOUBTFUL_PCT']}% in subset vs {R['FULL_DOUBTFUL_PCT']}% overall; hypergeometric P(subset "
              f"agreement this low | random draw) = {R['P_SUBSET_AGREE_AS_LOW']}", ""]


# --------------------------------------------------------------------------
# H. Phase 1 grid sweep: 100 cases x 10 temperatures, questions 2, 5, 10 regenerated
#    with the optimization prompt; the other questions are taken from the baseline run
#    (as in the IWAS experiments). Selection metric for reference-informed choice: IWAS.
# --------------------------------------------------------------------------
def analyse_grid(grid, base, R, lines, out):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    rng = np.random.default_rng(SEED)
    keep = ["CASE_ID"] + exp_cols() + [f"q{q}_score" for q in QUESTIONS if q not in (2, 5, 10)]
    g = grid[["CASE_ID", "temperature", "iwas", "q2_score", "q5_score", "q10_score"]].merge(
        base[keep].drop_duplicates("CASE_ID"), on="CASE_ID", how="left")
    g = add_totals(g)
    g["temperature"] = g["temperature"].astype(float).round(4)
    cases = sorted(g["CASE_ID"].unique())
    temps = sorted(g["temperature"].unique())
    R["GRID_N_CASES"], R["GRID_N_TEMPS"] = len(cases), len(temps)
    R["GRID_OVERLAP_EWACS"] = None
    bb = add_totals(base)
    b = bb[bb["CASE_ID"].isin(cases)]
    R["GRID_BASE_AGREE"] = pct(b["correct"].mean())
    R["GRID_BASE_Q2_ZERO"] = pct((b["q2_score"] == 0).mean())
    R["GRID_DOUBTFUL_PCT"] = pct((b["expert_class"] == "Doubtful").mean())
    per_t = g.groupby("temperature").agg(category_agreement=("correct", "mean"),
                                         q2_zero=("q2_score", lambda s: (s == 0).mean()),
                                         q2_agree=("q2_score", lambda s: np.nan),
                                         mean_iwas=("iwas", "mean")).reset_index()
    for qq in (2, 5, 10):
        per_t[f"q{qq}_agree"] = g.groupby("temperature").apply(
            lambda d: (d[f"q{qq}_score"] == d[f"Q{qq}_Score"]).mean()).values
    per_t.to_csv(os.path.join(out, "grid_by_temperature.csv"), index=False)
    R["GRID_FIXED_MEAN"] = pct(per_t["category_agreement"].mean())
    R["GRID_FIXED_MIN"] = pct(per_t["category_agreement"].min())
    R["GRID_FIXED_MAX"] = pct(per_t["category_agreement"].max())
    R["GRID_FIXED_T0"] = pct(per_t.loc[per_t["temperature"].idxmin(), "category_agreement"])
    R["GRID_Q2_ZERO_MIN"] = pct(per_t["q2_zero"].min())
    R["GRID_Q2_ZERO_MAX"] = pct(per_t["q2_zero"].max())
    for qq in (2, 5, 10):
        R[f"GRID_Q{qq}_AGREE_MIN"] = pct(per_t[f"q{qq}_agree"].min())
        R[f"GRID_Q{qq}_AGREE_MAX"] = pct(per_t[f"q{qq}_agree"].max())
    rho = stats.spearmanr(per_t["temperature"], per_t["category_agreement"])
    R["GRID_SPEARMAN"], R["GRID_SPEARMAN_P"] = rnd(rho.correlation, 2), fmt_p(rho.pvalue)
    # case-level logistic-type check: correctness vs temperature pooled (Spearman over rows)
    by_case = {c: d.sort_values("temperature") for c, d in g.groupby("CASE_ID")}
    exp_cls = {c: d["expert_class"].iloc[0] for c, d in by_case.items()}

    def vote(d):
        s = {}
        for q in QUESTIONS:
            s[q] = mode_with_tiebreak(d[f"q{q}_score"].tolist(), d["temperature"].tolist())
        return naranjo_class(sum(s.values()))
    mv = {c: vote(d) for c, d in by_case.items()}
    R["GRID_MV_AGREE"] = pct(np.mean([mv[c] == exp_cls[c] for c in cases]))
    mvl = {c: vote(d[d["temperature"] <= 1.0]) for c, d in by_case.items()}
    R["GRID_MV_LOWT_AGREE"] = pct(np.mean([mvl[c] == exp_cls[c] for c in cases]))
    # reference-informed selection (IWAS uses the expert scores)
    def best(d):
        d = d.sort_values(["iwas", "temperature"], ascending=[False, True])
        return d.iloc[0]
    sel = {c: best(d) for c, d in by_case.items()}
    R["GRID_ORACLE_IWAS_AGREE"] = pct(np.mean([s["correct"] for s in sel.values()]))
    R["GRID_ORACLE_CLASS_AGREE"] = pct(np.mean([d["correct"].max() for d in by_case.values()]))
    # best-of-k by IWAS
    mx = len(temps)
    I_ = np.array([by_case[c]["iwas"].to_numpy(float) for c in cases])
    Y_ = np.array([by_case[c]["correct"].to_numpy(float) for c in cases])
    curve = []
    for k in range(1, mx + 1):
        acc = []
        for _ in range(500):
            draw = np.argsort(rng.random(I_.shape), axis=1)[:, :k]
            vals = np.take_along_axis(I_, draw, 1)
            pick = draw[np.arange(len(cases)), np.argmax(vals, 1)]
            acc.append(Y_[np.arange(len(cases)), pick].mean())
        curve.append({"k": k, "agreement_select_by_iwas": np.mean(acc), "sd": np.std(acc)})
    cv = pd.DataFrame(curve)
    cv.to_csv(os.path.join(out, "grid_best_of_k.csv"), index=False)
    for k in (1, 3, 5, mx):
        R[f"GRID_BESTOF{k if k != mx else 'MAX'}"] = pct(cv.loc[cv["k"] == k, "agreement_select_by_iwas"].iloc[0])
    # CV global temperature by mean IWAS
    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    arr = np.array(cases)
    acc = []
    for tr, te in kf.split(arr):
        m_ = g[g["CASE_ID"].isin(arr[tr])].groupby("temperature")["iwas"].mean()
        acc += g[g["CASE_ID"].isin(arr[te]) & (g["temperature"] == m_.idxmax())]["correct"].tolist()
    R["GRID_CV_GLOBAL_T_AGREE"] = pct(np.mean(acc))
    # instability flag
    stab = np.array([Counter(by_case[c]["llm_class"]).most_common(1)[0][1] / len(by_case[c]) for c in cases])
    mvc = np.array([mv[c] == exp_cls[c] for c in cases], dtype=int)
    st = stab >= 0.8
    R["GRID_STABLE_N"], R["GRID_UNSTABLE_N"] = int(st.sum()), int((~st).sum())
    R["GRID_STABLE_AGREE"] = pct(mvc[st].mean()) if st.any() else None
    R["GRID_UNSTABLE_AGREE"] = pct(mvc[~st].mean()) if (~st).any() else None
    R["GRID_INSTAB_AUC"] = rnd(roc_auc_score(1 - mvc, 1 - stab), 2) if len(set(mvc)) == 2 else None
    R["GRID_PCT_CASES_CLASS_CHANGES"] = pct(np.mean([by_case[c]["llm_class"].nunique() > 1 for c in cases]))
    # by expert category
    rows = []
    for cat in CLASSES:
        cs = [c for c in cases if exp_cls[c] == cat]
        if not cs:
            continue
        sub = g[g["CASE_ID"].isin(cs)]
        rows.append({"expert_category": cat, "n_cases": len(cs),
                     "baseline_agreement": b[b["CASE_ID"].isin(cs)]["correct"].mean(),
                     "fixed_T_mean_agreement": sub.groupby("temperature")["correct"].mean().mean(),
                     "agreement_T_le_0.5": sub[sub["temperature"] <= 0.5]["correct"].mean(),
                     "agreement_T_ge_1.5": sub[sub["temperature"] >= 1.5]["correct"].mean(),
                     "pct_cases_class_changes_across_T": np.mean([by_case[c]["llm_class"].nunique() > 1 for c in cs]),
                     "mean_within_case_SD_total": sub.groupby("CASE_ID")["llm_total"].std().mean(),
                     "majority_vote_agreement": np.mean([mv[c] == cat for c in cs]),
                     "reference_informed_iwas": np.mean([sel[c]["correct"] for c in cs])})
    bc = pd.DataFrame(rows)
    bc.to_csv(os.path.join(out, "grid_by_category.csv"), index=False)
    for _, rr_ in bc.iterrows():
        P_ = "GRID_" + rr_["expert_category"].upper()
        R[P_ + "_N"] = int(rr_["n_cases"])
        for col, key in (("baseline_agreement", "_BASE"), ("fixed_T_mean_agreement", "_FIXED"),
                         ("agreement_T_le_0.5", "_LOWT"), ("agreement_T_ge_1.5", "_HIGHT"),
                         ("pct_cases_class_changes_across_T", "_FLIP"), ("majority_vote_agreement", "_MV"),
                         ("reference_informed_iwas", "_ORACLE")):
            R[P_ + key] = pct(rr_[col])
        R[P_ + "_SD"] = rnd(rr_["mean_within_case_SD_total"], 2)
    lines += ["## H. Phase 1 grid sweep (Q2, Q5, Q10 regenerated with the optimization prompt; other questions from baseline)",
              f"- {len(cases)} cases x {len(temps)} temperatures; baseline (same cases) category agreement {R['GRID_BASE_AGREE']}%, "
              f"baseline Q2=0 share {R['GRID_BASE_Q2_ZERO']}%, Doubtful {R['GRID_DOUBTFUL_PCT']}%",
              per_t.drop(columns=["q2_agree"]).round(3).to_markdown(index=False),
              f"- Fixed temperature: mean {R['GRID_FIXED_MEAN']}% (range {R['GRID_FIXED_MIN']}-{R['GRID_FIXED_MAX']}), T=0 "
              f"{R['GRID_FIXED_T0']}%; Spearman {R['GRID_SPEARMAN']} (p {R['GRID_SPEARMAN_P']})",
              f"- Global T by CV (IWAS): {R['GRID_CV_GLOBAL_T_AGREE']}%; majority vote {R['GRID_MV_AGREE']}% (T<=1: {R['GRID_MV_LOWT_AGREE']}%)",
              f"- Reference-informed: best IWAS run {R['GRID_ORACLE_IWAS_AGREE']}%; any run correct {R['GRID_ORACLE_CLASS_AGREE']}%; "
              f"best-of-1/3/5/{mx}: {R['GRID_BESTOF1']}/{R['GRID_BESTOF3']}/{R['GRID_BESTOF5']}/{R['GRID_BESTOFMAX']}%",
              f"- Category changes across T in {R['GRID_PCT_CASES_CLASS_CHANGES']}% of cases; stable {R['GRID_STABLE_N']} "
              f"({R['GRID_STABLE_AGREE']}%), unstable {R['GRID_UNSTABLE_N']} ({R['GRID_UNSTABLE_AGREE']}%), AUC {R['GRID_INSTAB_AUC']}",
              "", bc.round(3).to_markdown(index=False), ""]


# --------------------------------------------------------------------------
# I. natural experiment across runs on the EWACS cases (which questions were regenerated)
# --------------------------------------------------------------------------
def analyse_runs_comparison(named_runs, base, R, lines, out):
    rows = []
    bb = base.set_index("CASE_ID")
    for name, d in named_runs:
        d = d.drop_duplicates("CASE_ID").set_index("CASE_ID")
        b = bb.loc[d.index]
        regen = [q for q in QUESTIONS if (d[f"q{q}_reasoning"].astype(str).str.strip()
                                           != b[f"q{q}_reasoning"].astype(str).str.strip()).mean() > 0.5]
        e = add_totals(d.reset_index())
        rows.append({"run": name, "n_cases": len(d), "questions_regenerated": ", ".join(f"Q{q}" for q in regen) or "none",
                     "q2_scored_0_pct": 100 * (d["q2_score"] == 0).mean(),
                     "q2_agree_pct": 100 * (d["q2_score"] == d["Q2_Score"]).mean(),
                     "q5_agree_pct": 100 * (d["q5_score"] == d["Q5_Score"]).mean(),
                     "q10_agree_pct": 100 * (d["q10_score"] == d["Q10_Score"]).mean(),
                     "category_agree_pct": 100 * e["correct"].mean(),
                     "temperature_range": f"{d['temperature'].min():.2f}-{d['temperature'].max():.2f}" if "temperature" in d else "0"})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "runs_comparison.csv"), index=False)
    for _, r_ in t.iterrows():
        k = r_["run"].upper().replace(" ", "_").replace("-", "_")
        R[f"RUN_{k}_CAT"] = rnd(r_["category_agree_pct"], 1)
        R[f"RUN_{k}_Q2ZERO"] = rnd(r_["q2_scored_0_pct"], 1)
    lines += ["## I. Runs on the same 100 cases: which questions were regenerated, Q2 behaviour and category agreement",
              t.round(1).to_markdown(index=False), ""]
    return t


# --------------------------------------------------------------------------
# F. optional pre-consensus inter-assessor agreement
# --------------------------------------------------------------------------
def analyse_raters(raters, R, lines, out):
    from sklearn.metrics import cohen_kappa_score
    r = raters.copy()
    if "ASSESSOR" not in r.columns:
        lines += ["## F. Inter-assessor agreement", "- skipped: ASSESSOR column missing", ""]
        return
    r["total"] = r[[c for c in exp_cols() if c in r.columns]].sum(axis=1)
    r["cls"] = r["total"].apply(naranjo_class)
    pairs = []
    for c, g in r.groupby("CASE_ID"):
        g = g.drop_duplicates("ASSESSOR")
        if len(g) >= 2:
            pairs.append((g.iloc[0], g.iloc[1]))
    R["IRR_N_CASES"] = len(pairs)
    rows = []
    for q in QUESTIONS:
        a = [p[0][f"Q{q}_Score"] for p in pairs]
        b = [p[1][f"Q{q}_Score"] for p in pairs]
        agree = np.mean([x == y for x, y in zip(a, b)])
        try:
            k = cohen_kappa_score(a, b)
        except Exception:
            k = np.nan
        rows.append({"question": f"Q{q}", "percent_agreement": agree, "kappa": k})
        R[f"IRR_Q{q}_PCT"], R[f"IRR_Q{q}_KAPPA"] = pct(agree), rnd(k, 2)
    a = [p[0]["cls"] for p in pairs]
    b = [p[1]["cls"] for p in pairs]
    R["IRR_CLASS_PCT"] = pct(np.mean([x == y for x, y in zip(a, b)]))
    try:
        R["IRR_CLASS_KAPPA"] = rnd(cohen_kappa_score(a, b), 2)
    except Exception:
        pass
    pd.DataFrame(rows).to_csv(os.path.join(out, "inter_assessor_agreement.csv"), index=False)
    lines += ["## F. Pre-consensus inter-assessor agreement",
              f"- Cases with two independent assessments: {len(pairs)}; category agreement {R['IRR_CLASS_PCT']}% (kappa {R.get('IRR_CLASS_KAPPA')})",
              pd.DataFrame(rows).round(3).to_markdown(index=False), ""]


# --------------------------------------------------------------------------
def main(argv=None):
    global CORRECTED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = lambda n: str(_data_path(n))  # noqa: E731
    ap.add_argument("--baseline", default=d("baseline"), help="baseline run, 723 cases, T = 0")
    ap.add_argument("--similarity", default=d("similarity"), help="baseline run with reasoning cosines")
    ap.add_argument("--runs", help="optional: CWCS GP run, one row per case x temperature")
    ap.add_argument("--runs-tpe", help="optional: CWCS TPE run, same layout")
    ap.add_argument("--ewacs", default=d("ewacs_run"), help="EWACS optimization run (100 cases)")
    ap.add_argument("--raters", help="optional per-assessor pre-consensus scores (long format)")
    ap.add_argument("--grid", default=d("grid"), help="phase 1 grid sweep (100 cases x 10 temperatures)")
    ap.add_argument("--iwas-runs", nargs="*",
                    default=[d("iwas_q5"), d("iwas_q10"), d("iwas_q2"), d("iwas_q2_q5_q10")],
                    help="IWAS optimization runs on the same 100 cases (one row per case)")
    ap.add_argument("--no-corrections", action="store_true", help="use the expert labels as recorded")
    ap.add_argument("--out", default="results/revision")
    a = ap.parse_args(argv)
    CORRECTED = not a.no_corrections
    os.makedirs(a.out, exist_ok=True)

    base, sim, ew = read_any(a.baseline), read_any(a.similarity), read_any(a.ewacs)
    for d in (base, sim, ew):
        if d is not None and "CASE_ID" not in d.columns and "case_id" in d.columns:
            d.rename(columns={"case_id": "CASE_ID"}, inplace=True)
    H = entropy_weights(base)
    R, lines = {}, ["# Revision analyses: summary", f"Entropy weights (bits): {', '.join(f'Q{q} {H[q]:.3f}' for q in QUESTIONS)}", ""]

    if base is not None:
        analyse_baseline(base, R, lines)
        analyse_semantic(base, sim, H, R, lines, a.out)
    base100 = analyse_ewacs_file(ew, base, R, lines) if ew is not None else None
    if ew is not None and base is not None:
        analyse_gain_decomposition(ew, base, R, lines, a.out)

    exp_ref = ew if ew is not None else base
    if a.runs:
        runs = prepare_runs(read_any(a.runs), H, exp_ref)
        analyse_runs(runs, base100, R, lines, a.out, tag="")
    if a.runs_tpe:
        tpe = prepare_runs(read_any(a.runs_tpe), H, exp_ref)
        analyse_runs(tpe, base100, R, lines, a.out, tag="_TPE")
    if a.raters:
        analyse_raters(read_any(a.raters), R, lines, a.out)
    if a.grid and base is not None:
        analyse_grid(read_any(a.grid), base, R, lines, a.out)
    if base is not None and (a.iwas_runs or ew is not None):
        named = [(os.path.splitext(os.path.basename(f))[0], read_any(f)) for f in a.iwas_runs]
        if ew is not None:
            named.append(("ewacs_run", ew))
        b0 = base[base["CASE_ID"].isin(ew["CASE_ID"])] if ew is not None else base
        named.insert(0, ("baseline", b0.assign(temperature=0.0)))
        analyse_runs_comparison(named, base, R, lines, a.out)

    R = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in R.items()}
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote {len(R)} values to {os.path.join(a.out, 'results.json')}")


if __name__ == "__main__":
    sys.exit(main())
