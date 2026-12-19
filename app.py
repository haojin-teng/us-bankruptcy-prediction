"""Streamlit app: US corporate bankruptcy prediction (ECON 3916 ML Prediction Project, Haojin Teng).

Rebuilds the features, split and models of notebooks/milestone3_modeling.ipynb, then lets a credit analyst
(1) choose how many firms to review and see how many bankruptcies that list catches, with a 95% interval, and
(2) enter a firm's ratios and see its risk score, where it ranks and how often similar firms went bankrupt.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="US Bankruptcy Risk Screen", layout="centered")


def safe_div(num, den):
    return num / den.where(den > 0)                      # ratio is undefined when the denominator is <= 0


def make_features(d):
    """Same 19 credit ratios as the modeling notebook (3_ = latest year, 2_ = year before)."""
    f = pd.DataFrame(index=d.index)
    for year, suffix in [("3_", ""), ("2_", "_prev")]:
        ta = d[year + "total_assets"]
        f["wc_ta" + suffix] = safe_div(d[year + "current_assets"] - d[year + "total_current_liabilities"], ta)
        f["re_ta" + suffix] = safe_div(d[year + "retained_earnings"], ta)
        f["ebit_ta" + suffix] = safe_div(d[year + "ebit"], ta)
        f["mv_tl" + suffix] = safe_div(d[year + "market_value"], d[year + "total_liabilities"])
        f["sales_ta" + suffix] = safe_div(d[year + "net_sales"], ta)
        f["roa" + suffix] = safe_div(d[year + "net_income"], ta)
        f["tl_ta" + suffix] = safe_div(d[year + "total_liabilities"], ta)
        f["current_ratio" + suffix] = safe_div(d[year + "current_assets"], d[year + "total_current_liabilities"])
        f["ltd_ta" + suffix] = safe_div(d[year + "total_long_term_debt"], ta)
        f["gross_margin" + suffix] = safe_div(d[year + "gross_profit"], d[year + "net_sales"])
    f["log_assets"] = np.log1p(d["3_total_assets"].clip(lower=0))
    f["log_mv"] = np.log1p(d["3_market_value"].clip(lower=0))
    f["sales_growth"] = safe_div(d["3_net_sales"] - d["2_net_sales"], d["2_net_sales"])
    f["mv_growth"] = safe_div(d["3_market_value"] - d["2_market_value"], d["2_market_value"])
    for k in ["wc_ta", "re_ta", "ebit_ta", "roa", "tl_ta"]:
        f["chg_" + k] = f[k] - f[k + "_prev"]
    f = f.drop(columns=[c for c in f.columns if c.endswith("_prev")])
    return f.replace([np.inf, -np.inf], np.nan)


@st.cache_resource(show_spinner="Training the models (about 20 seconds, once)...")
def build():
    df = pd.concat([pd.read_csv(DATA / f"financial_{p}.csv") for p in ["train", "validation", "test"]],
                   ignore_index=True)
    y = (df["status_label"] == "failed").astype(int)
    X = make_features(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    lo, hi = X_tr.quantile(0.01), X_tr.quantile(0.99)    # clipping cut-offs from training rows only
    X_tr, X_te = X_tr.clip(lo, hi, axis=1), X_te.clip(lo, hi, axis=1)
    logit = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                      ("model", LogisticRegression(penalty="l1", solver="liblinear", C=0.1,
                                                   class_weight="balanced", max_iter=2000))]).fit(X_tr, y_tr)
    forest = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("model", RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                                        class_weight="balanced_subsample",
                                                        random_state=SEED, n_jobs=-1))]).fit(X_tr, y_tr)
    return dict(forest=forest, lo=lo, hi=hi, median=X_tr.median(), y_te=y_te.to_numpy(),
                p_forest=forest.predict_proba(X_te)[:, 1], p_logit=logit.predict_proba(X_te)[:, 1])


@st.cache_data
def catch_curves(y_te, p_forest, p_logit, n_boot=1000):
    """Share of test-set bankruptcies caught when the top k% of firms by score are reviewed."""
    shares = np.arange(1, 51) / 100
    def caught(y, p):
        ys = y[np.argsort(-p)]
        return np.array([ys[: int(round(s * len(y)))].sum() for s in shares]) / y.sum()
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(n_boot):                              # 1,000 bootstrap resamples of the test set
        i = rng.integers(0, len(y_te), len(y_te))
        boot.append(caught(y_te[i], p_forest[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"share": shares, "forest": caught(y_te, p_forest), "lo": lo, "hi": hi,
                         "logit": caught(y_te, p_logit), "random": shares})


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    c = (k / n + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(k / n * (1 - k / n) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return c - h, c + h


m = build()
curves = catch_curves(m["y_te"], m["p_forest"], m["p_logit"])

st.title("Which listed firms will file for bankruptcy next year?")
st.caption("ECON 3916 · Haojin Teng · Lombardo et al. (2022) data: 6,190 NYSE/NASDAQ firms, 1999–2018. "
           "Results are for a held-out test set of 1,238 firms (100 bankruptcies). Predictive, not causal.")

# ---- 1. Review list -----------------------------------------------------------------------------------
st.header("1. How many firms should analysts review?")
share = st.slider("Share of borrowers reviewed, riskiest first (%)", 1, 50, 10) / 100
row = curves.loc[(curves["share"] - share).abs().idxmin()]
n_review = int(round(share * len(m["y_te"])))
hits = int(m["y_te"][np.argsort(-m["p_forest"])[:n_review]].sum())

c1, c2, c3 = st.columns(3)
c1.metric("Caught by random forest", f"{row.forest:.0%}",
          help="Share of the test set's 100 bankruptcies that are on the review list.")
c1.caption(f"95% CI {row.lo:.0%}–{row.hi:.0%}")
c2.metric("Logistic baseline", f"{row.logit:.0%}")
c2.caption(f"Random selection: {row.random:.0%}")
c3.metric("Reviewed firms that fail", f"{hits / n_review:.0%}")
c3.caption(f"{hits} of {n_review} firms (base rate 8%)")

long = curves.melt(id_vars="share", value_vars=["forest", "logit", "random"], var_name="model", value_name="caught")
long["model"] = long["model"].map({"forest": "Random forest", "logit": "Logistic baseline", "random": "Random selection"})
x = alt.X("share:Q", title="Share of firms reviewed", axis=alt.Axis(format="%"))
yax = alt.Y("caught:Q", title="Share of bankruptcies caught", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
band = alt.Chart(curves).mark_area(opacity=0.2, color="#c0392b").encode(x=x, y=alt.Y("lo:Q"), y2="hi:Q")
lines = alt.Chart(long).mark_line().encode(
    x=x, y=yax, color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom"),
                                scale=alt.Scale(range=["#c0392b", "#2c7fb8", "#999999"],
                                                domain=["Random forest", "Logistic baseline", "Random selection"])))
rule = alt.Chart(pd.DataFrame({"share": [share]})).mark_rule(strokeDash=[4, 4]).encode(x="share:Q")
st.altair_chart(band + lines + rule, width="stretch")
st.caption("Shaded band: 95% interval for the random forest from 1,000 bootstrap resamples of the test set. "
           "A bigger list catches more bankruptcies but sends more healthy firms to review.")

# ---- 2. Score a firm ---------------------------------------------------------------------------------
st.header("2. Score a firm")
st.write("Set the firm's latest-year ratios. Every other feature is held at the median training firm.")
med = m["median"]
a, b = st.columns(2)
mv_tl = a.slider("Market value / total liabilities", 0.0, 10.0, float(round(med["mv_tl"], 2)), 0.05)
tl_ta = a.slider("Total liabilities / total assets", 0.0, 2.0, float(round(med["tl_ta"], 2)), 0.01)
roa = b.slider("Return on assets", -1.0, 0.3, float(round(med["roa"], 2)), 0.01)
re_ta = b.slider("Retained earnings / total assets", -3.0, 1.0, float(round(med["re_ta"], 2)), 0.05)
mv = st.number_input("Market value ($ millions)", 1.0, 500_000.0, float(round(np.expm1(med["log_mv"]))), 10.0)

firm = med.copy()
firm[["mv_tl", "tl_ta", "roa", "re_ta", "log_mv"]] = [mv_tl, tl_ta, roa, re_ta, np.log1p(mv)]
firm = firm.clip(m["lo"], m["hi"]).to_frame().T                   # same clipping as the training data
score = m["forest"].predict_proba(firm)[0, 1]

rank = (m["p_forest"] < score).mean()                              # share of test firms with a lower score
cutoff = np.sort(m["p_forest"])[::-1][n_review - 1]                # lowest score still on the review list
near = np.argsort(np.abs(m["p_forest"] - score))[:100]             # 100 test firms with the closest scores
k = int(m["y_te"][near].sum())
lo_ci, hi_ci = wilson(k, 100)

d1, d2 = st.columns(2)
d1.metric("Risk rank among test firms", f"riskier than {rank:.0%}")
d1.caption("On the review list" if score >= cutoff else "Not on the review list",
           help="Uses the review share chosen in section 1.")
d2.metric("Similar firms that went bankrupt", f"{k}%")
d2.caption(f"{k} of the 100 test firms with the closest scores (95% CI {lo_ci:.0%}–{hi_ci:.0%})")

hist = pd.DataFrame({"score": m["p_forest"],
                     "outcome": np.where(m["y_te"] == 1, "Bankrupt next year", "Healthy")})
bars = alt.Chart(hist).mark_bar(opacity=0.7).encode(
    x=alt.X("score:Q", bin=alt.Bin(maxbins=40), title="Random forest risk score (test firms)"),
    y=alt.Y("count():Q", title="Firms", stack=True),
    color=alt.Color("outcome:N", title=None, legend=alt.Legend(orient="bottom"),
                    scale=alt.Scale(domain=["Healthy", "Bankrupt next year"], range=["#9aa5b1", "#c0392b"])))
marks = pd.DataFrame({"score": [score, cutoff], "label": ["This firm", "Review cut-off"]})
vlines = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
    x="score:Q", strokeDash=alt.StrokeDash("label:N", title=None, legend=alt.Legend(orient="bottom")))
st.altair_chart(bars + vlines, width="stretch")
st.caption("The score is a ranking, not a calibrated default probability. The model was trained on listed firms only; "
           "for private or smaller borrowers it should be checked and recalibrated on the bank's own data first.")
