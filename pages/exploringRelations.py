"""Stage 2: how do the features relate to each other and to defects?"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from utils import load_raw

TARGET = "defects"
LABEL_MAP = {"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0}

# ----------------------------------------------------------------------------
# Data: reuse the cleaned frame from Stage 1, or rebuild it if this page is
# opened first.
# ----------------------------------------------------------------------------
def get_clean_df() -> pd.DataFrame:
    if "clean_df" in st.session_state:
        return st.session_state["clean_df"]

    df = load_raw().replace("?", np.nan)
    feats = [c for c in df.columns if c != TARGET]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["label"] = (
        df[TARGET].astype(str).str.strip().str.lower().map(LABEL_MAP).dropna().astype(int)
    )
    return df.dropna(subset=["label"])


@st.cache_data
def split(df: pd.DataFrame):
    """80/20 stratified split. Everything on this page uses the TRAIN side only."""
    X = df.drop(columns=[c for c in (TARGET, "label") if c in df.columns]).astype(float)
    y = df["label"].astype(int)
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


@st.cache_data
def spearman_matrix(X: pd.DataFrame) -> pd.DataFrame:
    return X.corr(method="spearman")

df = get_clean_df()
X_train, X_test, y_train, y_test = split(df)
corr = spearman_matrix(X_train)

st.title("Exploring Relationships")
st.caption(
    f"All figures on this page use the training split only "
    f"({len(X_train):,} rows), so nothing here peeks at the test set."
)

# --- Correlation matrix -----------------------------------------------------
st.header("Correlation matrix")
st.markdown(
    "A correlation matrix is a good starting point for comparing every feature "
    "against every other one. I used **Spearman** rather than Pearson: Spearman "
    "works on ranks, so it is not thrown off by the extreme right-skew in this "
    "dataset (a few modules with complexity in the hundreds), and it still "
    "captures any monotonic relationship."
)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
ax.set_title("JM1 Feature Correlation Matrix (Spearman)")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# --- Top correlated pairs ---------------------------------------------------
st.header("Most correlated feature pairs")
st.markdown(
    "Rather than eyeballing the heatmap, I let pandas find the strongest pairs. "
    "The matrix is symmetric and its diagonal is all 1s, so I keep only the "
    "**upper triangle** (`np.triu`, `k=1`). That removes self-correlations and "
    "duplicate pairs before sorting."
)

# Uses a boolean datatype to map correlation matrix (keeps upper triangle of values)
upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
top_pairs = upper_tri.unstack().dropna().sort_values(ascending=False)

n_show = st.slider("Number of pairs to show", min_value=5, max_value=30, value=10)
pairs_df = top_pairs.head(n_show).reset_index()
pairs_df.columns = ["feature_1", "feature_2", "spearman"]
st.dataframe(pairs_df.style.format({"spearman": "{:.4f}"}), hide_index=True)

n_strong = int((top_pairs.abs() > 0.9).sum())
st.write(f"**{n_strong}** of {len(top_pairs)} feature pairs have |rho| > 0.9.")

st.subheader("What is behind the top pairs?")
st.caption("Click a tab for the pair's correlation and explanation.")

PAIR_NOTES = [
    ("t", "e",
     "t is Halstead's **time estimate** and e is the **effort**. Time is defined as "
     "effort divided by 18, so t is just a rescaled copy of e. The correlation is "
     "essentially perfect by construction."),
    ("v", "n",
     "v is **volume** and n is **program length**. Volume is length multiplied by "
     "the log of the vocabulary size, so a longer program directly means a larger "
     "volume."),
    ("total_Op", "n",
     "Program length is the total number of operators plus operands, so "
     "`total_Op` is a direct component of `n`. More operators means a longer program."),
    ("total_Opnd", "n",
     "Same logic as above: `total_Opnd` is the other half of program length."),
    ("b", "v",
     "b is Halstead's **delivered bugs estimate**, which is calculated from "
     "volume (roughly volume / 3000). The near-perfect correlation is therefore "
     "built into the formula. It is an estimate, not a count of real bugs, so it "
     "is tested against the actual defect labels further down this page."),
    ("branchCount", "v(g)",
     "Cyclomatic complexity counts the independent paths through the code, which "
     "is essentially the number of decision branches plus one. These two columns "
     "measure almost the same thing."),
    ("total_Op", "v",
     "Operators make up a big share of program length, and length feeds into "
     "volume, so more operators means larger volume."),
    ("total_Op", "b",
     "Because b is derived from volume, it inherits volume's relationship with "
     "operator counts. This reflects the formula chain, not evidence that "
     "operators cause bugs."),
]

notes = [(a, b, txt) for a, b, txt in PAIR_NOTES if a in corr.index and b in corr.columns]
if notes:
    tabs = st.tabs([f"{a} & {b} ({corr.loc[a, b]:.3f})" for a, b, _ in notes])
    for tab, (a, b, txt) in zip(tabs, notes):
        with tab:
            st.metric(f"Spearman: {a} vs {b}", f"{corr.loc[a, b]:.4f}")
            st.markdown(txt)

st.subheader("Why near-duplicates matter (multicollinearity)")
st.markdown(
    "A common pattern amongst the most correlated pairs included those that were inverses "
    "or used to calculate the other value in the pair. Pairs this strongly correlated carry "
    "almost the same information, which is "
    "called **multicollinearity**. The practical effects depend on the model:\n"
    "- **Decision trees** are largely unaffected, since a tree simply picks one of "
    "the duplicates to split on.\n"
    "- **Logistic regression** gets unstable, hard-to-interpret coefficients, "
    "because the model cannot tell which duplicate deserves the credit. "
    "Regularization or dropping one feature from each pair helps.\n"
    "- **Distance-based models (KNN, K-Means)** effectively count the same "
    "signal several times, which over-weights it."
)

# --- Features vs defects ----------------------------------------------------
st.header("Features vs. defects")
feature_names = list(X_train.columns)
default_idx = feature_names.index("v(g)") if "v(g)" in feature_names else 0
feat = st.selectbox("Feature", feature_names, index=default_idx)
plot_kind = st.radio("Plot", ["Boxplot", "Histogram"], horizontal=True)

plot_df = pd.DataFrame(
    {
        f"log1p({feat})": np.log1p(X_train[feat].clip(lower=0)),
        "status": y_train.map({0: "Clean", 1: "Defective"}),
    }
)
fig, ax = plt.subplots(figsize=(8, 3.8))
palette = {"Clean": "steelblue", "Defective": "crimson"}
if plot_kind == "Boxplot":
    sns.boxplot(data=plot_df, x="status", y=f"log1p({feat})", hue="status",
                palette=palette, order=["Clean", "Defective"], legend=False, ax=ax)
else:
    sns.histplot(data=plot_df, x=f"log1p({feat})", hue="status", palette=palette,
                 stat="density", common_norm=False, element="step", ax=ax)
ax.set_title(f"{feat} by defect status (log1p scale)")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.write(
    "This explorer checks how cleanly any single metric separates defective modules "
    "from clean ones. Use the boxplot to compare medians and interquartile ranges, "
    "or switch to the density-normalised histogram to see how the two class distributions "
    "overlap without the majority clean class drowning out the minority defect class."
)

st.caption(
    "Values are shown on a `log1p` scale so extreme right-skewed outliers do not squash "
    "the main distribution. Because clean and defective modules heavily overlap across "
    "every individual feature, no single threshold rule can reliably isolate bugs—motivating "
    "the multi-feature models trained on the next page."
)

st.subheader("Correlation of each feature with the target")
target_corr = X_train.corrwith(y_train, method="spearman").sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
target_corr.plot(kind="barh", color="teal", ax=ax)
ax.set_xlabel("Spearman correlation with defects (1 = defective)")
ax.axvline(0, color="black", linewidth=0.8) # (a solid vertical reference line)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

strongest = target_corr.abs().sort_values(ascending=False).index[0]
st.write(
    f"Strongest single-feature relationship with defects: **{strongest}** "
    f"(rho = {target_corr[strongest]:.3f}). Individual correlations tend to be "
    "modest, which is why the models later combine many features."
)

# --- Halstead's bug estimate ------------------------------------------------
st.header("Halstead's estimated bugs (b) vs. real defects")
st.markdown(
    "`b` is a mathematical **estimate** of how many bugs a module contains, "
    "derived from its size. The label `defects` records whether the module "
    "actually had defects. So how well does the estimate line up with reality?"
)

b = X_train["b"]
summary = (
    pd.DataFrame({"b": b, "status": y_train.map({0: "Clean", 1: "Defective"})})
    .groupby("status")["b"]
    .agg(["count", "mean", "median", "max"])
)
st.dataframe(summary.style.format({"mean": "{:.3f}", "median": "{:.3f}", "max": "{:.3f}"}))

m1, m2 = st.columns(2)
m1.metric("Spearman(b, defects)", f"{b.corr(y_train, method='spearman'):.3f}")
m2.metric("ROC AUC of b as a score", f"{roc_auc_score(y_train, b):.3f}")
st.caption("AUC of 0.5 means no better than a coin flip; 1.0 means a perfect ranking.")

st.write(
    "While defective modules have a higher "
    "average `b` (**0.503** vs. **0.201**), their medians are very close "
    "(**0.170** vs. **0.090**) and their ranges heavily overlap. Because clean "
    "modules still reach `b = 6.67`, no single cutoff can cleanly separate buggy "
    "code from clean code."
)

b_max = float(b.quantile(0.99))
thr = st.slider(
    "Predict 'defective' when b is above...",
    min_value=0.0,
    max_value=max(b_max, 0.01),
    value=float(b.median()),
    step=max(b_max / 100, 0.001),
)
pred = (b > thr).astype(int)
cm = pd.crosstab(
    y_train.map({0: "Actually clean", 1: "Actually defective"}),
    pred.map({0: "Predicted clean", 1: "Predicted defective"}),
)
st.dataframe(cm)
p_col, r_col = st.columns(2)
p_col.metric("Precision", f"{precision_score(y_train, pred, zero_division=0):.3f}")
r_col.metric("Recall", f"{recall_score(y_train, pred, zero_division=0):.3f}")
st.markdown(
    "Since `b` is computed from volume, it is only a size-based guess. "
    "Dragging the slider shows the core challenge of QA defect triage: at a "
    "high cutoff (e.g., `b > 1.28`), **Precision** is **0.524** so you avoid "
    "false alarms, but **Recall** drops to **0.081**—missing over 90% of real "
    "defects. Lowering the cutoff catches more bugs, but false positives spike "
    "and waste code-review time.\n\n"
    "Across all possible thresholds, `b` achieves an **ROC AUC of 0.599**—only "
    "slightly better than a random coin flip (**0.50**). This sets the baseline "
    "benchmark: because a single size formula cannot capture why modules fail, "
    "the machine learning models need to combine multiple structural and "
    "complexity features to beat **0.599**."
)

# --- Preprocessing plan -----------------------------------------------------
st.header("Preprocessing plan per model")
st.markdown(
    "The features are heavily right-skewed. The chart on the left shows the "
    "class balance and the chart on the right shows skewness before and after "
    "`log1p`."
)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
counts = y_train.value_counts().sort_index()
pct_clean = counts.get(0, 0) / counts.sum() * 100
pct_def = counts.get(1, 0) / counts.sum() * 100
axes[0].bar(["Clean (0)", "Defective (1)"], [counts.get(0, 0), counts.get(1, 0)],
            color=["steelblue", "crimson"])
axes[0].set_title(f"Class balance (~{pct_clean:.0f}% vs {pct_def:.0f}%)")

skew_raw = X_train.skew()
skew_log = np.log1p(X_train.clip(lower=0)).skew()
skew_df = pd.DataFrame({"Raw": skew_raw, "After log1p": skew_log}).sort_values("Raw")
skew_df.plot(kind="barh", ax=axes[1], color=["teal", "orange"])
axes[1].set_title("Feature skewness: raw vs. log1p")
axes[1].set_xlabel("Skewness")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

plan = pd.DataFrame(
    [
        ("Decision tree", "Raw features (no transform)",
         "Splits are threshold-based and only depend on the order of values, so "
         "outliers and skew do not hurt."),
        ("Logistic regression", "log1p + RobustScaler",
         "A linear boundary is pulled around by extreme values. log1p compresses "
         "the tail and RobustScaler (median/IQR) keeps the remaining outliers "
         "from dominating the scale."),
        ("KNN", "log1p + RobustScaler",
         "Predictions rely on distances, so one huge feature would swamp the "
         "others. Scaling puts features on a comparable footing."),
        ("K-Means", "Capping + log1p + scaling",
         "Purely distance-based, so far-away points drag centroids to poor "
         "positions. It needs the strictest treatment."),
    ],
    columns=["Model", "Preprocessing", "Why"],
)
st.dataframe(plan, hide_index=True, use_container_width=True)
st.caption(
    "Whatever transform or scaler is used must be **fit on the training split "
    "only** and then applied to the test split. Fitting on all the data would "
    "leak test-set information into training."
)