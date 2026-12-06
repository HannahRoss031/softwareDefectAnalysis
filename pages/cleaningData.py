"""Stage 1: explore and clean the dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from utils import load_raw

# Global Variables to map to later:
TARGET = "defects"
COMPLEXITY_COLS = {
    "v(g)": "Cyclomatic complexity",
    "ev(g)": "Essential complexity",
    "iv(g)": "Design complexity",
}
LABEL_MAP = {"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0}

def to_label(series: pd.Series) -> pd.Series:
    """Map the defects column (true/false, True/False, yes/no, 1/0) to 0/1."""
    return series.astype(str).str.strip().str.lower().map(LABEL_MAP)


st.title("Cleaning the Data")
raw = load_raw()

# --- First look -------------------------------------------------------------
st.header("First look")
st.dataframe(raw.head())
st.write(f"**Shape:** {raw.shape[0]:,} rows x {raw.shape[1]} columns")
st.write("**Data types**")
st.dataframe(raw.dtypes.astype(str).rename("dtype").to_frame())

# --- Missing values ---------------------------------------------------------
st.header("Missing values")
st.markdown(
    "Missing values in this dataset are stored as the string `'?'`, which pandas "
    "does not recognize as missing. I replaced them with `NaN` and converted the "
    "feature columns to numbers. The algorithms I will be using rely on mathematical "
    "equations and numeric values, so conversion from text is a good start to being able to "
    "use the data. "
)

df = raw.replace("?", np.nan)
feature_cols = [c for c in df.columns if c != TARGET]
df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

missing = df.isna().sum()
missing = missing[missing > 0]
rows_missing = int(df.isna().any(axis=1).sum())
pct_missing = rows_missing / len(df) * 100

if missing.empty:
    st.success("No missing values found.")
else:
    st.dataframe(missing.rename("missing count").to_frame())

st.write(f"**Rows with at least one missing value:** {rows_missing:,} ({pct_missing:.2f}% of the data)")
st.markdown(
    "There were no rows with at least one missing value, so "
    "being sure of their removal them costs almost no information, and it avoids inventing values "
    "for metrics like complexity or difficulty that are hard to impute sensibly."
)
df = df.dropna().reset_index(drop=True) # extra check to ensure no NA
st.write(f"Rows remaining: **{len(df):,}**")

# --- Summary statistics -----------------------------------------------------
st.header("Summary statistics")
st.markdown(
    "`describe()` gives a holistic view of every column. To go a little deeper, "
    "I looked at the complexity measures and difficulty `d` individually."
)
st.dataframe(df.describe().T)

focus = {**COMPLEXITY_COLS, "d": "Difficulty"}
stats = pd.DataFrame(
    {
        "feature": list(focus.values()),
        "mean": [df[c].mean() for c in focus],
        "median": [df[c].median() for c in focus],
        "max": [df[c].max() for c in focus],
        "min": [df[c].min() for c in focus],
    },
    index=list(focus.keys()),
)
st.dataframe(stats.style.format({"mean": "{:.4f}", "median": "{:.4f}", "max": "{:.4f}", "min": "{:.4f}"}))
st.markdown(
    "The averages look healthy (about 6 for cyclomatic complexity, about 3 to 4 "
    "for essential and design complexity, about 14 for difficulty), as their expected "
    "averages fall between 1 and 10. But, the maximums are enormous: 470 for cyclomatic, "
    "402 for design, 165 for "
    "essential and 418 for difficulty. A gap that large between the mean and the "
    "max signals a heavily right-skewed distribution. NASA treats a complexity "
    "above roughly 20 as a concern, so values in the hundreds are effectively "
    "untestable."
)

st.write(
    "An interesting point to make about the NASA JM1 dataset is its clear right skewed nature."
    "The code that makes up the dataset follows a pattern where most modules are small and simple, "
    "with a few being massive and complex. The massive and complex code segments, called legacy functions, "
    "can span thousands of lines of code. Despite being less than 1% of the dataset, their extremely "
    "large values are the ultimate cause of the right skewedness and something I needed to consider "
    "when continuing my analysis. "
)

st.subheader("Cyclomatic complexity risk bands")
bands = pd.cut(
    df["v(g)"],
    bins=[0, 10, 20, 50, np.inf],
    labels=["1-10 (Low)", "11-20 (Moderate)", "21-50 (High)", "50+ (Very high)"],
)
band_counts = bands.value_counts().sort_index()
band_table = pd.DataFrame(
    {"modules": band_counts, "share (%)": (band_counts / band_counts.sum() * 100).round(2)}
)
st.dataframe(band_table)
st.bar_chart(band_counts)
st.caption(
    "1-10: simple, easy to test. 11-20: warrants closer review. "
    "21-50: complex with many branches, higher defect likelihood. "
    "50+: extremely difficult to test or maintain safely."
)

st.write(
    "This bar graph shows the distribution of the types of code segments and where the legacy code "
    "makes its impact: code segments composed of thousands of lines and modules increase the structural "
    "coupling and integration complexity that define cyclomatic complexity, shown in the 50+ margin."
    " Most of the code segments still remain in the lowest bands, 1-10, as they are smaller and less"
    " complex. "
)

# --- Skewness and outliers --------------------------------------------------
st.header("Skewness and outliers")
st.markdown("Pick a feature to compare its raw distribution against `log1p(x)`.")

numeric_cols = [c for c in df.columns if c != TARGET]
feature = st.selectbox("Feature", numeric_cols, index=numeric_cols.index("v(g)") if "v(g)" in numeric_cols else 0)

raw_vals = df[feature]
log_vals = np.log1p(raw_vals.clip(lower=0))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].boxplot(raw_vals, vert=False)
axes[0].set_title(f"{feature} (raw)")
axes[1].boxplot(log_vals, vert=False)
axes[1].set_title(f"{feature} (log1p)")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2 = st.columns(2)
c1.metric("Skewness (raw)", f"{raw_vals.skew():.2f}")
c2.metric("Skewness (log1p)", f"{log_vals.skew():.2f}")

st.caption(
    "These plots show not only that the data is right-skewed, but how to fix that skew "
    "without stripping out our strongest predictive signal. Applying `log1p(x)` compresses "
    "the long tail so outlier-sensitive algorithms like logistic regression and K-Means aren't distorted."
)

st.write(
    "Comparing the overall defect rate against the top 5% tail confirms that the most "
    "complex modules are far more likely to contain defects. A common response to handling outliers "
    "within datasets is to delete them. In this case, deleting those outliers would "
    "discard a crucial signal, which is why I kept all rows and handled skew through "
    "model-specific transformations and scaling instead."
)

st.markdown(
    "How each planned model deals with this skew:\n"
    "- **Decision trees** split on thresholds, so they need almost no outlier handling.\n"
    "- **Logistic regression** does best with `np.log1p` plus `RobustScaler`, since extreme "
    "values would otherwise distort the 0/1 boundary and cause misclassification.\n"
    "- **K-Means** is distance-based, so it strictly needs capping, transformation and "
    "scaling. A few far-away points can drag centroids to poor positions."
)

st.subheader("Why the outliers are kept")
label_now = to_label(df[TARGET])
threshold = df[feature].quantile(0.95)
in_tail = df[feature] >= threshold
overall_rate = label_now.mean() * 100
tail_rate = label_now[in_tail].mean() * 100

m1, m2, m3 = st.columns(3)
m1.metric(f"95th percentile of {feature}", f"{threshold:.2f}")
m2.metric("Defect rate, overall", f"{overall_rate:.1f}%")
m3.metric("Defect rate, top 5% tail", f"{tail_rate:.1f}%")
st.markdown(
    "To go into more depth regarding my decision to keep outliers, "
    "the extreme values are not data-entry errors; they are real, very large "
    "modules. If the defect rate in the tail is well above the overall rate "
    "(compare the two numbers above, and try other features), then the defective "
    "class owns the tail, and deleting those rows would throw away the strongest "
    "signal. So I **keep** the outliers and handle skew per model with "
    "transformation, scaling and capping rather than removal."
)

# --- Duplicates and invalid values ------------------------------------------
st.header("Duplicates and invalid values")
n_dups = int(df.duplicated().sum())
st.write(f"**Duplicate rows:** {n_dups:,}")
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
st.write(f"Rows before: {before:,}, after `drop_duplicates()`: **{len(df):,}**")
st.markdown(
    "Duplicates matter beyond tidiness: if identical rows survive, one copy can land "
    "in the training set and another in the test set. The model then 'predicts' a "
    "row it has already seen, which leaks information and inflates test scores."
)

neg_counts = (df[feature_cols] < 0).sum()
neg_counts = neg_counts[neg_counts > 0]
if neg_counts.empty:
    st.success(
        "No negative values found in the numeric features. Since software metrics like lines "
        "of code and complexity cannot physically be negative, this confirms there are no "
        "hidden sentinel error codes (like -1) and ensures `np.log1p(x)` can be applied safely "
        "without producing `NaN`s."
    )
else:
    st.warning("Negative values found, which are invalid for these metrics:")
    st.dataframe(neg_counts.rename("negative count").to_frame())

# --- Target label -----------------------------------------------------------
st.header("Target label")
df["label"] = to_label(df[TARGET])

unmapped = int(df["label"].isna().sum())
if unmapped:
    st.warning(f"{unmapped} rows had a defects value that could not be mapped to 0/1; dropping them.")
    df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

st.write("Mapping: defective (`true`) -> **1**, not defective (`false`) -> **0**")
counts = df["label"].value_counts().sort_index()
counts.index = ["0 (no defect)", "1 (defect)"][: len(counts)]
st.bar_chart(counts)
st.write(f"**Defect rate:** {df['label'].mean() * 100:.1f}% of modules")
st.caption(
    "The classes are imbalanced (~22.5% defective), so accuracy alone can be misleading later. "
    "Precision, recall, and F1 will be more informative than raw accuracy, and we may also "
    "need class weighting or probability threshold tuning when training models so the majority "
    "class doesn't drown out defects."
)
st.caption(
    "**Why did the defect rate rise from 15.9% to 22.5%?** Almost all of the "
    "4,296 duplicate rows removed above were identical, trivial clean modules "
    "(such as small boilerplate functions with `defects = False`). Dropping "
    "them prevented data leakage and revealed the true defect rate among "
    "unique modules."
)

# Hand the cleaned frame to later stages (outliers are intentionally kept)
st.session_state["clean_df"] = df

st.info(
    "Next, we will continue with some exploration I did with the data, "
    "prior to training in order to get more insight on the dataset and how "
    "varous attributes related to each other. Click on the **Exploring Relations** "
    "tab!"
)