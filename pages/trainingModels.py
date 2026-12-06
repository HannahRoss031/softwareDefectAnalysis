"""Stage 3: build and fit the models."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.tree import DecisionTreeClassifier

from utils import load_raw

TARGET = "defects"
RANDOM_STATE = 42
LABEL_MAP = {"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0}

# ----------------------------------------------------------------------------
# Data helpers (reuse the cleaned frame from Stage 1, or rebuild it)
# ----------------------------------------------------------------------------
def get_clean_df() -> pd.DataFrame:
    if "clean_df" in st.session_state:
        return st.session_state["clean_df"]

    df = load_raw().replace("?", np.nan)
    feats = [c for c in df.columns if c != TARGET]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["label"] = df[TARGET].astype(str).str.strip().str.lower().map(LABEL_MAP)
    return df.dropna(subset=["label"]).astype({"label": int})


@st.cache_data
def split(df: pd.DataFrame):
    X = df.drop(columns=[c for c in (TARGET, "label") if c in df.columns]).astype(float)
    y = df["label"].astype(int)
    return train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )


def make_prep() -> Pipeline:
    """Impute -> log1p -> RobustScaler (for logistic regression and KNN)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("scaler", RobustScaler()),
        ]
    )


@st.cache_resource(show_spinner="Training models...")
def train_all(X_train, X_test, y_train, dt_depth, rf_trees, rf_depth,
              lr_C, knn_k, knn_weights, balanced):
    """Fit every model. Cached on the settings, so it only retrains when one changes."""
    cw = "balanced" if balanced else None

    # Scaled data for logistic regression and KNN (fit on TRAIN only)
    prep = make_prep()
    X_train_scaled = prep.fit_transform(X_train)
    X_test_scaled = prep.transform(X_test)

    # Un-scaled (imputed only) data for the tree-based models
    imputer = SimpleImputer(strategy="median")
    X_train_tree = imputer.fit_transform(X_train)
    X_test_tree = imputer.transform(X_test)

    dt = DecisionTreeClassifier(
        max_depth=dt_depth, class_weight=cw, random_state=RANDOM_STATE
    ).fit(X_train_tree, y_train)

    rf = RandomForestClassifier(
        n_estimators=rf_trees, max_depth=rf_depth, class_weight=cw,
        random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(X_train_tree, y_train)

    lr = LogisticRegression(
        C=lr_C, class_weight=cw, max_iter=1000
    ).fit(X_train_scaled, y_train)

    knn = KNeighborsClassifier(
        n_neighbors=knn_k, weights=knn_weights
    ).fit(X_train_scaled, y_train)

    return {
        "models": {
            "Decision Tree": dt,
            "Random Forest": rf,
            "Logistic Regression": lr,
            "KNN": knn,
        },
        "data": {
            "Decision Tree": (X_train_tree, X_test_tree),
            "Random Forest": (X_train_tree, X_test_tree),
            "Logistic Regression": (X_train_scaled, X_test_scaled),
            "KNN": (X_train_scaled, X_test_scaled),
        },
        "prep": prep,
        "imputer": imputer,
    }


df = get_clean_df()
X_train, X_test, y_train, y_test = split(df)

st.title("Training the Models")

# --- Sidebar controls -------------------------------------------------------
st.sidebar.header("Model settings")
st.sidebar.caption("Changing a setting retrains the models automatically.")

balanced = st.sidebar.checkbox("class_weight = 'balanced'", value=True,
                               help="Applies to the Decision Tree, Random Forest and Logistic Regression. KNN has no such option.")

st.sidebar.subheader("Decision Tree")
dt_depth = st.sidebar.slider("max_depth", 2, 20, 5, key="dt_depth")

st.sidebar.subheader("Random Forest")
rf_trees = st.sidebar.slider("n_estimators", 50, 500, 200, step=50)
rf_depth = st.sidebar.slider("max_depth", 2, 30, 10, key="rf_depth")

st.sidebar.subheader("Logistic Regression")
lr_C = st.sidebar.select_slider("C (inverse regularization)",
                                options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)

st.sidebar.subheader("KNN")
knn_k = st.sidebar.slider("n_neighbors", 1, 51, 11, step=2)
knn_weights = st.sidebar.radio("weights", ["distance", "uniform"], horizontal=True)

# --- Split ------------------------------------------------------------------
st.header("Train / test split")
st.markdown(
    "The data is split **80% train / 20% test** with `random_state=42` so the "
    "result is reproducible. The split is **stratified** on the defect label, "
    "which keeps the clean/defective ratio the same in both sets. That matters "
    "here because the classes are imbalanced, and a plain random split could "
    "leave the test set with too few defective modules to evaluate fairly."
)

split_table = pd.DataFrame(
    {
        "rows": [len(y_train), len(y_test)],
        "clean (0)": [int((y_train == 0).sum()), int((y_test == 0).sum())],
        "defective (1)": [int((y_train == 1).sum()), int((y_test == 1).sum())],
        "defect rate": [f"{y_train.mean() * 100:.1f}%", f"{y_test.mean() * 100:.1f}%"],
    },
    index=["Train", "Test"],
)
st.dataframe(split_table)

with st.expander("Pre-flight checks before scaling"):
    dup_count = int(df.drop(columns=[TARGET], errors="ignore").duplicated().sum())
    st.write(f"**Duplicate rows remaining:** {dup_count}")
    st.caption(
        "Exact duplicates are a known problem in JM1. If identical rows land in "
        "both train and test, KNN and decision trees can memorize the test "
        "answers and inflate accuracy, so they were dropped before splitting."
    )

    neg_total = int((X_train < 0).sum().sum())
    st.write(f"**Negative values in the training features:** {neg_total}")
    st.caption(
        "`log1p(x)` is undefined for x <= -1. Some corrupted JM1 copies use -1 "
        "as a missing-value placeholder, so this is worth confirming is zero."
    )

    q = X_train.quantile([0.25, 0.75]).T
    zero_iqr = q[q[0.25] == q[0.75]].index.tolist()
    if zero_iqr:
        st.write(f"**Columns with IQR = 0:** {', '.join(zero_iqr)}")
        st.caption(
            "RobustScaler divides by the IQR. When it is 0, scikit-learn falls "
            "back to dividing by 1, so those columns are centered but not "
            "scaled. This is harmless for mostly-zero columns, but worth knowing."
        )
    else:
        st.write("**Columns with IQR = 0:** none")

if neg_total > 0:
    st.error("Negative values found, so log1p would produce NaNs. Fix these in the cleaning stage first.")
    st.stop()

# --- Preprocessing pipeline -------------------------------------------------
st.header("Preprocessing pipeline")
st.markdown(
    "Logistic regression and KNN are sensitive to skew and feature scale, so "
    "they get a three-step pipeline. The tree-based models only get the "
    "imputer, since they split on thresholds and do not care about scale."
)
st.code(
    '''prep = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # fill any NaN with the column median
    ("log", FunctionTransformer(np.log1p)),         # compress the huge right tail: log(1 + x)
    ("scaler", RobustScaler()),                     # center on the median, scale by the IQR
])

X_train_scaled = prep.fit_transform(X_train)   # learn median / IQR from TRAIN only
X_test_scaled  = prep.transform(X_test)        # reuse those numbers on TEST''',
    language="python",
)
st.markdown(
    "**Why fit on the training split only?** The imputer's medians and the "
    "scaler's median and IQR are learned from data. If they were learned from "
    "the full dataset, information about the test set would leak into training "
    "and the test score would look better than it really is. So the pipeline "
    "calls `fit_transform` on train and only `transform` on test."
)

# Train everything (cached on the sidebar settings)
trained = train_all(
    X_train, X_test, y_train,
    dt_depth, rf_trees, rf_depth, lr_C, knn_k, knn_weights, balanced,
)

scaled_preview = pd.DataFrame(
    trained["data"]["Logistic Regression"][0][:5], columns=X_train.columns
)
st.write("First 5 scaled training rows:")
st.dataframe(scaled_preview)

st.caption(
    "After scaling, values below the column median are negative, values equal to "
    "it are 0, and values above it are positive, which is expected."
)

# --- Models -----------------------------------------------------------------
st.header("Models")
st.write("Rather than picking one algorithm at random, I selected four models from distinct "
         "families to test different assumptions about how software defects behave—comparing "
         "a linear baseline, a single rule-based tree, a variance-reducing ensemble, and a local "
         "distance-based classifier.")
st.caption("Click a tab to see each model's current settings and why it is included.")

cw_label = "'balanced'" if balanced else "None"
tab_dt, tab_rf, tab_lr, tab_knn = st.tabs(
    ["Decision Tree", "Random Forest", "Logistic Regression", "KNN"]
)

with tab_dt:
    st.markdown(
        f"**Parameters:** `max_depth={dt_depth}`, `class_weight={cw_label}`, "
        f"`random_state={RANDOM_STATE}`  \n"
        "**Data:** un-scaled (imputed only)"
    )
    st.markdown(
        "A decision tree learns a series of if/else splits on feature thresholds. "
        "It is easy to explain to reviewers and needs almost no outlier handling. "
        "Capping `max_depth` stops it from growing until it memorizes the "
        "training data. Serves as an interpretable, non-linear baseline. Software "
        "quality guidelines often rely on hard complexity cutoffs, so a single tree "
        "tests how well simple threshold rules separate defective modules—and gives "
        "us a transparent baseline to measure whether ensembling actually helps."
    )

with tab_rf:
    st.markdown(
        f"**Parameters:** `n_estimators={rf_trees}`, `max_depth={rf_depth}`, "
        f"`class_weight={cw_label}`, `random_state={RANDOM_STATE}`  \n"
        "**Data:** un-scaled (imputed only)"
    )
    st.markdown(
        "A random forest averages many trees, each trained on a random sample of "
        "rows and features. That averaging reduces the overfitting a single tree "
        "is prone to, and it handles skew and highly correlated features well "
        "while keeping the same no-scaling convenience. Upgrades the single "
        "Decision Tree to test whether ensembling reduces overfitting on noisy "
        "software metrics. By averaging across many trees, it stabilizes boundary "
        "predictions and handles correlated Halstead and McCabe features without "
        "needing scaling."
    )

with tab_lr:
    st.markdown(
        f"**Parameters:** `C={lr_C}`, `class_weight={cw_label}`, `max_iter=1000`  \n"
        "**Data:** log1p + RobustScaler"
    )
    st.markdown(
        "Logistic regression fits a linear boundary between the classes and "
        "gives probabilities, making it a simple, interpretable baseline. Extreme "
        "values would distort that boundary, which is why it needs the log and "
        "robust scaling. `C` controls regularization (smaller means stronger), "
        "which also helps with the correlated features seen earlier. Acts as our "
        "linear baseline on the `log1p` + `RobustScaler` features. It tests whether "
        "defect risk increases smoothly with module size and complexity, and gives "
        "us a clean benchmark to see if non-linear trees are even necessary."

    )

with tab_knn:
    st.markdown(
        f"**Parameters:** `n_neighbors={knn_k}`, `weights='{knn_weights}'`  \n"
        "**Data:** log1p + RobustScaler"
    )
    st.markdown(
        "KNN classifies a module by the labels of its closest neighbors, so it "
        "depends entirely on distance and needs scaled features. Using several "
        "neighbors smooths out noise, and distance weighting lets closer "
        "neighbors count more. Note that KNN has **no** `class_weight` option, so "
        "it tends to lean toward the majority (clean) class. Tests a purely local "
        "assumption—whether modules with similar size and complexity profiles share "
        "the same defect outcome—using `log1p` + `RobustScaler` distances. Because "
        "scikit-learn's KNN doesn't support `class_weight='balanced'`, it also "
        "shows how an unweighted distance classifier behaves on imbalanced defect data."
    )

st.subheader("What class_weight='balanced' does")
counts = y_train.value_counts().sort_index()
weights = len(y_train) / (2 * counts)
st.markdown(
    "Only about one in five modules is defective, so a model can score decent "
    "accuracy by mostly predicting 'clean'. `class_weight='balanced'` makes "
    "mistakes on the rare class cost more during training, using the formula "
    "`n_samples / (n_classes * class_count)`."
)
weight_table = pd.DataFrame(
    {"class": ["Clean (0)", "Defective (1)"], "count": counts.values,
     "weight": weights.round(3).values}
)
st.dataframe(weight_table, hide_index=True)
st.caption(
    "The trade-off: the model catches more real defects (higher recall) but "
    "raises more false alarms (lower precision), which pulls overall accuracy down."
)

st.success("Success: All four models are fitted on the training split.")

# Hand everything to later stages (evaluation page, etc.)
st.session_state["trained"] = {
    **trained,
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "feature_names": list(X_train.columns),
}

st.info(
    "**Next Up — Evaluating Models:** With all four models trained using leak-free "
    "pipelines and class-imbalance adjustments, we now move to **Evaluating Models** "
    "to compare their precision, recall, F1, and ROC-AUC on the held-out test set—seeing "
    "which model best catches defective modules without drowning in false alarms."
)