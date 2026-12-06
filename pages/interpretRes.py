"""Stage 5: what drives the predictions, and what does it mean?"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.title("Interpreting the Results")

# ----------------------------------------------------------------------------
# Pull the fitted models and data saved by the Training page
# ----------------------------------------------------------------------------
if "trained" not in st.session_state:
    st.warning("No trained models found yet. Open the **Training the Models** page first, then come back here.")
    st.stop()

T = st.session_state["trained"]
models = T["models"]
data = T["data"]
prep = T["prep"]
imputer = T["imputer"]
X_train, X_test = T["X_train"], T["X_test"]
y_train, y_test = T["y_train"], T["y_test"]
features = T["feature_names"]
names = list(models.keys())

y_true = y_test.to_numpy()
preds = {n: models[n].predict(data[n][1]) for n in names}
probas = {n: models[n].predict_proba(data[n][1])[:, 1] for n in names}

# Summary table used throughout the page
summary = pd.DataFrame(
    {
        n: {
            "Accuracy": accuracy_score(y_true, preds[n]),
            "Precision": precision_score(y_true, preds[n], zero_division=0),
            "Recall": recall_score(y_true, preds[n], zero_division=0),
            "F1": f1_score(y_true, preds[n], zero_division=0),
            "ROC AUC": roc_auc_score(y_true, probas[n]),
        }
        for n in names
    }
).T
best_auc = summary["ROC AUC"].idxmax()
best_f1 = summary["F1"].idxmax()
best_recall = summary["Recall"].idxmax()
baseline_acc = 1 - y_true.mean()

# Importance values per model
lr_coef = pd.Series(models["Logistic Regression"].coef_[0], index=features)
rf_imp = pd.Series(models["Random Forest"].feature_importances_, index=features)
dt_imp = pd.Series(models["Decision Tree"].feature_importances_, index=features)

# --- Feature importance -----------------------------------------------------
st.header("Which metrics matter most?")
st.markdown(
    "Three of the models can tell us which features they leaned on. They measure "
    "it differently, so I compared them side by side."
)

imp_tabs = st.tabs(["Logistic regression", "Random forest", "Decision tree"])

with imp_tabs[0]:
    s = lr_coef.reindex(lr_coef.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(9, 7))
    s.plot(kind="barh", color=["crimson" if v > 0 else "steelblue" for v in s], ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Logistic Regression Coefficients (Red = Increases Defect Risk)")
    ax.set_xlabel("Log-odds coefficient (log1p + RobustScaler features)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with imp_tabs[1]:
    s = rf_imp.sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    s.plot(kind="barh", color="teal", ax=ax)
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance (share of impurity reduction)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with imp_tabs[2]:
    s = dt_imp.sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    s.plot(kind="barh", color="darkorange", ax=ax)
    ax.set_title("Decision Tree Feature Importance")
    ax.set_xlabel("Importance (share of impurity reduction)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

top_lr = lr_coef.abs().sort_values(ascending=False).head(5).index.tolist()
top_rf = rf_imp.sort_values(ascending=False).head(5).index.tolist()
top_dt = dt_imp.sort_values(ascending=False).head(5).index.tolist()

top_table = pd.DataFrame(
    {
        "Rank": [1, 2, 3, 4, 5],
        "Logistic regression": top_lr,
        "Random forest": top_rf,
        "Decision tree": top_dt,
    }
)
st.write("**Top 5 features per model**")
st.dataframe(top_table, hide_index=True)

st.info(
    "**Caveat: correlated features make coefficients unreliable.** Many of these "
    "metrics are near-duplicates (for example `t` and `e`, `v` and `n`, "
    "`branchCount` and `v(g)`). When features overlap, logistic regression can "
    "give one a large positive weight and its partner a large negative weight to "
    "offset it, so a single negative coefficient does **not** mean that feature "
    "makes code safer. Tree-based importances have a related problem: credit is "
    "split between look-alike features. Read these charts as 'which *groups* of "
    "metrics carry signal', not as the effect of each metric alone."
)

# --- Answers to research questions ------------------------------------------
st.header("Research questions revisited")

st.subheader("Q1: Which software metrics are the strongest indicators of defects?")
shared = [f for f in top_lr if f in top_rf]
if shared:
    st.markdown(
        f"The features that appear in the top 5 of **both** logistic regression and "
        f"the random forest are: **{', '.join(f'`{f}`' for f in shared)}**. When two "
        "very different models agree, that is stronger evidence than either "
        "chart alone."
    )
else:
    st.markdown(
        "The logistic regression and random forest top-5 lists do not overlap, "
        "which fits the caveat above: with so many overlapping metrics, different "
        "models spread the credit differently."
    )
st.markdown(
    f"- Logistic regression's top 5: {', '.join(f'`{f}`' for f in top_lr)}\n"
    f"- Random forest's top 5: {', '.join(f'`{f}`' for f in top_rf)}\n\n"
    "Size and volume-style metrics (lines of code, operator and operand counts, "
    "Halstead measures) are what dominate software metric datasets, but no single "
    "metric is a strong predictor on its own. Earlier correlations of individual "
    "features with the defect label were modest."
)

st.subheader("Q2: How accurate are the models?")
st.dataframe(summary.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8cf"))
acc_lo, acc_hi = summary["Accuracy"].min(), summary["Accuracy"].max()
st.markdown(
    f"Accuracy ranges from **{acc_lo * 100:.0f}% to {acc_hi * 100:.0f}%**, but "
    f"accuracy alone is misleading: always guessing 'clean' would already score "
    f"{baseline_acc * 100:.0f}%. ROC AUC is a fairer yardstick, and the best model "
    f"(**{best_auc}**) reaches **{summary.loc[best_auc, 'ROC AUC']:.3f}**. That "
    "is clearly better than a coin flip (0.5) but far from perfect, so these "
    "models are useful for *ranking* risky modules, not for delivering verdicts."
)

st.subheader("Q3: Which model gives the best balance of catching bugs vs. false alarms?")
st.markdown(
    f"- **Best F1 (balance of precision and recall): {best_f1}** "
    f"({summary.loc[best_f1, 'F1']:.3f}), with recall of "
    f"{summary.loc[best_f1, 'Recall']:.2f} and precision of "
    f"{summary.loc[best_f1, 'Precision']:.2f}.\n"
    f"- **Highest recall (catches the most real bugs): {best_recall}** "
    f"({summary.loc[best_recall, 'Recall']:.2f}).\n"
    f"- **Highest precision (fewest false alarms): {summary['Precision'].idxmax()}** "
    f"({summary['Precision'].max():.2f}), though check its recall before being "
    "impressed. A model that rarely flags anything has few false alarms because "
    "it also misses most defects."
)
st.caption(
    "The Evaluation page's threshold slider shows that these balances are not "
    "fixed: moving the cutoff trades precision for recall."
)

# --- Why the winner won -----------------------------------------------------
st.header("Why did the best model win?")
st.markdown(f"Highest ROC AUC: **{best_auc}** ({summary.loc[best_auc, 'ROC AUC']:.3f}).")

if best_auc == "Logistic Regression":
    st.markdown(
        "Likely reasons it beat the others (these are explanations that fit the "
        "results, not proven causes):\n"
        "- **KNN** works in 21 dimensions where many features overlap, so "
        "'nearest' neighbours get noisy (the curse of dimensionality), and it has "
        "no `class_weight` option to correct for the class imbalance.\n"
        "- **A shallow decision tree** makes rigid, axis-aligned cuts, whereas bug "
        "risk plausibly rises smoothly as size and operator counts grow, which "
        "the smooth S-curve of logistic regression models naturally."
    )
elif best_auc == "Random Forest":
    st.markdown(
        "A random forest averages many trees, which smooths out the jagged "
        "decision boundary of a single shallow tree and copes well with skewed, "
        "overlapping features without needing scaling. KNN suffers from noisy "
        "neighbours in 21 dimensions and has no `class_weight` option."
    )
else:
    st.markdown(
        f"{best_auc} edged out the others on ranking quality. Check the ROC "
        "curves on the Evaluation page to see how close the contest was."
    )

st.markdown("Regardless of the model, three pipeline decisions made the results trustworthy:")
tail_cut = X_train["v(g)"].quantile(0.95) if "v(g)" in X_train.columns else None
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**1. Handling extreme skew**")
    st.markdown(
        "`np.log1p` plus `RobustScaler` tamed the long right tail instead of "
        "deleting it. Outliers were kept because the largest modules are "
        "disproportionately the defective ones."
    )
    if tail_cut is not None:
        in_tail = (X_train["v(g)"] >= tail_cut).to_numpy()
        st.caption(
            f"Defect rate in the top 5% of v(g): "
            f"{y_train.to_numpy()[in_tail].mean() * 100:.1f}% vs. "
            f"{y_train.mean() * 100:.1f}% overall."
        )
with c2:
    st.markdown("**2. Preventing data leakage**")
    st.markdown(
        "Duplicates were dropped before the split, and the imputer, log "
        "transform and scaler were fit on the 80% training split only, then "
        "applied to the test set."
    )
with c3:
    st.markdown("**3. Handling class imbalance**")
    st.markdown(
        f"With only about {y_true.mean() * 100:.0f}% defective modules, models "
        "used `class_weight='balanced'` and were judged on recall, F1 and ROC "
        f"AUC rather than the {baseline_acc * 100:.0f}% 'always clean' accuracy trap."
    )

# --- Limitations and next steps ---------------------------------------------
st.header("Limitations and next steps")


@st.cache_data
def conflicting_labels(X_a, X_b, y_a, y_b):
    """Rows whose 21 metrics are identical to another row but whose label differs."""
    d = pd.concat([X_a, X_b], ignore_index=True)
    d["_y"] = np.concatenate([y_a.to_numpy(), y_b.to_numpy()])
    cols = [c for c in d.columns if c != "_y"]
    n_labels = d.groupby(cols)["_y"].transform("nunique")
    return int((n_labels > 1).sum()), len(d)


n_conflict, n_total = conflicting_labels(X_train, X_test, y_train, y_test)

st.subheader("Limitations")
st.markdown(
    f"- **Duplicates with conflicting labels:** {n_conflict:,} of {n_total:,} "
    "modules share *identical* metrics with another module that has the "
    "*opposite* label. No model can separate these using the metrics alone, "
    "which puts a ceiling on achievable accuracy. Finding some way to handle these "
    "metrics to improve the performance of the analysis could be a future improvement.\n"
    "- **Static metrics only:** The features describe the size and structure of "
    "code, not what it does. They cannot see logic errors, requirement "
    "mismatches, developer experience, change history or test coverage.\n"
    "- **One dataset:** JM1 comes from a single NASA project and an older "
    "style of C code, so results may not transfer to other teams, languages or "
    "modern code bases.\n"
    "- **Overlapping features:** Strong multicollinearity makes individual "
    "importances hard to interpret.\n"
    "- **Moderate discriminative power:** An AUC around "
    f"{summary['ROC AUC'].max():.2f} means useful ranking, not reliable "
    "prediction, and a single train/test split gives only one noisy estimate."
)

st.subheader("Next steps")
st.markdown(
    "- Use **cross-validation** for more stable estimates than one split.\n"
    "- Try **gradient boosting** (e.g. XGBoost or LightGBM) and tune hyperparameters.\n"
    "- Reduce overlap with **feature selection or PCA**, or add regularization.\n"
    "- Choose the decision threshold on a **validation set** to fit how many "
    "false alarms a team can tolerate.\n"
    "- Test on **other PROMISE/NASA datasets** and on more modern code to see "
    "whether the findings generalize.\n"
    "- Add **process and history features** (code churn, author, past defects)."
)

# --- Practical takeaway -----------------------------------------------------
st.header("What this means for software teams")
st.markdown(
    "The most sensible use of a model like this is **triage, not judgement**. "
    "Static metrics are cheap to compute for any module, so a team can score "
    "everything automatically and send the highest-risk modules for extra review "
    "or testing before deployment, spending limited reviewer time where it is "
    "most likely to pay off. The recall/false-alarm trade-off lets a team choose "
    "its own balance: a safety-critical project can accept more false alarms to "
    "miss fewer bugs, while a team with little review capacity can raise the cutoff."
)
st.markdown(
    "This is increasingly relevant as AI-generated code becomes common. "
    "Generated code can be produced far faster than people can read it, and the "
    "same size and complexity metrics can be calculated on it automatically, "
    "making a screening step before deployment attractive. One caution: this "
    "model was trained on human-written NASA code, so it should not be assumed "
    "to work on AI-generated code without being re-validated on it."
)

st.subheader("Conclusion")
st.markdown(
    f"Software metrics carry real but limited information about defects. After "
    f"handling skew, duplicates and class imbalance, the best model "
    f"(**{best_auc}**, ROC AUC {summary.loc[best_auc, 'ROC AUC']:.2f}) ranks "
    f"defective modules above clean ones well above chance, and the best "
    f"precision/recall balance came from **{best_f1}** (F1 "
    f"{summary.loc[best_f1, 'F1']:.2f}). Size-related metrics appear most "
    "often among the top predictors, but heavy overlap between metrics, "
    "conflicting labels in the data and the lack of code semantics keep "
    "accuracy modest. The models are best used to **prioritize code review**, "
    "not to certify code as safe."
)

st.write(
    "**How to put this into practice:**\n"
    "1. **Score modules in CI/CD before code review:** Run static metric extraction "
    "on pull requests and score them with the Random Forest model to rank which "
    "files carry the highest defect risk.\n"
    "2. **Tune the cutoff to your team's capacity:** Use a lower threshold on "
    "safety-critical modules where missing a bug is costly, or a higher threshold "
    "when review bandwidth is tight and false alarms would slow developers down.\n"
    "3. **Focus human review on oversized, tangled modules:** Since size and "
    "branching metrics (`loc`, `v`, `branchCount`) drive risk the most, flag large "
    "or sprawling functions for refactoring and extra unit tests—while remembering "
    "that a low risk score does not guarantee bug-free logic.\n\n"
    "You can test how those metric changes shift a module's risk score in the "
    "simulator below."
)

# --- Live demo --------------------------------------------------------------
st.header("Try it: predict risk for a module")
st.caption(
    "Start from a preset, then optionally edit any metric. Features that are not "
    "edited keep the preset's values."
)

PRESETS = {
    "Typical module (median)": 0.50,
    "Large module (95th percentile)": 0.95,
    "Small module (10th percentile)": 0.10,
}
preset = st.radio("Preset", list(PRESETS.keys()), horizontal=True)
base_vals = X_train.quantile(PRESETS[preset])

inputs = {}
with st.expander("Edit module metrics", expanded=False):
    cols = st.columns(3)
    for i, f in enumerate(features):
        with cols[i % 3]:
            inputs[f] = st.number_input(
                f, min_value=0.0, value=float(base_vals[f]),
                format="%.4f", key=f"{preset}_{f}",
            )

# Fall back to preset values if the expander was never opened
row = pd.DataFrame([{f: inputs.get(f, float(base_vals[f])) for f in features}])

demo_scores = {
    "Logistic Regression": models["Logistic Regression"].predict_proba(prep.transform(row))[0, 1],
    "KNN": models["KNN"].predict_proba(prep.transform(row))[0, 1],
    "Decision Tree": models["Decision Tree"].predict_proba(imputer.transform(row))[0, 1],
    "Random Forest": models["Random Forest"].predict_proba(imputer.transform(row))[0, 1],
}
demo_thr = st.slider("Flag as high risk above", 0.05, 0.95, 0.50, 0.05, key="demo_thr")

cols = st.columns(len(demo_scores))
for col, (n, p) in zip(cols, demo_scores.items()):
    col.metric(n, f"{p * 100:.0f}%", "Flagged" if p >= demo_thr else "Not flagged",
               delta_color="inverse" if p >= demo_thr else "off")

st.caption(
    "These are model risk scores, not true probabilities. Training with "
    "`class_weight='balanced'` inflates them, so use them to compare modules "
    "against each other. Entering metric combinations that could not occur in "
    "real code (for example, huge volume with a tiny line count) gives "
    "unreliable results."
)

st.write(
    "**A scenario worth testing below:**\n"
    "- **Deceptively small module:** Set `loc = 18`, `v(g) = 3`, "
    "`branchCount = 5`, and `v = 161` (or leave the **Typical module** preset "
    "as-is, where models score **0%–41%**). Every model stays well below the "
    "0.50 cutoff—illustrating the **false-negative blind spot**: static metrics "
    "cannot see a subtle logic or edge-case bug hiding inside a short, tidy function."
)