"""Stage 4: is the model actually good?"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.title("Evaluating the Models")

# ----------------------------------------------------------------------------
# Pull the fitted models and test sets saved by the Training page
# ----------------------------------------------------------------------------
if "trained" not in st.session_state:
    st.warning("No trained models found yet. Open the **Training the Models** page first, then come back here.")
    st.stop()

trained = st.session_state["trained"]
models = trained["models"]  # name -> fitted model
data = trained["data"]      # name -> (X_train_matrix, X_test_matrix)
y_test = trained["y_test"].to_numpy()
feature_names = trained["feature_names"]

names = list(models.keys())
test_X = {n: data[n][1] for n in names}
preds = {n: models[n].predict(test_X[n]) for n in names}
probas = {n: models[n].predict_proba(test_X[n])[:, 1] for n in names}

n_test = len(y_test)
n_defective = int(y_test.sum())
n_clean = n_test - n_defective
baseline_acc = n_clean / n_test

st.caption(
    f"Evaluated on the held-out test set: {n_test:,} modules, "
    f"{n_clean:,} clean and {n_defective:,} defective "
    f"({n_defective / n_test * 100:.1f}% defective)."
)

# --- Metrics table ----------------------------------------------------------
st.header("Metric comparison")
rows = []
for n in names:
    rows.append(
        {
            "Model": n,
            "Accuracy": accuracy_score(y_test, preds[n]),
            "Precision": precision_score(y_test, preds[n], zero_division=0),
            "Recall": recall_score(y_test, preds[n], zero_division=0),
            "F1": f1_score(y_test, preds[n], zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probas[n]),
        }
    )
rows.append(
    {
        "Model": "Baseline: always 'Clean'",
        "Accuracy": baseline_acc,
        "Precision": 0.0,
        "Recall": 0.0,
        "F1": 0.0,
        "ROC AUC": 0.5,
    }
)
metrics = pd.DataFrame(rows).set_index("Model")
fmt = {c: "{:.3f}" for c in metrics.columns}
st.dataframe(
    metrics.style.format(fmt).highlight_max(axis=0, color="#cfe8cf", subset=pd.IndexSlice[names, :])
)
st.caption(
    "Precision, recall and F1 are for the **defective** class, since catching "
    "defects is the point. Green marks the best real model in each column."
)

st.subheader("Why accuracy is misleading here")
st.markdown(
    f"Only about {n_defective / n_test * 100:.0f}% of modules are defective, so a "
    f"'model' that blindly predicts **Clean** every time scores "
    f"**{baseline_acc * 100:.1f}% accuracy** while catching zero defects. That "
    "baseline is in the last row of the table. A model using "
    "`class_weight='balanced'` deliberately accepts more false alarms to catch "
    "more real bugs, which pulls its accuracy *below* that baseline even though "
    "it is far more useful. That is why precision, recall, F1 and ROC AUC matter "
    "more than accuracy for this problem."
)

# --- Classification reports -------------------------------------------------
st.header("Classification reports")
st.markdown(
    "- **Precision:** when the model flags a module as defective, how often is it "
    "right? Low precision means reviewers waste time on clean code.\n"
    "- **Recall:** out of all the truly defective modules, what share did the "
    "model catch? Low recall means real bugs slip through.\n"
    "- **F1-score:** a single number balancing precision and recall (their "
    "harmonic mean), useful for comparing models.\n"
    "- **Support:** the true number of test modules in each class."
)

report_tabs = st.tabs(names)
for tab, n in zip(report_tabs, names):
    with tab:
        rep = classification_report(
            y_test, preds[n], target_names=["Clean", "Defective"],
            output_dict=True, zero_division=0,
        )
        rep_df = pd.DataFrame(rep).T
        rep_df["support"] = rep_df["support"].astype(int)
        st.dataframe(
            rep_df.style.format(
                {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}
            )
        )

# --- Confusion matrices -----------------------------------------------------
st.header("Confusion matrices")
st.markdown(
    "Each matrix shows where a model gets confused: real bugs it caught (bottom "
    "right), real bugs it missed (bottom left), false alarms on clean modules "
    "(top right) and clean modules correctly passed (top left)."
)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, n in zip(axes.ravel(), names):
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds[n],
        display_labels=["Clean", "Defective"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(n)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

cm_rows = []
for n in names:
    tn, fp, fn, tp = confusion_matrix(y_test, preds[n]).ravel()
    cm_rows.append(
        {
            "Model": n,
            "Real bugs caught": int(tp),
            "Real bugs missed": int(fn),
            "False alarms": int(fp),
            "% of bugs missed": fn / (tp + fn) * 100 if (tp + fn) else 0.0,
        }
    )
cm_df = pd.DataFrame(cm_rows).set_index("Model")
st.dataframe(cm_df.style.format({"% of bugs missed": "{:.0f}%"}))
st.caption(
    f"Out of {n_defective:,} truly defective modules. Models with very few false "
    "alarms but many missed bugs are being cautious in the wrong direction for "
    "defect detection."
)

# --- ROC curves -------------------------------------------------------------
st.header("ROC curves")
st.markdown(
    "The ROC curve plots the bug-catch rate (recall) against the false-alarm "
    "rate across **every possible threshold**, so it judges how well a model "
    "*ranks* risky modules above safe ones, independent of the default 0.5 "
    "cutoff. The area under it (AUC) is the probability that a random defective "
    "module is ranked above a random clean one: 0.5 is a coin flip, 1.0 is perfect."
)

fig, ax = plt.subplots(figsize=(8, 6))
for n in names:
    RocCurveDisplay.from_predictions(y_test, probas[n], name=n, ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess (AUC = 0.50)")
ax.set_title("JM1 ROC Curves Comparison")
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

auc_series = metrics.loc[names, "ROC AUC"].sort_values(ascending=False)
st.dataframe(auc_series.to_frame().style.format("{:.4f}"))
best = auc_series.index[0]
st.write(
    f"**Highest AUC: {best}** ({auc_series.iloc[0]:.4f}), meaning it ranks a random "
    f"defective module above a random clean one {auc_series.iloc[0] * 100:.1f}% of the time."
)
st.caption(
    "A single decision tree gives a jagged curve because a shallow tree only "
    "produces a handful of distinct probability values. If a model's AUC is "
    "close to the others but its recall at the default cutoff is low (KNN is the "
    "usual example), the weakness is largely the 0.5 threshold on imbalanced "
    "data, which the next section lets you explore."
)

# --- Threshold trade-off ----------------------------------------------------
st.header("Bugs caught vs. false alarms")
st.markdown(
    "Models predict a probability, and 'defective' is just probability above a "
    "cutoff. Lowering the cutoff catches more bugs but raises more false alarms. "
    "Drag the slider to see the trade-off."
)

sel = st.selectbox("Model", names, index=names.index(best))
thr = st.slider("Decision threshold", 0.01, 0.99, 0.50, 0.01)


def prf(y_true, pred):
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f, tp, fp, fn, tn


p_sel = probas[sel]
pred_thr = (p_sel >= thr).astype(int)
prec, rec, f1v, tp, fp, fn, tn = prf(y_test, pred_thr)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{prec:.3f}")
c2.metric("Recall", f"{rec:.3f}")
c3.metric("F1", f"{f1v:.3f}")
c4.metric("Accuracy", f"{(tp + tn) / n_test:.3f}")

st.dataframe(
    pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actually clean", "Actually defective"],
        columns=["Predicted clean", "Predicted defective"],
    )
)

grid = np.round(np.arange(0.02, 1.0, 0.02), 2)
sweep = np.array([prf(y_test, (p_sel >= t).astype(int))[:3] for t in grid])

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(grid, sweep[:, 0], label="Precision")
ax.plot(grid, sweep[:, 1], label="Recall")
ax.plot(grid, sweep[:, 2], label="F1", linestyle="--")
ax.axvline(thr, color="black", linewidth=1, label="Current threshold")
ax.set_xlabel("Decision threshold")
ax.set_ylabel("Score (defective class)")
ax.set_title(f"{sel}: precision / recall / F1 vs. threshold")
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

best_t = float(grid[int(np.argmax(sweep[:, 2]))])
st.write(f"Threshold that maximizes F1 on this test set: **{best_t:.2f}**")
st.caption(
    "Caution: choosing the threshold by looking at the test set makes the test "
    "scores slightly optimistic. For a fair final number, pick the threshold on "
    "the training data or a separate validation split and then report the test "
    "result once."
)

# --- Feature importance (from the notebook) ---------------------------------
st.header("Which features drive the predictions?")
imp_tabs = st.tabs(["Logistic regression coefficients", "Random forest importances"])

with imp_tabs[0]:
    lr = models["Logistic Regression"]
    coefs = pd.Series(lr.coef_[0], index=feature_names)
    coefs_sorted = coefs.reindex(coefs.abs().sort_values().index)
    colors = ["crimson" if v > 0 else "steelblue" for v in coefs_sorted]

    fig, ax = plt.subplots(figsize=(9, 7))
    coefs_sorted.plot(kind="barh", color=colors, ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Logistic Regression Feature Impact (Red = Increases Defect Risk)")
    ax.set_xlabel("Log-odds coefficient (on log1p + RobustScaler features)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    top5 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
    top5_df = pd.DataFrame(
        {
            "feature": top5.index,
            "coefficient": top5.values,
            "effect": ["raises defect risk" if v > 0 else "lowers defect risk" for v in top5.values],
        }
    )
    st.write("**Top 5 by absolute coefficient**")
    st.dataframe(top5_df.style.format({"coefficient": "{:.3f}"}), hide_index=True)
    st.markdown(
        "Red bars push the predicted probability of a defect up as the feature "
        "grows, blue bars push it down, and bars near zero were mostly ignored. "
        "**Be careful reading individual signs.** Many features are near-duplicates "
        "of each other (see the correlation page), so the model can give one a large "
        "positive weight and a correlated partner a large negative weight to offset "
        "it. A negative coefficient on something like volume or total operands does "
        "not mean that more code is safer; it usually means the signal is being "
        "shared out among overlapping metrics."
    )

with imp_tabs[1]:
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    imp.plot(kind="barh", color="teal", ax=ax)
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance (share of total impurity reduction)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Forest importances show how much each feature helped the splits but not "
        "the direction of the effect. Correlated features also split the credit "
        "between them here."
    )