# Software Defect Prediction on NASA JM1

An interactive Streamlit app that walks through a complete machine learning workflow: cleaning a software-metrics dataset, exploring it, training four models, evaluating them, and interpreting what they found.

The goal is to predict whether a software module is **defective** from static code metrics (lines of code, cyclomatic complexity, Halstead measures, and so on), and to understand how well that works and why.

Check out the live [Streamlit App](https://hannahross031-softwaredefectanalysis-app-imruyz.streamlit.app/) here!

## Research questions

1. Which software metrics are the strongest indicators of defects?
2. How accurate are the models?
3. Which model gives the best balance between catching real bugs and raising false alarms?

## Dataset

The app uses **JM1**, a NASA dataset from the PROMISE repository. Each row is one software module described by 21 static code metrics, plus a `defects` label (true/false).

| Group | Features |
|---|---|
| Size | `loc`, `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment` |
| Complexity | `v(g)` cyclomatic, `ev(g)` essential, `iv(g)` design, `branchCount` |
| Halstead | `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd` |

Key properties of the data that shape the whole project:

- **Heavy right skew.** A few giant modules have complexity in the hundreds (max `v(g)` is 470) while most sit below 15.
- **Class imbalance.** Roughly 1 in 5 modules is defective.
- **Duplicates.** The raw data contains nearly 2,000 exact duplicate rows, which would leak between train and test if left in.

## App pages

The app is a five-stage walkthrough. Pages 3 to 5 use the models trained on page 3, so open the pages in order.

| # | Page | What it does |
|---|---|---|
| 1 | **Cleaning the Data** | First look, `'?'` to `NaN` handling, summary statistics, complexity risk bands, skew and outlier analysis, duplicate removal, target label mapping |
| 2 | **Exploring Relationships** | Spearman correlation heatmap, most correlated feature pairs (with an explanation tab for each), features vs. defects, Halstead's bug estimate vs. real defects, preprocessing plan per model |
| 3 | **Training the Models** | Stratified 80/20 split, the preprocessing pipeline, Decision Tree / Random Forest / Logistic Regression / KNN, and sidebar controls that retrain on change |
| 4 | **Evaluating the Models** | Metric comparison, classification reports, confusion matrices, ROC curves, and a decision-threshold slider showing the precision/recall trade-off |
| 5 | **Interpreting the Results** | Feature importance, answers to the research questions, why the best model won, limitations, practical takeaways, conclusion, and a live risk-prediction demo |

## Method in brief

- **Cleaning:** `'?'` values become `NaN` and the affected rows are dropped (a tiny share of the data). Exact duplicates are removed *before* splitting. Outliers are deliberately **kept**, because the largest modules are disproportionately the defective ones.
- **Split:** 80% train / 20% test, stratified on the label, `random_state=42`.
- **Preprocessing:**
  - Decision Tree and Random Forest use the raw features (imputed only), since trees do not care about scale or skew.
  - Logistic Regression and KNN use `SimpleImputer(median)` -> `np.log1p` -> `RobustScaler`, **fit on the training split only** to prevent data leakage.
- **Imbalance:** `class_weight='balanced'` for the tree models and logistic regression. KNN has no such option. Models are judged on precision, recall, F1 and ROC AUC rather than accuracy, since always predicting "clean" already scores about 80%.

## Results

From the original notebook (Decision Tree, Logistic Regression and KNN), evaluated on the held-out test set of 1,782 modules (22.5% defective):

| Model | Accuracy | Defective precision | Defective recall | Defective F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.682 | 0.373 | 0.606 | 0.462 | 0.713 |
| Decision Tree | 0.679 | 0.362 | 0.561 | 0.440 | 0.670 |
| KNN | 0.775 | 0.500 | 0.197 | 0.283 | 0.662 |

Logistic regression ranked best by AUC and F1. KNN has the highest accuracy but misses about 80% of defective modules, which is a good example of why accuracy is misleading on imbalanced data. The Random Forest and the app's adjustable settings were added when the notebook was ported, so figures in the running app may differ slightly from this table. The app computes all of its numbers live.

## Limitations

- **Conflicting labels:** some modules have identical metrics but opposite labels, which caps how accurate any model can be.
- **Static metrics only:** the features describe size and structure, not logic errors, change history or test coverage.
- **One dataset:** JM1 comes from a single NASA project, so the results may not transfer to other teams, languages or modern code.
- **Correlated features:** many metrics are near-duplicates, so individual coefficients and importances should be read as groups of signal, not per-feature effects.
- **Moderate predictive power:** an AUC around 0.7 is useful for ranking risky modules, not for certifying code as safe.

## Running the app

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the app
streamlit run [your main app file].py
```

`requirements.txt` should include:

```
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Project structure

Adjust the names below to match your repository.

```
.
├── [main app file].py        # Streamlit entry point / navigation
├── utils.py                  # load_raw() loads the JM1 data
├── pages/
│   ├── cleaningData.py       # Stage 1: explore and clean
│   ├── relationships.py      # Stage 2: correlations and feature analysis
│   ├── training.py           # Stage 3: split, pipeline, model fitting
│   ├── evaluation.py         # Stage 4: metrics, confusion matrices, ROC, thresholds
│   └── interpretation.py     # Stage 5: importance, conclusions, live demo
├── data/                     # JM1 dataset (if stored locally)
└── requirements.txt
```

The pages share data through `st.session_state`: page 1 stores the cleaned data and page 3 stores the trained models and test sets for pages 4 and 5.

## Ideas for future work

- Use cross-validation for more stable performance estimates.
- Try gradient boosting (XGBoost or LightGBM) and tune hyperparameters.
- Reduce feature overlap with feature selection or PCA.
- Pick the decision threshold on a validation set to match a team's tolerance for false alarms.
- Test on other PROMISE/NASA datasets and on more modern code, including AI-generated code, before relying on the model there.

## Author

Hannah Ross - DSC 3344 (Baylor '26)
