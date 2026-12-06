"""Run w/ - streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="JM1 Defect Prediction", layout="wide")

st.title("Predicting Defect-Prone Software Modules")
st.caption("NASA JM1 dataset · Decision Tree, Random Forest, Logistic Regression, KNN")

# --- Motivation -------------------------------------------------------------
st.header("Why this project")
st.write(
    "Software engineers spend a lot of time developing code, and more and more of it "
    "is now written with AI. That makes the way code is created a real concern, along "
    "with its security and accuracy. There need to be metrics and checks for how code "
    "is made, and for whether defects can be found before deployment."
)
st.write(
    "Security is an increasing concern in software, especially with AI. This project "
    "looks at some of the indicators of defect-prone code, and at the historical data "
    "that tracks those defects."
)

# --- Learning objectives (interactive cards) --------------------------------
st.header("Learning Objectives")

OBJECTIVES = [
    {
        "tab": "1 · Preprocessing",
        "title": "Data preprocessing and feature engineering",
        "outcome": (
            "I will be able to preprocess a real-world software metrics dataset by "
            "identifying missing values, examining feature distributions, managing "
            "inconsistent data, and selecting relevant software metrics for predictive "
            "modeling."
        ),
        "why": (
            "I want to learn how software characteristics can be transformed into "
            "meaningful features for machine learning. This will also help me develop "
            "stronger data preparation skills when working with real-world datasets."
        ),
        "page": "pages/cleaningData.py",
        "page_label": "See it in the app: Cleaning the Data",
    },
    {
        "tab": "2 · Modeling & evaluation",
        "title": "Predictive modeling and evaluation",
        "outcome": (
            "I will be able to develop and compare multiple classification models for "
            "predicting software defects and evaluate their performance using precision, "
            "recall, F1-score, and other metrics. I am choosing a dataset that keeps a "
            "history of defective software along with its features (lines of code, "
            "complexity, branch count, and so on) and using Random Forest and logistic "
            "regression to predict defective or not."
        ),
        "why": (
            "I want to explore how machine learning can support software quality "
            "assurance and determine which models are most effective at identifying "
            "potentially defective software modules. Security is an increasing concern "
            "in software now, especially with AI, and I think it is worth studying the "
            "indicators of these concerns and the data that tracks the history of "
            "defects."
        ),
        "page": "pages/evaluatingModels.py",
        "page_label": "See it in the app: Evaluating the Models",
    },
    {
        "tab": "3 · Interpretability",
        "title": "Model interpretability and practical application",
        "outcome": (
            "I will be able to interpret the results of a predictive model using feature "
            "importance techniques and develop a visualization that communicates the "
            "model's predictions and findings."
        ),
        "why": (
            "I want to understand not only whether a model makes accurate predictions, "
            "but also which software characteristics influence those predictions. This "
            "will help me connect data science techniques to practical software "
            "engineering decisions. I chose to build a Streamlit dashboard for practical "
            "experience building dashboards for industry."
        ),
        "page": "pages/interpretRes.py",
        "page_label": "See it in the app: Interpreting the Results",
    },
]

tabs = st.tabs([o["tab"] for o in OBJECTIVES])
for tab, obj in zip(tabs, OBJECTIVES):
    with tab:
        with st.container(border=True):
            st.subheader(obj["title"])
            st.markdown("**I will be able to…**")
            st.write(obj["outcome"])
            st.markdown("**Why I chose this**")
            st.write(obj["why"])
            st.page_link(obj["page"], label=obj["page_label"])

# --- Research questions -----------------------------------------------------
st.header("Research questions")
st.markdown(
    "1. Which software metrics have the strongest relationship with historical "
    "software defects?\n"
    "2. How accurately can Decision Tree and Random Forest models identify "
    "defect-prone modules?\n"
    "3. Which model provides the most useful balance between identifying defects "
    "and minimizing false alarms?"
)

st.write("As we continue throught the analysis, each of these questions will be answered"
         " with the help of data, implementation methods, and analysis choices.")

# --- Project stages ---------------------------------------------------------
st.header("How the project is organized")
st.markdown(
    "1. **Explore the dataset** (missing values, distributions, outliers)\n"
    "2. **Explore relationships** between features (correlation matrix, histograms, boxplots)\n"
    "3. **Train models** (decision tree, random forest, logistic regression, K-Nearest Neighbors/KNN)\n"
    "4. **Determine the performance of models**\n"
    "5. **Interpret the findings**"
)
st.info("Use the sidebar to walk through each step.")

# --- Dataset ----------------------------------------------------------------
st.header("The dataset")
st.write(
    "The data is NASA's JM1 module-level dataset from the PROMISE repository. "
    "Each row is one software module, described by static code metrics, with a "
    "label saying whether it had a defect."
)
st.write(
    "The NASA PROMISE datasets were very interesting to see and experience; the "
    "main point of the datasets is to help researchers build and test predictive models for "
    "future software development, while also being a hub for smart resource allocation "
    "and creating a public research benchmark."
)
st.markdown("[Source: NASA PROMISE dataset repository (jm1.csv)]"
            "(https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository/blob/main/jm1.csv)")

st.subheader("Additional Dataset Options")
st.markdown(
    "- **CM1: Spacecraft instrument.** Data from a NASA spacecraft instrument written "
    "in C. Relatively small, around 300 to 500 modules depending on the version.\n"
    "- **JM1: Real-time predictive ground system.** Data from a real-time C system that "
    "uses simulations to generate predictions. Much larger than CM1, around 7,700 to "
    "10,800+ modules.\n"
    "- **KC1 and KC2: Ground data and science data systems.** Both come from NASA "
    "ground-related software. KC1 is storage management software for receiving and "
    "processing ground data (C++). KC2 is software for science data processing.\n"
    "- **PC1: Flight software.** Data from flight software for an Earth-orbiting "
    "satellite."
)
st.write(
    "I chose **JM1** because of its size. It is the largest of these and one of the "
    "most common choices for training, which gives the models more examples to learn "
    "from and reduces overfitting."
)

st.subheader("What \"defective\" means")
st.write(
    "A module is marked defective if code issues, faults, or requirement deviations "
    "were identified during testing, review, or operation. It is recorded as a "
    "true/false flag alongside static code metrics like lines of code and cyclomatic "
    "complexity. Let's keep this definition in mind as we continue our analysis and "
    "check our findings."
)

# --- Column guide -----------------------------------------------------------
st.header("Defining the metrics")
st.write(
    "The dataset has 21 metrics and one label: loc, v(g), ev(g), iv(g), n, v, l, d, "
    "i, e, b, t, lOCode, lOComment, lOBlank, locCodeAndComment, uniq_Op, uniq_Opnd, "
    "total_Op, total_Opnd, branchCount, defects."
)

st.subheader("Basic line counts and control flow")
st.markdown(
    "- **loc:** McCabe's total lines of code in the module.\n"
    "- **lOCode:** lines containing actual executable code.\n"
    "- **lOComment:** lines containing comments.\n"
    "- **lOBlank:** blank lines.\n"
    "- **locCodeAndComment:** lines containing both code and a comment.\n"
    "- **branchCount:** total branches in the control flow graph (if, else, for, while, case)."
)

st.subheader("McCabe complexity metrics")
st.write(
    "Thomas J. McCabe Sr. invented cyclomatic complexity in 1976, and it became the "
    "industry standard for measuring complexity. These metrics measure how tangled "
    "the logic paths are inside a module."
)
st.markdown(
    "- **v(g), cyclomatic complexity:** the number of linearly independent paths "
    "through the code. Higher means more branches and harder testing.\n"
    "- **ev(g), essential complexity:** how much unstructured logic (goto, breaks, "
    "early returns inside loops) cannot be reduced to clean structured blocks.\n"
    "- **iv(g), design complexity:** the cyclomatic complexity of the module's calls "
    "to other modules, which measures structural coupling and integration complexity."
)

st.subheader("Halstead operator and operand counts")
st.write(
    "Halstead metrics treat code like a language made of operators (+, =, if, while, "
    "function calls) and operands (variables, constants, literals)."
)
st.markdown(
    "- **uniq_Op:** number of unique operators.\n"
    "- **uniq_Opnd:** number of unique operands.\n"
    "- **total_Op:** total count of all operators.\n"
    "- **total_Opnd:** total count of all operands."
)

st.subheader("Halstead derived metrics")
st.write("These are calculated directly from the four counts above.")
st.markdown(
    "- **n, program length:** total_Op + total_Opnd.\n"
    "- **v, volume:** the size of the implementation in bits, factoring in both length "
    "and vocabulary size.\n"
    "- **l, program level:** how compactly or abstractly the code is written (the "
    "inverse of difficulty).\n"
    "- **d, difficulty:** how error-prone or hard the code is to write and understand. "
    "It rises with more unique operators and repeated operands.\n"
    "- **i, intelligence:** the amount of information or algorithmic content (l × v).\n"
    "- **e, effort:** the estimated mental effort to write or understand the code (d × v).\n"
    "- **b, delivered bugs:** Halstead's mathematical estimate of how many bugs are "
    "hiding in the module (v / 3000). I will compare this estimate against the real "
    "defect label.\n"
    "- **t, time estimator:** estimated seconds to program the module (e / 18)."
)

st.subheader("Target label")
st.markdown(
    "- **defects:** whether the module actually had one or more reported defects "
    "(true/false)."
)

st.subheader("Metrics I plan to compare")
st.write(
    "lOCode (executable code), locCodeAndComment, v(g), ev(g), iv(g), total_Op, "
    "total_Opnd, n, d, i, and e. I will also use b (estimated bugs) to compare "
    "against the real defect label."
)

st.info(
    "Next, we will continue with cleaning the data. One of the most interesting "
    "parts of this project were the variables available to deduce defects. I have learned "
    "various methods of coding during my time at Baylor, and I was excited to see if "
    "methods we were advised not to use/implement affected the integrity of our code as "
    "much as our professors implied."
)