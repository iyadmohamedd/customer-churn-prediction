# Customer Churn Prediction

Machine learning project predicting customer churn from behavioural and subscription data, built as part of the **UneeQ Interns** program.

Includes a full ML pipeline (cleaning → encoding → training → evaluation), a feature-importance analysis, and an interactive **Streamlit** web app for live predictions.

---

## Overview

The goal is to predict whether a customer will churn (leave) based on attributes such as tenure, support calls, payment behaviour, spend, and contract type.

**Final model:** Random Forest Classifier — **99.95% accuracy** on a held-out test set.

> ⚠️ **Honest note on that accuracy:** a score this high is unrealistic for real-world churn prediction, where human behaviour is noisy and hard to predict. It strongly suggests this dataset is synthetic, with deterministic rules the model learned easily. The more meaningful outcome of this project was diagnosing a train/test distribution mismatch (see below) — not the headline number.

---

## Dataset

- **Source:** Customer Churn Dataset (Kaggle)
- **Size:** 440,833 rows × 12 columns
- **Target variable:** `Churn` (1 = customer left, 0 = customer stayed)

**Features:**

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Customer age |
| Gender | Categorical | Male / Female |
| Tenure | Numeric | Months as a customer |
| Usage Frequency | Numeric | How often the service is used |
| Support Calls | Numeric | Number of support contacts |
| Payment Delay | Numeric | Days payment was delayed |
| Subscription Type | Categorical | Basic / Standard / Premium |
| Contract Length | Categorical | Monthly / Quarterly / Annual |
| Total Spend | Numeric | Total amount spent |
| Last Interaction | Numeric | Days since last interaction |

---

## The key finding: a train/test distribution mismatch

The dataset ships as two separate files — a training set and a testing set. Training on one and evaluating on the other produced poor results:

| Model | Accuracy (provided test file) |
|---|---|
| Logistic Regression | 57.1% |
| Random Forest | 50.3% |

A more powerful model performing *worse* was the signal that something was wrong with the data rather than the modelling approach.

Comparing `.describe()` statistics across the two files revealed the problem. Several columns were on entirely different scales:

- **`Support Calls`** — training file ranged **0–10**; the testing file contained values well beyond that range, with a median above the training maximum.
- **`Tenure`** and other columns showed similar shifts and misalignment.

A model that learns "8 support calls is unusually high" from a 0–10 world cannot apply that rule to data where 19 is typical. Supervised learning assumes train and test come from the **same underlying distribution** — here they did not.

**Fix:** discard the mismatched test file and split the (internally consistent) training file into an 80/20 train/test split with `train_test_split(..., stratify=y)`.

| Model | Accuracy (self-split data) |
|---|---|
| Random Forest | **99.95%** |

Same model, same code — the only change was feeding it internally consistent data.

---

## Results

**Confusion matrix (Random Forest, 88,167 test samples):**

|  | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 38,164 | 3 |
| **Actual: Churn** | 37 | 49,963 |

Only 40 misclassifications out of 88,167 — precision, recall, and F1 all 1.00 across both classes.

---

## Feature importance

![Feature Importance](feature_importance.png)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Support Calls | 0.288 |
| 2 | Total Spend | 0.219 |
| 3 | Age | 0.142 |
| 4 | Contract Length (Monthly) | 0.136 |
| 5 | Payment Delay | 0.120 |

The top five features account for roughly **91%** of the model's decisions.

**Business interpretation:**
- **Support Calls** is the single strongest churn signal — repeated support contact indicates frustration that precedes cancellation.
- **Monthly contracts** churn far more than annual ones, which is intuitive: no lock-in means no switching cost.
- **Subscription Type is nearly irrelevant** (<0.1% combined). Which plan a customer is on says almost nothing about whether they'll leave.
- Retention effort is therefore better spent on **support experience and contract structure** than on plan upgrades.

---

## Project structure

```
.
├── churn_prediction.ipynb    # Full analysis: cleaning, encoding, training, evaluation
├── app.py                    # Streamlit web app for live predictions
├── churn_model.pkl           # Trained Random Forest model
├── feature_importance.png    # Feature importance chart
├── requirements.txt          # Dependencies
└── README.md
```

---

## Methodology

1. **Data loading & inspection** — `shape`, `head()`, `info()`, `describe()`
2. **Cleaning** — identified and removed a single fully-null row
3. **Encoding** — one-hot encoded `Gender`, `Subscription Type`, and `Contract Length` with `drop_first=True`, avoiding the false ordinal relationship that label encoding would imply
4. **Scaling** — `StandardScaler` applied for Logistic Regression (fit on train only, then applied to test). Not used for Random Forest, since tree-based models split on thresholds and are unaffected by feature scale
5. **Modelling** — Logistic Regression as a baseline, then Random Forest
6. **Diagnosis** — investigated poor cross-file performance and identified the distribution mismatch
7. **Evaluation** — accuracy, confusion matrix, and per-class precision/recall/F1
8. **Deployment** — saved the model with `joblib` and built a Streamlit interface

---

## Running the project

**1. Clone and set up the environment**

```bash
git clone <your-repo-url>
cd <repo-name>

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

**2. Explore the analysis**

Open `churn_prediction.ipynb` in Jupyter or VS Code and run all cells.

**3. Launch the web app**

```bash
streamlit run app.py
```

The app opens in your browser. Enter customer details and click **Predict** for a live churn prediction.

---

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `Streamlit` · `joblib` · `Jupyter`

---

## Links

- **Demo video:** [YouTube](#)
- **Author:** [LinkedIn](#)

---

*Built for the UneeQ Interns machine learning program.*
