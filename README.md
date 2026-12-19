# Credit Default Prediction

**Does adding five months of financial history improve next-month default predictions?** We compare a September snapshot with April–September history for the same customers. Our first validation result shows a small ranking gain from the September bill alone. The main comparison of C and D is still ahead.

### Start here

| Work | What to open | What it establishes |
| --- | --- | --- |
| 1. Data preparation | [Customer audit and split](notebooks/01_data_audit.ipynb) | Each customer appears once. All experiments use the same 24,000 training and 6,000 test IDs. |
| 2. Exploratory data analysis | [Repayment history, bills and payments](notebooks/02_exploratory_analysis.ipynb) | Steps 1–5 examine September. Step 6 compares earlier histories within each September status. Step 7 compares bills and payments across months. All use training customers only. |
| 3. Modeling | [Baseline models](notebooks/03_baseline_models.ipynb) · [Issue #2](https://github.com/zeropoint-team/Credit-default-prediction/issues/2) | Step 4 compares A and B on five shared validation folds. C and D will reuse those folds. |
| 4. Evaluation | [Issue #3](https://github.com/zeropoint-team/Credit-default-prediction/issues/3) | Compare C and D on the same customers for ranking, probability quality and calibration. |

### What the training data shows

Among 4,527 customers who paid on time in September (`X6 = -1`), next-month default rates differed by earlier repayment history.

| April–August history | Training customers | Next-month defaults | Observed rate |
| --- | ---: | ---: | ---: |
| No documented delay code | 3,760 | 513 | 13.64% |
| At least one documented delay code | 767 | 240 | 31.29% |

The gap is **17.65 percentage points**. Codes 1–9 identify documented delays. The first group can include undocumented codes −2 and 0, so it does not establish a perfect payment record. These customers share a September status but can differ in their bills, limits and payments. The gap motivates the C–D comparison. It does not measure a model improvement.

**Step 7 checks how much the monthly inputs overlap.** August and September bills had a Pearson correlation of **0.952**, yet 21,901 of 24,000 training customers had different bills in those months. Payments for the same pair of months had a correlation of **0.308**. We keep the original A–D inputs and use the same validation folds to test whether earlier history improves predictions.

### First validation results

Each of the 24,000 training customers received one out-of-fold probability from A and B. For each round, we fitted A's rate and B's scaler and logistic regression on 19,200 customers, then scored both predictors on the other 4,800. The table averages the five round scores.

| Predictor | Average precision ↑ | Brier score ↓ |
| --- | ---: | ---: |
| A · Fitting default rate | 0.2212083 | 0.1722752 |
| B · September bill (`X12`) | 0.2295268 | 0.1721946 |

B improved average precision in all five rounds, by 0.83 percentage points on average. Its mean squared probability error fell by only 0.000081 and increased in round 3. The [modeling notebook](notebooks/03_baseline_models.ipynb) shows the calibration plot and group sizes. The 6,000 test customers remain reserved for final evaluation.

### Reproduce the results

Run these commands from the repository root in an activated Python 3.14 environment. The first notebook downloads and verifies the UCI source.

```sh
python -m pip install -r requirements-eda.txt
jupyter-execute notebooks/01_data_audit.ipynb
jupyter-execute notebooks/02_exploratory_analysis.ipynb
jupyter-execute notebooks/03_baseline_models.ipynb
```

## 1. Define the prediction

**Project goal:** Estimate the probability that an existing credit card customer will have a default payment in the following month, using information available by the end of the current month.

**Intended use:** A research prototype showing how a credit risk analyst could prioritize a manual review of existing accounts.

| Item | Definition |
| --- | --- |
| Unit of prediction | One existing credit card customer |
| Scoring time | After September 2005, the last month of observed repayment history |
| Target | The dataset's next-month default label, `Y` in the UCI CSV. `1` means default payment and `0` means no default payment. |
| First model inputs | Credit limit, prior repayment status, bill amounts, and payment amounts. Customer ID and demographic fields are excluded from the first model. |
| Model output | An estimated probability from 0 to 1 |

The data contains 30,000 credit card customers from Taiwan. Repayment, billing, and payment history covers April through September 2005. The evaluation will measure performance on held-out customers from that cohort. Use with another bank’s customers would require separate validation data. [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) · [UCI CSV](https://archive.ics.uci.edu/static/public/350/data.csv)

## 2. Choose the inputs

The four experiments below use subsets of the same financial fields. Each amount is in New Taiwan dollars. All six months are in 2005.

| Month | Repayment status | Bill statement amount | Amount paid |
| --- | --- | --- | --- |
| September | X6 | X12 | X18 |
| August | X7 | X13 | X19 |
| July | X8 | X14 | X20 |
| June | X9 | X15 | X21 |
| May | X10 | X16 | X22 |
| April | X11 | X17 | X23 |

The nineteenth input is the credit limit (`X1`). Use an explicit list of input columns. Reserve `ID` for row tracking and split checks, and `Y` for the outcome. October repayment information would reveal the future. For this first experiment, reserve `X2`–`X5` (sex, education, marital status, age) for descriptive and subgroup analysis. [UCI variable definitions](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients)

## 3. Inspect the data

The initial CSV check found 30,000 rows, 30,000 unique customer IDs, and no blank cells. The target has 23,364 customers without a default payment and 6,636 with one, a default rate of 22.12%.

To reproduce only the [data audit notebook](notebooks/01_data_audit.ipynb), use the smaller set of dependencies in a Python 3.14 environment.

```sh
python -m pip install -r requirements-data.txt
jupyter-execute notebooks/01_data_audit.ipynb
```

The first run downloads the UCI CSV. The notebook checks the source fingerprint, verifies counts and repayment codes, and reproduces the split from seed 42. For modeling and evaluation, join the [frozen split](data/customer_split.csv) to the source CSV by `ID`, then select the [feature list](data/feature_sets.json) for each experiment. The final notebook cell shows this join for experiment C.

## 4. Experiments A–D

How much do five additional months of history help predict next-month default for an existing cardholder?

| Experiment | Predictor | Inputs from the UCI CSV |
| --- | --- | --- |
| A · Reference | Constant probability | Default rate among training customers |
| B · September bill | Logistic regression | September bill amount (`X12`) |
| C · September snapshot | Logistic regression | Credit limit (`X1`), September repayment status (`X6`), bill (`X12`) and payment (`X18`) |
| D · Six-month history | Logistic regression | Credit limit (`X1`) and the six monthly values for each of repayment status, bills and payments (`X6`–`X23`) |

**Compare C with D.** Both models see the same September information. D also sees April through August. B versus C measures the value of the other September inputs.

Use one reproducible, stratified 80/20 customer split. Use the same training folds for development, fit preprocessing within each fold, and freeze all choices before final evaluation. Score all four predictors on the same held-out customers. Report average precision (higher is better), Brier score (lower is better), and a calibration plot comparing predicted probabilities with observed default rates.

## Team milestones

| Owner | First GitHub issue | Handoff |
| --- | --- | --- |
| Project organizer · data | [Audit the UCI cohort and build the shared customer split](https://github.com/zeropoint-team/Credit-default-prediction/issues/1) | Reproducible split, data checks and named feature sets |
| Modeling teammate | [Train the four A–D baselines](https://github.com/zeropoint-team/Credit-default-prediction/issues/2) | Runnable pipelines and one probability per model per held-out customer |
| Evaluation teammate | [Measure the value of additional history](https://github.com/zeropoint-team/Credit-default-prediction/issues/3) | Comparison table, calibration plot and interpretation of C versus D |

## GitHub workflow

1. The repository owner invites both teammates under **Settings → Collaborators**. Each person claims one of the issues above.
2. Create one short-lived branch per issue, for example `data/customer-split`, `model/baselines`, or `evaluation/report`.
3. Open a draft pull request early. Include the issue number, how to run the work, and the result a reviewer should see. Keep downloaded data and local environments out of commits.
4. Have one teammate reproduce the result and check the handoff before merging to `main`. Data reviews modeling inputs, modeling reviews evaluation, and evaluation reviews the data split.
5. Finish when a teammate can reproduce the A–D comparison from a clean checkout and explain both the default ranking and the reliability of the probabilities.
