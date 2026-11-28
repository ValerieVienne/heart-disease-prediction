# ML Project Checklist: learned on the heart disease project

Oct 25, 2026 · @Valerie

A reusable checklist for any supervised ML project, built step by step on the heart disease risk model. Each step has the question to ask, why it matters, how to do it, and what we found in this project. Copy the checklist for a new project and fill in your own answers.

- Status: steps 1 to 9 are written; step 10 is filled in as we reach it.

## 1. Frame the problem

Write five lines before touching any data. They decide your metric, your threshold and who the tool is for.

- [ ] **Target:** what exactly is predicted, and how is the label built? Heart project: `num` (0 to 4) becomes 0 = no disease, 1 = disease. In this data, 1 to 4 means angiography showed significant artery narrowing, so the label is coronary artery disease, not every heart problem.
- [ ] **User and action:** who uses the prediction and what do they do with it? Heart project: decision support for clinic triage. Self-diagnosis does not fit, because features such as `ca` and `thal` need clinical tests.
- [ ] **Population:** who is in the data? Heart project: patients referred to cardiology clinics, so the disease rate is higher than in the general population and the model cannot be assumed to work for random people.
- [ ] **Cost of a missed case (false negative):** delayed treatment, possibly death.
- [ ] **Cost of a false alarm (false positive):** a checkup, time and worry, but the person is cleared.
- [ ] **Which error to avoid more, as a number:** a recall target (for example catch at least 95% of real cases, then report the specificity it costs) or a cost ratio (a miss is 10 times worse than a false alarm). Saying "a miss is worse" is not enough to set a threshold.
- [ ] **Headline metric:** chosen from the answers above. Accuracy treats both errors as equal, so it is not the headline here.

## 2. Understand the data

Spend 30 to 60 minutes on every new dataset. Most surprises (leakage, missing values hidden as zeros, a skewed population) show up here, not in the model.

| Check | Question | How | What it meant for the heart data |
| --- | --- | --- | --- |
| Data card | Who collected it, why, when, how was the target defined? | Read the source page; note licence and citation | UCI Heart Disease, CC BY 4.0. Four sites; Cleveland is the usual 303-row subset |
| Raw rows | Are types and ranges sensible? | `df.head()`, `df.info()`, `df.describe()` | Look for impossible values such as blood pressure of 0 |
| Missing values | How many, in which columns, and how are they coded? | `df.isna().sum()`; also check `?`, `-9`, `0` | Cholesterol = 0 is impossible, so it is a missing value in disguise: `(df["chol"] == 0).sum()` |
| Target share | What share is positive? What does a model that always guesses the bigger class score? | `df["disease"].value_counts(normalize=True)` | That share is the baseline accuracy; a real model must clearly beat it. If only 5% are positive, "always healthy" scores 95% |
| Numeric feature vs target | Do the two groups differ? | `df.groupby("disease")["age"].mean()`; `df.boxplot(column="age", by="disease")` then `plt.show()` | Expect older age and lower max heart rate (`thalach`) in the disease group |
| Category feature vs target | Which categories carry more disease? | `pd.crosstab(df["sex"], df["disease"], normalize="index")` | Many more men than women in the data, so check fairness later. Asymptomatic chest pain often has the highest disease share, because referral selects suspected cases |
| Leakage | Would I know this value at prediction time? | Read each column's definition; drop anything recorded after the diagnosis | Still to do in milestone 2 |
| Write it down | What surprised me? | Add to the README as you go | Open |

A box plot shows the middle half of the values as a box, the median as a line, outliers as dots. If the disease box sits clearly higher or lower than the healthy box, the feature carries information. When a pattern looks backwards, read the column definition before assuming an error.

### Findings on the heart data (Cleveland, 303 patients)

| Check | Result | Interpretation |
| --- | --- | --- |
| Target share | 54.1% healthy, 45.9% disease | Balanced classes. "Always healthy" scores 54.1% accuracy, so that is the baseline to beat |
| Age (mean) | 52.6 healthy, 56.6 disease | About 4 years older with disease. A weak signal alone, because the spread within each group is much larger |
| Sex (share with disease) | Female 25.8%, male 55.3% | Men have more than twice the rate. Few women in the data, and referral selection, so check fairness by sex later |
| Chest pain type `cp` (share with disease) | Type 1: 30%, type 2: 18%, type 3: 21%, type 4 (asymptomatic): 73% | Looks backwards. Referred patients without pain often had another abnormal test, so this is a selection effect, not a medical rule |
| Max heart rate `thalach` | Lower in the disease group | Max rate reached on a stress test. Lower with narrowed arteries, beta blockers, and age. An association and a tendency, not a cause or a rule. Check within age bands to separate age from disease |
| Cholesterol = 0 | 0 rows | No zeros disguised as missing values in `chol` |
| Missing values | `ca`: 4, `thal`: 2, all other columns 0 | About 2% of rows. Impute with the most frequent value, fitted on the training part only, inside a pipeline |

Lessons: write down what you expect before you look; a surprising result usually has a reason in the data definition or in how patients were selected; report associations as tendencies.

## 3. Split the data

The test set is touched once, at the very end, to report an honest number.

- [ ] **Train / validation / test:** Train is what the model learns from, validation is where you compare models and settings, test is the final check. Heart project: about 60/20/20 instead of thirds, because Cleveland has only 303 rows. A third is about 100 rows, and a test set that small makes the score swing by several points.
- [ ] **Stratify:** cut so each part keeps the same share of positives as the whole dataset. Without it, one part can end up with 60% sick patients and another with 35%. In scikit-learn: `train_test_split(..., stratify=y)`.
- [ ] **Cross-validation on the training part:** split the training data into 5 folds, train on 4, check on the 5th, and rotate. You get five scores, and their average is more reliable than one small validation set. The test set stays untouched.
- [ ] **Time-ordered data:** never split at random. Split by time (this matters in the PV forecast project).
- [ ] **Fit all preprocessing on the training part only** (scaling, imputing, resampling), then apply it to the others. Otherwise information leaks from test into training.
- [ ] **Justify your choice in one sentence** in the README.

### Heart project result

Stratified split with `train_test_split` twice (test 60 patients, then validation 60 of the remaining 243), `random_state=42`.

| Part | Patients | Share with disease |
| --- | --- | --- |
| Train | 183 | 45.9% |
| Validation | 60 | 45.0% |
| Test | 60 | 46.7% |
| Whole dataset | 303 | 45.9% |

Shares match within about one point, so stratification worked. They cannot match exactly because patients are whole units.

### Missing values and the imputer

- [ ] Look at the affected rows first. Heart project: 6 different patients, `ca` missing for 4 and `thal` for 2, split 4 healthy and 2 sick. That is ordinary chance (about 42% likely given a 54% healthy share), so no "was missing" flag.
- [ ] Fill with the most frequent value for category-like columns (`ca` = 0, `thal` = 3), not the mean.
- [ ] `fit` the imputer on the training part only; `transform` validation and test with the same learned values. Never `fit` on all data.
- [ ] Check afterwards that no gaps remain: `pd.DataFrame(X_train_filled).isna().sum().sum()` should print 0.
- [ ] Later, put the imputer and the model in one `Pipeline`, so cross-validation re-learns the fill values inside every fold.

**fit and transform in one line each:** `fit` learns from data and changes nothing; `transform` applies what was learned; `fit_transform` does both in one call on the same data. `transform` before `fit` raises a "not fitted" error.

README note: six patients (2%) had a missing `ca` or `thal`. They were replaced by the most frequent value of the training set. This slightly favours the common category and its effect was not tested.

### Own-it answers (Milestone 2)

- **Why does the test set stay untouched until the end?** It stands in for future patients. If the model or my choices ever use it, the final score is no longer an honest estimate. I look at it once and report that number.
- **What goes wrong if `num` stays in `X`?** `disease` is `num > 0`, so `num` is the target in another form. The model scores about 100% and learns nothing usable, since a new patient has no `num`. This is target leakage.
- **What does `stratify` do?** It keeps the share of positives the same in every part, which matters with only 303 rows.

## 4. Metrics glossary

Every prediction on sick or healthy people lands in one of four boxes, and every metric below comes from them.

|  | Model says sick | Model says healthy |
| --- | --- | --- |
| Actually sick | True positive (TP) | False negative (FN): missed case |
| Actually healthy | False positive (FP): false alarm | True negative (TN) |

| Term | Plain meaning | Formula | When to lead with it |
| --- | --- | --- | --- |
| Accuracy | Share of correct predictions | (TP + TN) / all | Only when classes are balanced and both errors cost the same |
| Recall (sensitivity) | Of all truly sick people, how many were caught? | TP / (TP + FN) | When a missed case is the worst error (heart project) |
| Specificity | Of all truly healthy people, how many were cleared? | TN / (TN + FP) | Paired with recall: it shows the false-alarm cost |
| Precision | Of everyone flagged, how many are really sick? | TP / (TP + FP) | When reviewing flagged cases is expensive (fraud project) |
| Threshold | The probability cut-off that turns a score such as 0.37 into sick or healthy | chosen by you | Lower it and recall rises, but false alarms rise too |
| Recall at fixed specificity | Fix one side of the trade-off, report the other | e.g. at 80% specificity, recall is 93% | A sentence a doctor can judge |
| ROC-AUC | Area under recall vs false-alarm rate across all thresholds; 0.5 is a coin flip, 1.0 perfect |  | How well the model ranks people, regardless of threshold |
| PR-AUC | Area under precision vs recall across all thresholds |  | Better than ROC-AUC when positives are rare |

Accuracy misleads for two separate reasons: errors may cost different amounts (heart project), or one class may be rare, so "always guess the common class" scores high (fraud project). Cleveland is roughly balanced, so for this project the first reason is the one that applies.

## 5. Baselines and the threshold

Baselines set the numbers every later model must beat. Compute them on the validation set; the test set stays closed.

- [ ] **Baseline A, the trivial model:** always predict the majority class. It shows what a model that learned nothing scores.
- [ ] **Baseline B, a simple model:** logistic regression in a `Pipeline` (impute, scale, model). Fit on the training part only.
- [ ] **Report the same metrics for both:** accuracy, recall, specificity, confusion matrix, ROC-AUC.
- [ ] **Write your guess before you run it,** then compare. The gap teaches you how far to trust your intuition.
- [ ] **Look at the threshold,** not only at the default 0.5 (below).

### Heart project results (validation set, 60 patients: 33 healthy, 27 sick)

| Metric | Always healthy | Logistic regression (threshold 0.5) |
| --- | --- | --- |
| Accuracy | 0.550 | 0.817 (49 of 60) |
| Recall | 0.0 | 0.778 (21 of 27) |
| Specificity | 1.0 | 0.848 (28 of 33) |
| ROC-AUC | 0.5 | 0.917 |
| Confusion matrix (true rows, predicted columns) | \[\[33, 0\], \[27, 0\]\] | \[\[28, 5\], \[6, 21\]\] |

**Interpretation.** The simple model learned something real: accuracy is 27 points above the baseline, far more than the roughly 6-point noise of a 60-patient set. Recall rose from 0 to 78%, but it still misses 6 of 27 sick patients (22%), which is too many for a tool built to avoid missed cases. ROC-AUC 0.917 means: pick one sick and one healthy patient at random, and 91.7% of the time the sick one gets the higher risk score. The model ranks well, so the default cut-off is what limits it.

**Reading a confusion matrix.** In scikit-learn, rows are the true class and columns the predicted class: `[[TN, FP], [FN, TP]]`. The row totals are the true class sizes (33 and 27) and never change between models, so use them to check a guess. Specificity = TN / (TN + FP); recall = TP / (TP + FN). Precision is undefined when a model flags nobody (0 / 0).

**Reading the trivial model.** Specificity 1.0 only means it never raises a false alarm, because it never flags anyone. One metric alone can look perfect for a useless model; always report recall and specificity together, next to the baseline.

### The code pattern

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_auc_score

logreg = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("scale",  StandardScaler()),
    ("model",  LogisticRegression(max_iter=1000)),
])
logreg.fit(X_train, y_train)                  # raw X_train: the pipeline imputes by itself
y_val_predict = logreg.predict(X_val)
y_val_proba   = logreg.predict_proba(X_val)[:, 1]

recall_score(y_val, y_val_predict)                  # sick caught
recall_score(y_val, y_val_predict, pos_label=0)     # specificity
roc_auc_score(y_val, y_val_proba)                   # needs probabilities, not 0/1
```

- `Pipeline` is the blueprint; `logreg` is the machine built from it. Call `fit` and `predict` on `logreg`, never on `Pipeline`.
- A pipeline ending in a model is `fit`, not `fit_transform`: the last step predicts instead of changing data.
- Scaling puts features on comparable sizes (age about 50, cholesterol about 250). Logistic regression is sensitive to size. Like the imputer, the scaler is fitted on training data only, which the pipeline guarantees.
- Pass the raw `X_train` to the pipeline, not the already-filled array, or the imputer runs twice.

### The threshold

A classifier first computes a probability; `predict` then applies a built-in rule, probability of at least 0.5 means sick. You can verify it: `((y_val_proba >= 0.5).astype(int) == y_val_predict).all()` prints `True`. The 0.5 is a convention and is only right when both errors cost the same. When a missed case is worse, choose your own threshold from `predict_proba`.

| Threshold | Sick caught (of 27) | Sick missed | Healthy flagged (of 33) | Recall | Specificity |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 21 | 6 | 5 | 0.778 | 0.848 |
| 0.4 | 22 | 5 | 6 | 0.815 | 0.818 |
| 0.3 | 26 | 1 | 10 | 0.963 | 0.697 |
| 0.2 | 26 | 1 | 14 | 0.963 | 0.576 |
| 0.1 | 27 | 0 | 19 | 1.000 | 0.424 |

**Interpretation.** Recall target set before looking: 95%. With 27 sick patients that allows at most one miss (26 of 27 is 96.3%; 25 of 27 is 92.6%). Threshold 0.3 meets it: 5 more sick patients caught than at 0.5, for 5 more false alarms. Threshold 0.2 has the same recall with 4 extra false alarms, so when recall ties, take the higher specificity. Threshold 0.1 catches everyone but flags more than half of the healthy patients, which stops being a useful filter.

**Cautions.**

- [ ] The jump between 0.4 and 0.3 is 4 patients out of 27, so it is fragile. Try values in between (0.35, 0.25).
- [ ] A threshold picked because it looks good on the validation set makes the validation numbers optimistic. The test set gives the honest value, once, at the end.
- [ ] Choose the final threshold once, on cross-validated predictions for the training data (183 patients, 84 sick), not on 60 patients.
- [ ] Report the threshold with its cost in plain words, for example: at threshold 0.3 about 30 in 100 healthy patients are flagged to miss about 4 in 100 sick ones.

### Own-it answers (Milestone 3)

- **Why does the trivial model have specificity 1.0?** It never flags anyone, so it has no false positives. A perfect value on one metric does not make a model useful.
- **Where is the 0.5 threshold in the code?** Inside `predict`. `predict_proba` gives the raw probability and leaves the choice to you.
- **Why not report accuracy alone?** It hides the unequal cost of the two errors and can reward a model that never finds a sick patient.

## 6. Stronger models, cross-validation and the real threshold

Compare models on cross-validated training data, not on one small validation set. Pick the simplest model that is not clearly beaten, then choose the threshold on out-of-fold predictions.

- [ ] **Write your prediction first** (a ranking of the models and one reason), then run.
- [ ] **Use one fixed `StratifiedKFold`** (same seed) for every model, so the models are scored on identical folds.
- [ ] **Score with a threshold-free metric** (ROC-AUC) when comparing models; deal with the threshold afterwards.
- [ ] **Report mean and standard deviation,** never the mean alone.
- [ ] **Try a cautious and a default version** of each flexible model.
- [ ] **If models tie, keep the simpler one.**
- [ ] **Choose the threshold on out-of-fold predictions** for all training patients, not on the small validation set.

### Hyperparameters in plain words

Parameters are learned from data (the weights of a logistic regression). Hyperparameters are settings you choose before training. A cautious setup makes it hard for the model to fit noise (regularisation).

| Setting | Meaning | Cautious choice for small data |
| --- | --- | --- |
| `n_estimators` | Number of trees | Forest: more is safe. Boosting: balance with learning rate |
| `max_depth` | Questions in a row per tree; deep trees can memorise single patients | 3 to 4 |
| `learning_rate` | Step size of each boosting tree | 0.05 with about 200 trees (defaults are 0.3 and depth 6, built for large data) |
| `min_samples_leaf` | Minimum patients in each final group of a tree | 3 or more |
| `random_state` | Seed for the random choices | Fixed, for repeatability; not a quality setting |

How to choose: start from sensible defaults or rules of thumb, compare a handful of variants with cross-validation on the training set (never the test set), and stop early. With 183 rows, a large search only finds the combination that is lucky.

### Heart project results (5-fold cross-validated ROC-AUC, 183 training patients)

| Model | Mean | Std |
| --- | --- | --- |
| Logistic regression | 0.886 | 0.036 |
| Random forest (cautious) | 0.880 | 0.026 |
| Random forest | 0.875 | 0.027 |
| XGBoost (cautious) | 0.869 | 0.036 |
| XGBoost (default) | 0.858 | 0.030 |

**Interpretation.** Best and worst differ by 0.028, less than one standard deviation, so all five are effectively tied. The cautious version beat its default in both families (+0.005 and +0.011), a consistent direction but within the noise. The earlier validation AUC (0.917) was higher than the cross-validated 0.886 because 60 patients is a lucky or unlucky draw. Decision: keep logistic regression, the simplest and most explainable. Prediction made beforehand: logistic regression, then forest, then XGBoost; the order was right, the levels were 0.02 to 0.03 lower than guessed.

README text: five models were compared with 5-fold cross-validation on 183 training patients. Cross-validated ROC-AUC ranged from 0.858 to 0.886 with standard deviations of 0.026 to 0.036, so the differences were not significant. Limiting model complexity helped slightly for both tree-based families. Logistic regression was kept as the simplest and most interpretable model.

### Threshold on out-of-fold predictions

`cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")` gives every training patient a probability from a model that never saw that patient. With 84 sick patients instead of 27, the estimate is about three times steadier. A tied pair of models can also be compared fold by fold, since the folds are identical.

| Threshold | Sick caught (of 84) | Missed | Healthy flagged (of 99) | Recall | Specificity | Flagged in total |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 63 | 21 | 14 | 75.0% | 85.9% | 77 (42%) |
| 0.40 | 67 | 17 | 20 | 79.8% | 79.8% | 87 (48%) |
| 0.35 | 68 | 16 | 23 | 81.0% | 76.8% | 91 (50%) |
| 0.30 | 71 | 13 | 29 | 84.5% | 70.7% | 100 (55%) |
| 0.25 | 73 | 11 | 34 | 86.9% | 65.7% | 107 (58%) |
| 0.20 | 74 | 10 | 40 | 88.1% | 59.6% | 114 (62%) |
| 0.10 | 79 | 5 | 62 | 94.0% | 37.4% | 141 (77%) |
| 0.05 | 82 | 2 | 76 | 97.6% | 23.2% | 158 (86%) |

**Interpretation.**

- On validation, threshold 0.3 looked like 96.3% recall; on the larger out-of-fold set it is 84.5%. The validation figure came from 27 sick patients and was optimistic. A threshold picked on a small set always looks better than it is.
- The 95% recall target falls between thresholds 0.10 and 0.05, where 77 to 86% of all patients are flagged. At 0.10 precision is 79 / 141 = 56%, only 10 points above the 46% base rate, so the filter barely filters.
- From 0.30 to 0.10, 8 more sick patients are caught for 33 more false alarms: about 4 healthy patients per extra sick one. From 0.50 to 0.30 the price is about 2 to 1.
- Cause: ROC-AUC near 0.89 means the model ranks well but not perfectly; some sick patients get low scores. This is a limit of the 13 features and 303 patients, not a threshold mistake.

**Decision (revising the target after seeing evidence):** report the whole trade-off and use risk tiers instead of one threshold. State in the README that the 95% target was revised and why.

| Tier | Probability | Meaning |
| --- | --- | --- |
| Low | below 0.10 | About 6% of sick patients fall here (5 of 84) |
| Medium | 0.10 to 0.30 | Grey zone: recommend a check-up |
| High | above 0.30 | Priority for specialist assessment |

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import roc_curve
import numpy as np

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"mean: {scores.mean():.3f}  std: {scores.std():.3f}")

proba_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
fpr, tpr, thresholds = roc_curve(y_train, proba_cv)
i = np.argmax(tpr >= 0.95)          # first threshold reaching 95% recall
print(thresholds[i], tpr[i], 1 - fpr[i])
```

### Own-it answers (Milestone 4)

- **Why compare on cross-validation and not on one validation set?** One 60-patient set moves by several points with a single patient; five folds over 183 patients give a mean and a spread.
- **Is the best-scoring model the best model?** Only if its lead is larger than the standard deviation. Otherwise it is a tie and the simpler model wins.
- **Why can a threshold chosen on a small set mislead?** It is chosen because it looks good there, so the numbers are optimistic. Choose it on out-of-fold predictions and check once on the test set.

## 7. Risk tiers and calibration

A probability is only useful if it means what it says: of the patients given about 30%, roughly 30% should be sick. Check this on out-of-fold predictions, group by group.

- [ ] **Sort patients into tiers** with `pd.cut(proba_cv, bins=[0, 0.10, 0.30, 1], labels=[...], include_lowest=True)`. The right edge of each range is included.
- [ ] **Count per tier** with `groupby(...).agg(patients="count", sick="sum", share_sick="mean")`. The mean of a 0/1 column is the share of 1s.
- [ ] **Sanity-check the totals:** patients must add up to the training size (183) and sick to 84; a missing patient fell outside the bins.
- [ ] **Compare predicted and actual per tier:** add the average predicted probability and put it next to `share_sick`.
- [ ] **Note the direction of every gap.** Actual above predicted means risk is underestimated, the dangerous direction for a screening tool.
- [ ] **Judge gaps against group size.** With about 40 patients per tier, a few points are noise.
- [ ] **Do error analysis** on the sick patients in the lowest tier: what do they have in common?

### Heart project results (out-of-fold, 183 training patients)

| Tier | Probability | Patients | Sick | Share sick | Mean predicted |
| --- | --- | --- | --- | --- | --- |
| Low | up to 0.10 | 42 | 5 | 11.9% | 4.3% |
| Medium | 0.10 to 0.30 | 41 | 8 | 19.5% | 17.5% |
| High | above 0.30 | 100 | 71 | 71.0% | 74.1% |

**Two different percentages.** Share sick in a tier answers: of the patients with this score, how many are sick? (low: 5 of 42 = 11.9%). The share of all sick patients falling in a tier answers: how many sick patients does this tier let slip through? (low: 5 of 84 = 6.0%). Check the denominator every time you quote one.

**Interpretation.**

- The share of sick patients rises from low to high, so the tiers carry information.
- Low (5 of 42) and medium (8 of 41) are not statistically distinguishable: the true rate could be roughly 5 to 25% in one and 10 to 35% in the other. The real split is between high (71%) and everyone below 0.30 (13 of 83, 15.7%). Two tiers are better supported than three. The differences come from sampling noise in small groups, not from data errors.
- Calibration is good for medium (+2.0 points) and high (the model slightly overestimates, the safer direction). The low tier is underestimated: 4.3% predicted against 11.9% observed. About 1.8 sick patients were expected there and 5 occurred, which would happen by chance about 4% of the time. Suggestive, but one of three groups examined after the fact, so not confirmed.
- Consistency check: 71 sick patients in the high tier out of 84 is the 84.5% recall at threshold 0.30, and 5 sick in the low tier matches the 5 missed at threshold 0.10.

**What to do:** quote observed frequencies per tier rather than raw model probabilities for low-risk patients; do not add a recalibration step with only 183 patients, since it adds its own noise.

README wording: of the patients scoring below 0.30, about 16% were sick, against 71% above 0.30. The finer 0.10 split is not statistically distinguishable at this sample size. "Low risk" does not mean "healthy": even in the lowest tier about 1 patient in 8 was sick, still roughly four times lower than the 46% base rate.

```python
summary = pd.DataFrame({"tier": tiers, "sick": y_train.values, "proba": proba_cv})
table = summary.groupby("tier", observed=True).agg(
    patients=("sick", "count"),
    mean_predicted=("proba", "mean"),
    share_sick=("sick", "mean"),
)
print(table)
```

### Error analysis: the sick patients the model rates as low risk

Study the cases the model gets most wrong. It shows what the model cannot see and where to improve it, and it is where interpretation skills grow.

- [ ] **Select the cases with a True/False mask:** `mask = (summary["tier"] == "low") & (summary["sick"] == 1)`. A condition must name a column (`summary["tier"] == "low"`); `"tier" == "low"` compares two words and is always False. Combine conditions with `&` and brackets. Check `mask.sum()` equals the expected count (5).
- [ ] **Get their features from the feature table.** `summary` holds only tier, sick and probability, and its row numbers (0 to 182) differ from the patient numbers in `X_train`. Use the mask as plain True/False values, which follow position: `X_train[mask.values]`. Both tables are in the same order because `proba_cv` and `y_train` come from `X_train`.
- [ ] **Compare with reference groups,** not alone: all sick patients (`X_train[y_train.values == 1]`), and healthy patients if useful.
- [ ] **Numbers and binary columns: compare means. Code columns (`cp`, `thal`, `slope`, `restecg`): compare `value_counts()`.** The mean of a code (for example `thal` 5.88) is meaningless.
- [ ] **Describe, do not prove.** With 5 patients write "suggests", not "shows".
- [ ] **Turn leads into later checks** (fairness by sex, a better encoding of codes).

**Heart project findings** (5 sick patients with out-of-fold probability between 0.035 and 0.092):

| Feature | Missed (5) | All sick (84) | Healthy (99) | Closer to |
| --- | --- | --- | --- | --- |
| `exang` (share with angina during exercise) | 0% (0 of 5) | 50% | 16% | healthy (lower than healthy) |
| `oldpeak` (ST depression, mean) | 0.00 | 1.56 | 0.62 | healthy (lower than healthy) |
| `thal` = 3 (normal stress test) | 100% (5 of 5) | 26% | 78% | healthy |
| `ca` (vessels coloured, mean) | 0.20 | 1.01 | 0.21 | healthy |
| `thalach` (max heart rate, mean) | 156.2 | 140.2 | 156.9 | healthy |
| `slope` = 1 (share) | 80% (4 of 5) | 24% | 66% | healthy |
| Women (share) | 60% (3 of 5) | 19% | 47% | healthy (more women than either group) |
| `cp` = 4 (asymptomatic, share) | 40% (2 of 5) | 70% | 24% | in between |
| Age (mean) | 56.8 | 56.7 | 52.8 | sick |
| `trestbps` (resting blood pressure, mean) | 137.2 | 133.5 | 128.7 | sick (above both) |
| `restecg` = 2 (share) | 80% (4 of 5) | 55% | 41% | sick (above both) |
| `chol` (cholesterol, mean) | 277.4 | 255.7 | 245.0 | above both |

**Interpretation.**

- On the test results the model relies on (\`thal\`, \`thalach\`, \`ca\`, \`exang\`, \`oldpeak\`, \`slope\`) these five patients are almost indistinguishable from the healthy group, and on \`oldpeak\` and \`exang\` they are even lower than the healthy average. They are not simple wrong predictions: the information that would identify them is not in the 13 features. This is consistent with a ROC-AUC near 0.89 rather than 1, and with the finding that no threshold reaches 95% recall without flagging most healthy patients.
- A logistic regression adds a weighted contribution per feature; when `thal`, `exang`, `oldpeak`, `ca` and `slope` all point to healthy, their negative contributions outweigh risk signals such as chest pain type 4 (two of the five), and the sum falls to 3 to 9%.
- Age, resting blood pressure, cholesterol and resting ECG code 2 look more like the sick group (or above both), but they are weaker signals than the stress-test results, cholesterol varies widely (236 to 330), and n = 5, so nothing can be concluded from them.

**Leads, not findings:**

- Three of five missed patients are women against 19% of sick patients. Test it in the fairness step: recall separately for women and men. The model learned mostly from men (81% of the sick patients).
- Logistic regression treats `thal`, `cp`, `slope` and `restecg` as ordinary numbers (as if 7 were more than 6). One-hot encoding gives each category its own on/off column. Test it with the same cross-validation and list it under ideas for improvement in the README.

```python
mask = (summary["tier"] == "low") & (summary["sick"] == 1)
missed = X_train[mask.values]
sick_all = X_train[y_train.values == 1]
print(missed)
print(summary[mask])
print("missed:", missed.mean(), "all sick:", sick_all.mean())
for col in ["thal", "cp", "exang"]:
    print(col, missed[col].value_counts().to_dict(),
          sick_all[col].value_counts(normalize=True).round(2).to_dict())
```

### Performance by subgroup (sex), first pass

An overall score can hide a group the model serves badly. Always split the metrics by any group you have reason to worry about, and always print the group size next to the metric.

- [ ] **Hypothesis first,** from the data and from domain knowledge. Here: women are under-represented (32% of patients, about 25 sick women of 139 sick), and heart disease can present differently in women, so the model may serve them worse.
- [ ] **Use out-of-fold predictions and one fixed threshold** (here 0.30), computed per group: `in_group = (sex_train == code)`, then `recall_score(y_train[in_group], pred[in_group])`, and the same with `pos_label=0` for specificity.
- [ ] **Print patients, sick patients, recall and specificity per group,** and check that the groups add up to the whole (63 + 120 = 183).
- [ ] **Judge the gap against the group size:** a confidence interval or a simple test (Fisher's exact test on caught/missed counts). With 16 sick women, one patient moves recall by about 6 points.
- [ ] **Do not evaluate small groups on the test set;** the test set holds only about 5 sick women.

**Heart project results (cross-validated, threshold 0.30):**

| Group | Patients | Sick | Caught | Missed | Recall (95% interval) | Healthy | False alarms | Specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Women | 63 | 16 | 11 | 5 | 68.8% (44% to 86%) | 47 | 9 | 80.9% |
| Men | 120 | 68 | 60 | 8 | 88.2% (79% to 94%) | 52 | 20 | 61.5% |
| Total | 183 | 84 | 71 | 13 | 84.5% | 99 | 29 | 70.7% |

**Interpretation.**

- Recall is 19 points lower for women, but the evidence is weak: the intervals overlap and Fisher's exact test gives p about 0.12 (a gap this large would appear by chance about once in eight). Specificity is higher for women (80.9% against 61.5%, p about 0.05).
- Likely mechanism: 57% of the men are sick against 25% of the women, so the model learned that male sex raises risk. With one threshold for everyone, 67% of men are flagged against 32% of women. That helps recall for men and costs them specificity; for women it is the reverse. A single threshold is therefore not neutral across groups.
- Consistent with the error analysis: three of the five sick patients in the lowest tier were women (60% against 19% of sick patients).
- Two things are separate: representation (how many women are in the data, a measurable fact) and why women have a lower disease share (26% against 55%: real prevalence, referral patterns, or both; the data cannot tell).

**Next hypothesis to test (from the user):** the importance of the features may differ between women and men, since heart attack symptoms in women are often atypical and under-recognised. Test it by comparing feature distributions and model weights per sex, and by fitting a model per sex with cross-validation, keeping in mind that 16 sick women allow only descriptive conclusions.

README wording: at threshold 0.30, cross-validated recall was 69% for women (11 of 16 sick) and 88% for men (60 of 68 sick). The difference is not statistically significant (p about 0.12) because the dataset contains only about 25 sick women, but it is consistent with women being under-represented in the data. Specificity was 81% for women and 62% for men. Results should not be assumed to hold equally for both sexes. Limitations and ideas: more data on women, per-sex reporting in any deployment, and testing a sex-aware model; a separate threshold per group is a debated choice and could not be set reliably with 16 sick women.

```python
sex_train = X_train["sex"].values            # 0 = woman, 1 = man
pred = (proba_cv >= 0.30).astype(int)

for code, label in [(0, "women"), (1, "men")]:
    in_group = (sex_train == code)
    n_patients = int(in_group.sum())
    n_sick = int(y_train[in_group].sum())
    recall_g = recall_score(y_train[in_group], pred[in_group])
    specificity_g = recall_score(y_train[in_group], pred[in_group], pos_label=0)
    print(label, "patients:", n_patients, "sick:", n_sick,
          "recall:", round(recall_g, 3), "specificity:", round(specificity_g, 3))
```

### Per-sex feature analysis: testing the hypothesis

- [ ] **Compare weights only in the same unit.** If each group is scaled with its own spread, the weights are not directly comparable. Use one shared scaling.
- [ ] **Put an interval on the difference between groups,** not only a number in each group. Two weights that look different, even with opposite signs, can be compatible with no difference.
- [ ] **Count events per weight** in the smaller group. With very few, individual weights are unreliable.
- [ ] **Count your comparisons.** Among many 95% intervals, one can exclude zero by chance.
- [ ] **Check that the data can answer the question:** are the outcome and the symptoms in the hypothesis really recorded?

**Heart project results** (183 training patients; bootstrap with 2000 resamples within each group):

| Question | Result | Reading |
| --- | --- | --- |
| Do the 12 weights differ? (shared scaling) | All 12 intervals for women minus men include zero | No reliable difference; too little data to rule one out |
| Women's own model | 12 weights, 16 sick patients (about 1.3 per weight; rough guide 10 or more) | Do not interpret single weights |
| Resting blood pressure, sick minus healthy | Women +16.9 mmHg, men +0.5; difference 16.4 (3.7 to 28.6) | The only numeric gap that excludes zero, among 18 comparisons, not adjusted for age: a lead |
| Maximum heart rate, sick minus healthy | Women -7.5, men -21.7; difference 14.2 (-0.9 to 28.4) | Possibly smaller gap in women, not established |
| Sick with chest pain type 4 | Women 13 of 16, men 46 of 68 | Counts only, suggests |
| Sick with exercise-induced angina | Women 6 of 16, men 36 of 68 | Counts only, suggests |
| Sick with a normal `thal` result | Women 7 of 16, men 15 of 68 | Counts only, suggests |
| Ranking by the shared model (AUC) | Women 0.848 (0.719 to 0.948), men 0.848 (0.775 to 0.915) | Similar, with wide uncertainty for women |
| One model per sex, without `sex` (AUC) | Women 0.839 ± 0.047, men 0.837 ± 0.087 | No clear gain; only roughly comparable with the line above |

**Interpretation.** The data cannot tell whether the features matter differently for women and men. The hypothesis stays open. The recall gap at threshold 0.30 comes with similar ranking in both groups and lower scores for women overall. The idea about atypical heart attack symptoms cannot be tested here: the label is artery narrowing on angiography, not heart attacks, symptoms are limited to `cp` and `exang`, and all patients were referred for testing.

README wording: we compared features and model weights for women and men. With only 16 sick women in the training data, we found no reliable difference in the weights, and we could not rule one out. Some descriptive patterns, such as higher resting blood pressure in sick women, are leads to test on more data.

### Performance by subgroup (age)

- [ ] **Fix the groups and write the prediction before looking at performance.** Cut-offs chosen after seeing results can create or hide a gap.

**Heart project results** (out-of-fold, 183 training patients, threshold 0.30). Prediction: the youngest group has the lowest recall and the highest specificity.

| Age | Patients / sick | Recall (95% interval) | Specificity (95% interval) | AUC | Flagged / share sick / mean predicted |
| --- | --- | --- | --- | --- | --- |
| Under 50 | 51 / 15 | 80.0% (55% to 93%) | 77.8% (62% to 88%) | 0.861 | 39.2% / 29.4% / 28.8% |
| 50 to 59 | 75 / 36 | 83.3% (68% to 92%) | 69.2% (54% to 81%) | 0.863 | 56.0% / 48.0% / 47.6% |
| 60 and over | 57 / 33 | 87.9% (73% to 95%) | 62.5% (43% to 79%) | 0.859 | 66.7% / 57.9% / 57.5% |

**Interpretation.** The point estimates follow the prediction, but no difference is established: the intervals overlap widely and all pairwise Fisher tests give p = 0.248 or higher. This does not show equal performance, since the youngest group has only 15 sick patients. Ranking is similar, and average predictions match the share sick in each group. Calibration within tiers per age group, other cut-offs and age combined with sex were not checked. No age-specific threshold.

README wording: we compared three age groups. Cross-validated recall at 0.30 ranged from 80% (under 50) to 88% (60 and over) and specificity from 78% to 63%. The groups are small and the differences are not established.

### Own-it answers (Milestone 5)

- **What does calibrated mean?** Predicted probabilities match observed frequencies: among patients given about 30%, about 30% are sick.
- **Why does a risk score need it?** Tiers and messages to patients quote the number; a systematic gap misleads, most dangerously when risk is underestimated.
- **Absolute or relative gap?** Name which one you mean. In the lowest tier a small absolute gap can be a large relative one.

## 8. Explainability

An explanation shows how the model calculates its score, not what causes the disease. Check whether it is stable and makes sense before you quote it.

- [ ] **Look at the whole model and at single cases:** weights or SHAP values for all patients, then a plot for one patient, ideally a wrong prediction.
- [ ] **Know the unit.** After scaling, an odds ratio is per standard deviation, not per real unit. For a yes/no column such as `sex`, convert it before you quote it.
- [ ] **Do not count the same evidence twice.** For a linear model, this SHAP value is the weight times the distance from the average, so it agrees with the weights by construction.
- [ ] **Check stability** with a bootstrap interval for each weight. If the interval includes zero, do not interpret the sign.
- [ ] **Compare each weight with the feature used alone.** A changed sign often means that correlated features share the signal.
- [ ] **Check how categories are coded.** A single weight assumes that each step in the code number has the same effect.
- [ ] **Check which model a single-case plot explains.** A final model trained on that patient gives a different probability from the out-of-fold one.
- [ ] **Ask whether it makes medical sense,** and whether each strong feature is available at prediction time. Ask a domain expert to review.

### Heart project results (logistic regression, 183 training patients)

| Feature | Weight (95% bootstrap interval) | Feature used alone | Does it make sense? |
| --- | --- | --- | --- |
| `ca` | 1.27 (0.73 to 2.02) | 1.16 | Plausible: more vessels coloured, higher risk. Needs a clinical imaging test |
| `sex` | 0.83 (0.37 to 1.52) | 0.62 | Men higher: plausible direction. The size may reflect referral |
| `slope` | 0.60 (0.06 to 1.23) | 0.87 | Plausible: flat or downsloping ST segment, higher risk |
| `thal` | 0.54 (0.15 to 1.15) | 1.11 | Plausible: a defect, higher risk |
| `cp` | 0.51 (0.11 to 1.13) | 0.78 | No symptoms (type 4) highest: looks backwards, probably referral selection |
| `chol` | 0.41 (-0.00 to 1.09) | 0.20 | Expected direction, borderline |
| `age` | -0.12 (-0.58 to 0.40) | 0.43 | Sign flips when combined with other features: do not interpret |
| `fbs` | -0.22 (-0.66 to 0.21) | 0.10 | Weak alone, interval includes zero: do not interpret |

The intervals for `thalach` (-0.26), `trestbps` (0.31), `exang` (0.19), `restecg` (0.12) and `oldpeak` (0.10) also include zero. All except `restecg` point the expected way; `restecg` was not judged, because it is a category code.

**Interpretation.**

- The model relies mostly on `ca`, `sex`, `slope`, `thal` and `cp`. For four of them the direction is plausible; chest pain type probably reflects how patients were referred.
- In real units, the odds are about 5.8 times higher for a man than for a woman, and about 4.5 times higher per extra vessel, with other features equal. The 2.30 and 3.54 printed earlier are per standard deviation.
- Category codes distort the model: `cp` type 1 gets the lowest contribution although 38% of those patients were sick, more than type 2 (21%) or 3 (24%). `slope` code 2 to 3 adds as much as 1 to 2, while the sick share goes from 24% to 65% to 70% (only 10 patients in code 3).
- Missed patient (row 44, a woman aged 61): being a woman, `ca` = 0, `slope` = 1 and a normal `thal` outweigh high cholesterol (330) and chest pain type 4. The final model gives her 7.7%; out-of-fold it was 3.5%. One patient cannot show how the model treats women in general.

**Limits:** small sample, weights shrunk by regularisation, approximate bootstrap intervals, correlated features, and no clinician review of the plausibility judgements.

README wording: the model relied mostly on the number of vessels coloured, sex, two stress-test results and chest pain type. Most directions were plausible, but chest pain type probably reflects referral selection. Small weights, including unexpected negative ones for age and fasting blood sugar, were too uncertain to interpret. These explanations describe the model, not the causes of disease.

## 9. Robustness

A good score assumes that every input arrives as it did in training. Ask what happens when it does not.

- [ ] **Find what the model depends on:** shuffle one input at a time (permutation importance).
- [ ] **Remove inputs at prediction time,** one at a time and in realistic groups. Check what value fills the gap.
- [ ] **Report recall and specificity at your threshold,** not only AUC. AUC measures ranking and can barely move while scores shift across the threshold.
- [ ] **Compare filling the gap with retraining** without the input.
- [ ] **Check small gains over repeated splits** before changing the model.
- [ ] **Put an interval on results from small sets,** and do not remove a feature because a score rose slightly.
- [ ] **Decide what the tool does with a missing input:** fill it, use another model, or show no score.

### Heart project results

**Permutation importance** (validation, 60 patients, AUC drop): `ca` 0.097, `cp` 0.035, `thal` 0.034, `sex` 0.031, all others 0.011 or less. Validation intervals for blanking one input are wide (`ca` -0.074 to +0.043).

**Input missing at prediction time** (all 183 training patients, out-of-fold, threshold 0.30, model not retrained):

| Inputs | AUC | Recall | Specificity | Sick missed (of 84) |
| --- | --- | --- | --- | --- |
| All | 0.868 | 84.5% | 70.7% | 13 |
| `ca` missing | 0.825 | 73.8% | 79.8% | 22 |
| `thal` missing | 0.853 | 78.6% | 75.8% | 18 |
| Both missing | 0.801 | 58.3% | 84.8% | 35 |
| Retrained without both | 0.819 | 79.8% | 61.6% | 17 |

**One-hot encoding:** over 100 repeated folds the AUC changed by +0.009 on average (standard deviation 0.017; better in 73, worse in 24). The folds reuse the same patients, so this is not independent evidence.

**Interpretation.**

- The gap filler uses the most common training value: `ca` = 0 and `thal` = 3. Both look reassuring, so a patient without these tests gets a lower score. With both missing, 35 sick patients are missed instead of 13. This is the dangerous direction, and the pipeline gives no warning.
- A model trained without the two tests does much better than filling both gaps (17 missed), but it flags more healthy patients and ranks worse than the full model with all inputs. It would need its own threshold and tier checks.
- Without the stress test as well, AUC is 0.797. Recall at 0.30 is 89.3% only because specificity falls to 47.5%.
- One-hot encoding gives a small gain compared with the variation between folds. The plain model is kept for now.
- The test removes an input for every patient. It says little about occasional gaps like the 6 in the original data.

**Decision (for now):** if `ca` or `thal` is missing, show no score and name the missing result. A reduced model is left for later, because it would need its own validation.

README wording: the model depends strongly on `ca` and `thal`. When both were missing and filled automatically, cross-validated recall at 0.30 fell from 85% to 58%. The full model should not be used without these results. A model trained without them reached 80% recall at 62% specificity.

## Before the final test: refit on training and validation data

- [ ] **Decide whether to refit** the final model on training and validation data together. It is common, especially with small data.
- [ ] **Write down the threshold rule before running anything** on the combined data, including what happens if no allowed threshold meets it, and what you already know.
- [ ] **Record the reference values before scoring the test set.**

**Heart project:** rule fixed first (keep 0.30 if cross-validated recall is at least 80%, else 0.25, then 0.20). On 243 patients, recall at 0.30 was 86.5% (96 of 111) and specificity 72.0% (95 of 132), so 0.30 was kept. ROC-AUC 0.876 (mean of folds), 0.885 (pooled). Tiers: 6 of 61, 9 of 49 and 96 of 133 sick. These may be optimistic and are not test results. The 80% minimum is a project choice.

## The final test: running and reading it

- [ ] **Dry run the evaluation code** on data with known results before touching the test set.
- [ ] **Run the committed plan,** save the first output, and record any deviation.
- [ ] **Compare with the reference values fixed beforehand,** in both directions. A better-than-expected result is also a difference.
- [ ] **Do not headline a perfect score.** Give the counts and the interval.
- [ ] **Change nothing because of the result.** The test set is now used.

**Heart project result** (56 of 60 test patients scored; 4 without `ca` or `thal`; threshold 0.30): recall 28 of 28 (95% 87.9% to 100%), specificity 17 of 28 = 60.7% (42.4% to 76.4%), ROC-AUC 0.944 (0.871 to 0.994). Tiers: 0 of 9 (low), 0 of 8 (medium), 28 of 39 (high) sick.

**Interpretation.** Recall was higher than in development: 86.5% lies below the test interval. The test cannot say why. Specificity (72.0% in development), AUC and tier shares are compatible, which does not show they are equal. No sick patient was missed here, but this does not mean the model misses nobody. 11 of 28 healthy patients were flagged. The test set was not completely unseen, the groups are small, and this is not external or clinical validation.

## 10. Still to write

Each item gets its questions, answers and interpretations from the heart project once we have done it.

- [ ] **5. Baselines:** done, see section 5 above.
- [ ] **6. Stronger models:** done, see section 6 above.
- [ ] **7. Calibration:** done, see section 7 above.
- [ ] **8. Explainability:** done, see section 8 above.
- [ ] **9. Robustness:** done, see section 9 above.
- [ ] **10. Delivery:** done (README, model card, local app). For an app: apply the input rules before the model, keep the limits visible beside the results, test that the app's model matches the analysis, and look at every screen, because passing tests did not reveal broken chart layouts here.
