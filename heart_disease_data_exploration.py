# pip install ucimlrepo pandas matplotlib
from ucimlrepo import fetch_ucirepo
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

heart = fetch_ucirepo(id=45)          # the UCI Heart Disease dataset
df = heart.data.features.copy()       # the patient measurements
df["num"] = heart.data.targets["num"] # the original 0-4 label
df["disease"] = (df["num"] > 0).astype(int)   # your 2-class target: 0 = healthy, 1 = disease

print(df["disease"].value_counts())                 # counts
print(df["disease"].value_counts(normalize=True))   # shares (0.55 = 55%)
#print(df.head())
#print(df.info(), df.describe())

# average of each group
print(df.groupby("disease")["age"].mean())


# a picture: one box per group
df.boxplot(column="age", by="disease")

# for each category, what share has disease?
print(pd.crosstab(df["sex"], df["disease"], normalize="index"))
print(pd.crosstab(df["cp"], df["disease"], normalize="index"))

print(df.groupby("disease")["thalach"].mean())

df.boxplot(column="thalach", by="disease")

print((df["chol"] == 0).sum())
print(df.isna().sum())
print(df.describe()["thalach"])
print(df.describe()["trestbps"])
print(df.describe()["oldpeak"])

missing_rows = df[df[["ca", "thal"]].isna().any(axis=1)]
print(missing_rows[["age", "sex", "cp", "ca", "thal", "disease"]])
print(missing_rows["disease"].value_counts())
print(df["ca"].value_counts(dropna=False))
print(df["thal"].value_counts(dropna=False))
plt.show()



# 1. Features and target
X = df.drop(columns=["disease","num"])      # drop the two columns that hold the answer
y = df["disease"]

# 2. Cut off the test set (20% of all patients)
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y,
    test_size=60,
    stratify=y,
    random_state=42,
)

# 3. Cut the rest into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest,
    test_size=60,        # which fraction of the rest gives 20% of the original?
    stratify=y_rest,
    random_state=42,
)

# 4. Check the result
for name, part in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(name, len(part), part.mean())


imputer = SimpleImputer(strategy="most_frequent")
X_train_filled = imputer.fit_transform(X_train)
X_val_filled   = imputer.transform(X_val)
X_test_filled  = imputer.transform(X_test)

print(imputer.statistics_)
print(pd.DataFrame(X_train_filled).isna().sum().sum())   # should print 0

rows_with_gaps = X_val[X_val.isna().any(axis=1)]
print(rows_with_gaps)                      # may be empty: val might have no gaps
print(X_val.isna().sum().sum())            # how many gaps are in val
print(pd.DataFrame(X_val_filled).isna().sum().sum())   # should print 0

print(X_train.isna().sum().sum(), X_val.isna().sum().sum(), X_test.isna().sum().sum())

X_leak = X_train.copy()
X_leak["num"] = df.loc[X_train.index, "num"]
m = LogisticRegression(max_iter=1000).fit(X_leak.fillna(0), y_train)
print(m.score(X_leak.fillna(0), y_train))

#dummy_result=np.zeros(len(y_val))
#print(dummy_result.score(X_val_filled,dummy_result))


pred = np.zeros(len(y_val))      # the "always healthy" predictions

accuracy_dummy=accuracy_score(y_val, pred)
recall_dummy=recall_score(y_val, pred)                    # sick patients caught
specificity_dummy=recall_score(y_val, pred, pos_label=0)       # healthy patients cleared = specificity
confusion_matrix_dummy=confusion_matrix(y_val, pred)

print(accuracy_dummy)
print(recall_dummy)
print(specificity_dummy)
print(confusion_matrix_dummy)




logreg = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("scale",  StandardScaler()),
    ("model",  LogisticRegression(max_iter=1000)),
])

logreg.fit(X_train, y_train)

y_val_predict=logreg.predict(X_val)
y_val_proba=logreg.predict_proba(X_val)[:, 1]


accuracy_reg=accuracy_score(y_val, y_val_predict)
recall_reg=recall_score(y_val, y_val_predict)                    # sick patients caught
specificity_reg=recall_score(y_val, y_val_predict, pos_label=0)       # healthy patients cleared = specificity
confusion_matrix_reg=confusion_matrix(y_val, y_val_predict)
roc_auc_reg=roc_auc_score(y_val, y_val_proba)

print("accuracy reg:", accuracy_reg)
print("recall reg:", recall_reg)
print("specificity reg:", specificity_reg)
print("confusion matrix reg:", confusion_matrix_reg)
print("roc auc score reg:", roc_auc_reg)

print(((y_val_proba >= 0.5).astype(int) == y_val_predict).all())

for t in [0.5, 0.4, 0.375, 0.35, 0.325, 0.32, 0.31, 0.3, 0.25, 0.2, 0.1]:
    pred_t = (y_val_proba >= t).astype(int)
    recall = recall_score(y_val, pred_t)
    specificity = recall_score(y_val, pred_t, pos_label=0)
    print("threshold:", t, "recall:", recall, "specificity:",specificity)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logreg = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("scale",  StandardScaler()),
    ("model",  LogisticRegression(max_iter=1000)),
])

rf = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("model",  RandomForestClassifier(n_estimators=300, random_state=42)),
])

# same cautious idea for the forest: leaves must contain at least 3 patients
rf_cautious = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("model",  RandomForestClassifier(n_estimators=300, max_depth=4,
                                      min_samples_leaf=3, random_state=42)),
])

xgb_default = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("model",  XGBClassifier(random_state=42, eval_metric="logloss")),
])

xgb_cautious = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("model",  XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                             random_state=42, eval_metric="logloss")),
])

models = {
    "logreg": logreg,
    "random forest": rf,
    "random forest (cautious)": rf_cautious,
    "xgboost (default)": xgb_default,
    "xgboost (cautious)": xgb_cautious,
}

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"{name:26s} mean: {scores.mean():.3f}  std: {scores.std():.3f}")


s_lr = cross_val_score(logreg, X_train, y_train, cv=cv, scoring="roc_auc")
s_rf = cross_val_score(rf_cautious, X_train, y_train, cv=cv, scoring="roc_auc")
print(s_lr.round(3))
print(s_rf.round(3))
print((s_lr - s_rf).round(3))    # positive = logreg better in that fold

from sklearn.model_selection import cross_val_predict

proba_cv = cross_val_predict(logreg, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

for t in [0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.1, 0.05]:
    pred_t = (proba_cv >= t).astype(int)
    recall_t = recall_score(y_train, pred_t)
    specificity_t = recall_score(y_train, pred_t, pos_label=0)
    missed = int(((pred_t == 0) & (y_train == 1)).sum())      # sick patients we missed
    false_alarms = int(((pred_t == 1) & (y_train == 0)).sum())  # healthy patients flagged
    print(f"threshold: {t:.2f}  recall: {recall_t:.3f}  specificity: {specificity_t:.3f}  "
          f"missed: {missed}/84  false alarms: {false_alarms}/99")

from sklearn.metrics import roc_curve
import numpy as np

fpr, tpr, thresholds = roc_curve(y_train, proba_cv)
i = np.argmax(tpr >= 0.95)                    # first point that reaches 95% recall
print(f"threshold: {thresholds[i]:.3f}  recall: {tpr[i]:.3f}  "
      f"specificity: {1 - fpr[i]:.3f}  false alarms: {int(round(fpr[i] * 99))}/99")

# 1. Sort each patient into a tier
tiers = pd.cut(
    proba_cv,
    bins=[ 0, 0.10, 0.30, 1 ],        # four edges for three ranges: which numbers?
    labels=[ "low", "medium", "high" ],
    include_lowest=True,
)

# 2. Put the tier and the true answer side by side
summary = pd.DataFrame({"tier": tiers, "sick": y_train.values})

# 3. Count, per tier: patients, sick patients, share sick
table = summary.groupby("tier", observed=True)["sick"].agg(patients="count", sick="sum", share_sick="mean")   # which three statistics?
print(table)

# 4. Sanity checks
print(table["patients"].sum())      # should print 183
print(table["sick"].sum())      # should print 84

summary = pd.DataFrame({"tier": tiers, "sick": y_train.values, "proba": proba_cv})

table2 = summary.groupby("tier", observed=True).agg(
    patients=("sick", "count"),
    mean_predicted=("proba", "mean"),      # which statistic?
    share_sick=("sick", "mean"),           # which statistic?
)
print(table2)

#Error analysis

mask = (summary["tier"] == "low") & (summary["sick"] == 1)
missed = X_train[mask.values]          # the 5 sick patients in the low tier
print(missed)
print(summary[mask])                   # their probabilities

sick_all = X_train[y_train.values == 1]     # all 84 sick patients
# compare: missed.mean() with sick_all.mean() (and maybe healthy patients)

missed.mean()
sick_all.mean()
print("missed_mean:",missed.mean(), "sick_all_mean:", sick_all.mean())

# 3. Reference groups
sick_all = X_train[y_train.values == 1]            # all 84 sick patients
healthy_all = X_train[y_train.values == 0]         # all 99 healthy patients

# 4. Numeric and binary columns: compare averages side by side
numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "exang", "fbs"]
comparison = pd.DataFrame({
    "missed (5)": missed[numeric_cols].mean(),
    "all sick (84)": sick_all[numeric_cols].mean(),
    "healthy (99)": healthy_all[numeric_cols].mean(),
}).round(2)
print(comparison)

# 5. Code columns: compare counts and shares, never averages
for col in ["thal", "cp", "slope", "restecg"]:
    print(f"\n{col}")
    print("  missed (counts):", missed[col].value_counts().to_dict())
    print("  all sick (shares):", sick_all[col].value_counts(normalize=True).round(2).to_dict())
    print("  healthy (shares):", healthy_all[col].value_counts(normalize=True).round(2).to_dict())

# 6. Women: share among the missed vs among all sick
print("\nshare of women among missed:", round((missed["sex"] == 0).mean(), 2))
print("share of women among all sick:", round((sick_all["sex"] == 0).mean(), 2))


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

from sklearn.base import clone

logreg.fit(X_train, y_train)
model = logreg.named_steps["model"]

weights = pd.Series(model.coef_[0], index=X_train.columns).sort_values()
print("weights (log-odds per +1 standard deviation):")
print(weights.round(2))

print("\nodds ratio per +1 standard deviation (1.0 = no effect):")
print(np.exp(weights).round(2))

import shap

preprocess = Pipeline(logreg.steps[:-1])                    # impute + scale, already fitted
X_train_t = pd.DataFrame(preprocess.transform(X_train), columns=X_train.columns, index=X_train.index)

masker = shap.maskers.Independent(X_train_t, max_samples=len(X_train_t))
explainer = shap.LinearExplainer(model, masker)
sv = explainer(X_train_t)

# B1. Which features matter most overall?
shap.plots.bar(sv, show=False)
plt.savefig("shap_bar.png", dpi=150, bbox_inches="tight"); plt.show()

# B2. Direction and spread of each feature's effect (each dot is a patient)
shap.plots.beeswarm(sv, show=False)
plt.savefig("shap_beeswarm.png", dpi=150, bbox_inches="tight"); plt.show()

# B3. One patient: the first of the 5 sick patients rated low risk
pos = int(np.where(mask.values)[0][0])
print("patient row:", X_train.index[pos], "predicted probability:", round(float(proba_cv[pos]), 3))
shap.plots.waterfall(sv[pos], show=False)
plt.savefig("shap_missed_patient.png", dpi=150, bbox_inches="tight"); plt.show()


d = X_train.copy()
d["sick"] = y_train.values
d["group"] = d["sex"].map({0: "women", 1: "men"})

# C1. Averages by group and diagnosis
print(d.groupby(["group", "sick"])[["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]].mean().round(2))
print(d.groupby(["group", "sick"]).size().rename("patients"))

# C2. Code columns: share of each code per group and diagnosis
for col in ["cp", "thal", "exang", "slope"]:
    print("\n", col)
    print(pd.crosstab([d["group"], d["sick"]], d[col], normalize="index").round(2))

# C3. Does the model rank patients equally well inside each group? (AUC + bootstrap interval)
rng = np.random.default_rng(42)
for code, label in [(0, "women"), (1, "men")]:
    idx = np.where(sex_train == code)[0]
    yy, pp = y_train.values[idx], proba_cv[idx]
    auc = roc_auc_score(yy, pp)
    boots = []
    for _ in range(1000):
        b = rng.choice(len(idx), len(idx), replace=True)
        if yy[b].min() == yy[b].max():
            continue
        boots.append(roc_auc_score(yy[b], pp[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{label}: AUC {auc:.3f}  (95% interval {lo:.3f} to {hi:.3f})  patients {len(idx)}  sick {int(yy.sum())}")

# C4. One model per group (descriptive only)
cols = [c for c in X_train.columns if c != "sex"]
coef_table = {}
cv_group = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
for code, label in [(0, "women"), (1, "men")]:
    Xg = X_train.loc[sex_train == code, cols]
    yg = y_train[sex_train == code]
    m = clone(logreg)
    scores = cross_val_score(m, Xg, yg, cv=cv_group, scoring="roc_auc")
    print(f"{label}: own-model CV AUC {scores.mean():.3f} +/- {scores.std():.3f}")
    m.fit(Xg, yg)
    coef_table[label] = m.named_steps["model"].coef_[0]
print(pd.DataFrame(coef_table, index=cols).round(2))

from sklearn.inspection import permutation_importance

# D1. Shuffle one column at a time on the validation set: how much does AUC drop?
r = permutation_importance(logreg, X_val, y_val, scoring="roc_auc", n_repeats=50, random_state=42)
perm = pd.Series(r.importances_mean, index=X_val.columns).sort_values(ascending=False)
print(perm.round(3))

# D2. What if one input is missing? (the pipeline fills it with the most frequent training value)
base_auc = roc_auc_score(y_val, logreg.predict_proba(X_val)[:, 1])
print("\nvalidation AUC with all inputs:", round(base_auc, 3))
for col in X_val.columns:
    X_missing = X_val.copy()
    X_missing[col] = np.nan
    auc_m = roc_auc_score(y_val, logreg.predict_proba(X_missing)[:, 1])
    print(f"  without {col:9s} AUC change: {auc_m - base_auc:+.3f}")

# D3. What if the clinical tests are not available at all? (cross-validated, same folds)
feature_sets = {
    "all 13 features": [],
    "without ca and thal": ["ca", "thal"],
    "without ca, thal and the stress test (thalach, exang, oldpeak, slope)": ["ca", "thal", "thalach", "exang", "oldpeak", "slope"],
}
for name, drop in feature_sets.items():
    s = cross_val_score(clone(logreg), X_train.drop(columns=drop), y_train, cv=cv, scoring="roc_auc")
    print(f"{name:75s} AUC {s.mean():.3f} +/- {s.std():.3f}")


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

cat_cols = ["cp", "restecg", "slope", "thal"]
num_cols = [c for c in X_train.columns if c not in cat_cols]

cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
num_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("scale", StandardScaler())])

logreg_onehot = Pipeline([
    ("prep", ColumnTransformer([("cat", cat_pipe, cat_cols), ("num", num_pipe, num_cols)])),
    ("model", LogisticRegression(max_iter=1000)),
])

s_plain = cross_val_score(logreg, X_train, y_train, cv=cv, scoring="roc_auc")
s_onehot = cross_val_score(logreg_onehot, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"plain logreg   AUC {s_plain.mean():.3f} +/- {s_plain.std():.3f}")
print(f"one-hot logreg AUC {s_onehot.mean():.3f} +/- {s_onehot.std():.3f}")
print("difference per fold (positive = one-hot better):", (s_onehot - s_plain).round(3))