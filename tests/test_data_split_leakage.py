"""TESTS.md sections A (data), B (split) and C (pipeline and leakage)."""
import ast
import re

import numpy as np
import pandas as pd
from pytest import approx
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

LOAD = "heart = fetch_ucirepo(id=45)"
SPLIT = "X_rest, X_test, y_rest, y_test = train_test_split"


def calls(sources):
    """Every function call in the notebook as (name, call node)."""
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                yield name, node


# A. Data

def test_a1_a3_rows_and_target_share(notebook):
    df = notebook.ns(LOAD)["df"]
    assert len(df) == 303
    assert df["disease"].value_counts().to_dict() == {0: 164, 1: 139}
    assert df["disease"].mean() == approx(0.459, abs=0.0005)
    assert (df["disease"] == (df["num"] > 0)).all()


def test_a2_features(notebook):
    X = notebook.ns(SPLIT)["X"]
    assert X.shape[1] == 13
    assert not {"num", "disease"} & set(X.columns)


def test_a4_a5_missing_values_and_zero_cholesterol(notebook):
    df = notebook.ns(LOAD)["df"]
    missing = df.isna().sum()
    assert missing[missing > 0].to_dict() == {"ca": 4, "thal": 2}
    assert (df["chol"] == 0).sum() == 0


# B. Split

def test_b1_b4_split_sizes_and_shares(notebook):
    ns = notebook.ns(SPLIT)
    expected = {"y_train": (183, 84, 0.459), "y_val": (60, 27, 0.450), "y_test": (60, 28, 0.467)}
    for name, (size, sick, share) in expected.items():
        assert (len(ns[name]), int(ns[name].sum())) == (size, sick), name
        assert ns[name].mean() == approx(share, abs=0.0005), name
    indexes = [set(ns[name].index) for name in expected]
    assert len(set.union(*indexes)) == 303, "the three parts must not overlap"


def test_b5_test_set_used_only_in_known_lines(sources):
    """Any new line that mentions the test set fails here, so it gets a deliberate review.

    The test set is split off, summarised and imputed, and scored only by the final evaluation
    defined in FINAL_TEST_PLAN.md.
    """
    allowed = {
        "X_rest, X_test, y_rest, y_test = train_test_split(",
        'for name, part in [("train", y_train), ("val", y_val), ("test", y_test)]:',
        "X_test_filled = imputer.transform(X_test)",
        "print(X_train.isna().sum().sum(), X_val.isna().sum().sum(), X_test.isna().sum().sum())",
        # final evaluation (FEATURES step 14)
        "final_keep = scorable(X_test) # D27: both ca and thal needed",
        'print(f"test patients: {len(X_test)} scored: {int(final_keep.sum())} no score (missing ca or thal): {int((~final_keep).sum())}")',
        "final_results = evaluate(final_model, X_test[final_keep], y_test[final_keep], final_threshold)",
    }
    found = {" ".join(line.split()) for source in sources for line in source.splitlines()
             if re.search(r"\b[Xy]_test", line)}
    assert found == allowed
    assert sum(source.count("evaluate(final_model") for source in sources) == 1, "one final evaluation only"


def test_b5_no_model_uses_the_unsplit_data(sources):
    """`X`, `y` and `df` still contain the test patients, so models and metrics must not use them."""
    modelling = re.compile(r"fit|fit_transform|fit_predict|predict|predict_proba|score|cross_val\w*|"
                           r"\w+_score|confusion_matrix|roc_curve|permutation_importance")
    for name, node in calls(sources):
        if name and modelling.fullmatch(name):
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            used = {n.id for argument in arguments for n in ast.walk(argument) if isinstance(n, ast.Name)}
            assert not used & {"X", "y", "df"}, f"{name}() uses the unsplit data on line {node.lineno}"


def test_b6_seeds(sources):
    seeded = {"train_test_split": 0, "StratifiedKFold": 0}
    for name, node in calls(sources):
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if "random_state" in keywords:
            assert ast.literal_eval(keywords["random_state"]) == 42, name
        if name in seeded:
            assert "random_state" in keywords, f"{name} without a seed"
            seeded[name] += 1
        if name == "default_rng":
            assert [ast.literal_eval(a) for a in node.args] == [42]
    assert seeded["train_test_split"] == 2 and seeded["StratifiedKFold"] >= 1


# C. Pipeline and leakage

def test_c1_scored_models_impute_inside_a_pipeline(notebook):
    ns = notebook.ns("logreg_onehot = Pipeline")
    models = {**ns["models"], "logreg (final)": ns["logreg"]}
    for name, model in models.items():
        assert isinstance(model, Pipeline), name
        assert isinstance(model.steps[0][1], SimpleImputer), name
    prep = ns["logreg_onehot"].named_steps["prep"]
    for name, part, _ in prep.transformers:
        assert isinstance(part.steps[0][1], SimpleImputer), name


def test_c1_estimators_outside_pipelines_are_only_the_known_exceptions(sources):
    """Exceptions: the C2 leakage demo, and the unscored per-sex weight models (FEATURES step 12)."""
    estimators = {"LogisticRegression", "RandomForestClassifier", "XGBClassifier"}
    outside = []
    for source in sources:
        found = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
        in_pipeline = {id(child) for node in found if getattr(node.func, "id", None) == "Pipeline"
                       for child in ast.walk(node)}
        outside += [source.splitlines()[node.lineno - 1].strip() for node in found
                    if getattr(node.func, "id", None) in estimators and id(node) not in in_pipeline]
    assert sorted(outside) == sorted([
        "m = LogisticRegression(max_iter=1000).fit(X_leak.fillna(0), y_train)",
        "model_g = LogisticRegression(max_iter=1000).fit(X_shared.iloc[rows][columns], y_train.iloc[rows])",
    ])


def test_c2_leakage_demo_and_clean_final_model(notebook):
    leak = notebook.ns("X_leak = X_train.copy()")
    assert "num" in leak["X_leak"].columns
    assert float(notebook.out("X_leak = X_train.copy()")) >= 0.99
    final = notebook.ns("logreg_onehot = Pipeline")["logreg"]
    assert not {"num", "disease"} & set(final.feature_names_in_)


def test_c3_no_gaps_after_imputing(notebook):
    ns = notebook.ns("X_train_filled = imputer.fit_transform")
    for name in ["X_train_filled", "X_val_filled"]:
        assert pd.DataFrame(ns[name]).isna().sum().sum() == 0, name
    train_modes = ns["X_train"].mode().iloc[0].to_numpy(dtype=float)
    assert np.array_equal(ns["imputer"].statistics_.astype(float), train_modes), "fill values come from training data"
