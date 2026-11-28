"""Recorded study results shown in the app (see TESTS.md). `tests/test_app.py` checks them against the notebook.

Values are copied rather than recalculated, so that opening the app never scores the test patients.
"""

# Final test: 243-patient model, threshold 0.30 (TESTS.md D21)
TEST = {"patients": 60, "scored": 56, "no_score": 4,
        "tp": 28, "fn": 0, "tn": 17, "fp": 11,
        "measures": {  # estimate, low, high (95% intervals)
            "Recall": (1.000, 0.879, 1.000),
            "Specificity": (0.607, 0.424, 0.764),
            "ROC-AUC": (0.944, 0.871, 0.994)},
        "tiers": {  # patients, with disease, 95% interval of the share
            "low": (9, 0, 0.000, 0.299),
            "medium": (8, 0, 0.000, 0.324),
            "high": (39, 28, 0.562, 0.835)}}

# Cross-validation on the 243 patients, before the test (TESTS.md D19)
CROSS_VALIDATION = {"patients": 243, "sick": 111, "healthy": 132, "caught": 96, "cleared": 95,
                    "measures": {"Recall": 96 / 111, "Specificity": 95 / 132, "ROC-AUC": 0.876},
                    "tiers": {"low": (61, 6), "medium": (49, 9), "high": (133, 96)}}

# Everything below describes the earlier 183-patient development model.

# Out-of-fold threshold trade-off: threshold -> (sick caught of 84, healthy flagged of 99)
THRESHOLDS = {0.05: (82, 76), 0.10: (79, 62), 0.20: (74, 40), 0.25: (73, 34), 0.30: (71, 29),
              0.35: (68, 23), 0.40: (67, 20), 0.50: (63, 14)}

# Out-of-fold at 0.30: group, patients, with disease, recall, 95% interval, specificity
GROUPS = [
    ("Sex", "Women", 63, 16, 0.688, 0.444, 0.858, 0.809),
    ("Sex", "Men", 120, 68, 0.882, 0.785, 0.939, 0.615),
    ("Age", "Under 50", 51, 15, 0.800, 0.55, 0.93, 0.778),
    ("Age", "50 to 59", 75, 36, 0.833, 0.68, 0.92, 0.692),
    ("Age", "60 and over", 57, 33, 0.879, 0.73, 0.95, 0.625),
]

# Input missing at prediction time, out-of-fold at 0.30: label, recall, specificity, sick missed of 84
MISSING_TESTS = [
    ("All inputs", 0.845, 0.707, 13),
    ("ca filled in", 0.738, 0.798, 22),
    ("thal filled in", 0.786, 0.758, 18),
    ("Both filled in", 0.583, 0.848, 35),
]

# Weights whose 95% bootstrap interval excluded zero (TESTS.md D10)
CLEAR_WEIGHTS = ["ca", "sex", "slope", "thal", "cp"]
