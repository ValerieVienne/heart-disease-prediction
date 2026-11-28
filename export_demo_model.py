"""Save the final model's settings for the public demo. Run from the project folder:

    python export_demo_model.py

The file holds averages, spreads and weights only: no patient records. A test checks that it
matches the notebook's final model.
"""
import json
from pathlib import Path

import heart_model as hm

TARGET = Path(__file__).parent / "demo" / "model_parameters.json"

model = hm.fit_model(*hm.load_training_data())
parameters = hm.parameters_of(model)
TARGET.write_text(json.dumps({
    "about": "Final logistic regression fitted on 243 patients. Portfolio demo, not for medical use.",
    "features": hm.FEATURES,
    "mean": [float(v) for v in parameters.mean],
    "scale": [float(v) for v in parameters.scale],
    "coef": [float(v) for v in parameters.coef],
    "intercept": parameters.intercept,
}, indent=2) + "\n", encoding="utf-8")
print(f"saved {TARGET}")
