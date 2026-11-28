"""Download the dataset once and save it for the tests. Needs network access.

Run from the project folder:  python tests/make_data_cache.py
"""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

CACHE = Path(__file__).parent / "data" / "heart_disease.csv"

heart = fetch_ucirepo(id=45)
data = pd.concat([heart.data.features, heart.data.targets[["num"]]], axis=1)
CACHE.parent.mkdir(exist_ok=True)
data.to_csv(CACHE, index=False, lineterminator="\n")

pd.testing.assert_frame_equal(pd.read_csv(CACHE), data)   # values and types survive the round trip
print(f"saved {len(data)} rows to {CACHE}")
