import numpy as np
import pandas as pd
import pytest

from src.data.loader import DASS21Loader
from src.data.preprocessor import DataPreprocessor
from src.models.trainer import RandomForestTrainer
from src.utils.logger import Logger


@pytest.fixture(scope="session")
def logger():
    return Logger(log_file="/tmp/test_dass21.log", level="ERROR")


@pytest.fixture(scope="session")
def synthetic_dass21():
    np.random.seed(42)
    n = 500
    rows = []
    dep_items = [3, 5, 10, 13, 16, 17, 21]
    for _ in range(n):
        q = {f"Q{i}": np.random.randint(0, 4) for i in range(1, 22)}
        base = 1 if sum(q[f"Q{i}"] for i in dep_items) > 10 else 0
        q["Depression"] = "Severe" if base else "Normal"
        q["Anxiety"] = "Normal"
        q["Stress"] = "Normal"
        rows.append(q)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained_pipeline(synthetic_dass21, logger):
    tmp = "/tmp/test_dass21_fixture.csv"
    synthetic_dass21.to_csv(tmp, index=False)
    loader = DASS21Loader(tmp, logger=logger)
    raw = loader.load()
    prep = DataPreprocessor(logger=logger)
    cleaned = prep.clean(raw)
    encoded = prep.encode(cleaned)
    X_train, X_test, y_train, y_test = prep.split(encoded)
    trainer = RandomForestTrainer(logger=logger)
    trainer.train(X_train, y_train)
    return {"trainer": trainer, "X_train": X_train, "X_test": X_test, "y_test": y_test, "prep": prep}
