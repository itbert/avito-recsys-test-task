"""Обучение CatBoost на целых группах кандидатов."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoost, Pool

THREADS = 6
FORBIDDEN_FEATURES = {
    "user_id",
    "item_id",
    "request_id",
    "anchor_item_id",
    "target",
    "label",
}


class Ranker:
    def __init__(self, model: CatBoost):
        self.model = model

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(
            X, prediction_type="RawFormulaVal", thread_count=THREADS
        )

    def size(self) -> int:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            self.model.save_model(str(path))
            return path.stat().st_size


def fit(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    names: list[str],
    variant: str = "binary",
    seed: int = 42,
) -> Ranker:
    """Кандидаты каждого запроса идут подряд, в порядке отбора."""
    if variant != "binary":
        raise ValueError(f"Unknown ranker {variant}")
    groups = np.asarray(groups, dtype=np.int64)
    if groups.ndim != 1 or not groups.size or np.any(groups <= 0):
        raise ValueError("Expected positive query sizes")
    if X.shape != (len(y), len(names)) or y.ndim != 1 or groups.sum() != len(y):
        raise ValueError("Inconsistent training columns, labels or groups")
    if FORBIDDEN_FEATURES.intersection(names):
        raise ValueError("Identifier or label in ranker input")

    group_starts = np.cumsum(groups) - groups
    positives = np.add.reduceat(y, group_starts, dtype=np.int64)
    if np.any(positives == 0):
        raise ValueError("Pass only training groups with a retrieved positive")
    params = {
        "loss_function": "Logloss",
        "iterations": 160,
        "depth": 6,
        "learning_rate": 0.09,
        "l2_leaf_reg": 3,
        "border_count": 64,
        "random_seed": seed,
        "thread_count": THREADS,
        "used_ram_limit": "1500mb",
        "allow_writing_files": False,
        "verbose": False,
    }
    pool = Pool(X, label=y, feature_names=list(names), thread_count=THREADS)
    model = CatBoost(params)
    model.fit(pool)
    return Ranker(model)
