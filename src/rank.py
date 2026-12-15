"""Обучение модели на кандидатах, которые вернул поиск."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoost, Pool

THREADS = 6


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


class Ensemble:
    def __init__(self, primary: Ranker, baseline: Ranker, weight: float):
        self.primary = primary
        self.baseline = baseline
        self.weight = weight

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.weight * self.primary.predict(X) + (
            1 - self.weight
        ) * self.baseline.predict(X)

    def size(self) -> int:
        return self.primary.size() + self.baseline.size()


def fit(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    names: list[str],
    variant: str = "binary",
    seed: int = 42,
) -> Ranker:
    """Кандидаты каждого запроса идут подряд, в порядке отбора."""
    if variant not in {"binary", "matched_210", "matched_420"}:
        raise ValueError(f"Unknown ranker {variant}")
    groups = np.asarray(groups, dtype=np.int64)
    if groups.ndim != 1 or not groups.size or np.any(groups <= 0):
        raise ValueError("Expected positive query sizes")
    if X.shape != (len(y), len(names)) or y.ndim != 1 or groups.sum() != len(y):
        raise ValueError("Inconsistent training columns, labels or groups")
    if set(names) & {
        "user_id",
        "item_id",
        "request_id",
        "anchor_item_id",
        "target",
        "label",
    }:
        raise ValueError("Identifier or label in ranker input")

    starts = np.cumsum(groups) - groups
    positives = np.add.reduceat(y, starts, dtype=np.int64)
    if np.any(positives == 0):
        raise ValueError("Pass only training groups with a retrieved positive")
    params = {
        "loss_function": "Logloss",
        "iterations": 400,
        "depth": 6,
        "learning_rate": 0.09,
        "l2_leaf_reg": 3,
        "border_count": 64,
        "random_seed": seed,
        "thread_count": 5,
        "used_ram_limit": "1500mb",
        "allow_writing_files": False,
        "verbose": False,
    }
    if variant == "binary":
        pool = Pool(X, label=y, feature_names=list(names), thread_count=THREADS)
        return Ranker(CatBoost(params).fit(pool))

    keep = (y > 0) | (
        np.random.default_rng(seed).random(len(y), dtype=np.float32) < 0.5
    )
    retained = y[keep]
    weights = np.where(retained > 0, 1.0, 2.0).astype(np.float32)
    group_weight = (1 / (1 + 0.40 * np.log1p(positives))).astype(np.float32)
    weights *= np.repeat(group_weight, groups)[keep]
    pool = Pool(
        X[keep],
        label=retained,
        weight=weights,
        feature_names=list(names),
        thread_count=5,
    )
    params.update(
        iterations=420,
        depth=7,
        learning_rate=0.073,
        l2_leaf_reg=6,
        used_ram_limit="4gb",
    )
    model = CatBoost(params).fit(pool)
    if variant == "matched_210":
        model.shrink(210)
    return Ranker(model)
