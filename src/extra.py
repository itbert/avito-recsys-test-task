"""Ранжирование расширенной выборки небольшими пакетами."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .pipeline import (
    build,
    compile_code,
    prepare,
    read,
    release_model,
    request_ids,
    save_answers,
    sort_events,
)

REQUESTS_PER_BATCH = 10_000


def extra(data: Path, output: Path, w: Path):
    cfg = json.loads(Path("configs/final.json").read_text())
    for name in ("catalog", "history", "requests"):
        source = "requests_extra" if name == "requests" else name
        target = (data / f"{source}.parquet").resolve()
        (w / f"{name}.parquet").symlink_to(target)
    compile_code(w)
    prepare(w, w)
    sort_events(w)
    model = release_model(cfg)
    queries, pairs = read(build(w, 0, cfg["mode"], cfg["pool"]))
    keys = request_ids(w)
    rows = [None] * len(keys)
    start = 0
    for first in range(0, len(queries), REQUESTS_PER_BATCH):
        batch = queries[first : first + REQUESTS_PER_BATCH]
        stop = start + int(batch.n.sum())
        batch_pairs = pairs[start:stop]
        scores = model.predict(batch_pairs["x"]) if len(batch_pairs) else np.empty(0)
        offset = 0
        for request, count in zip(batch.request, batch.n):
            section = slice(offset, offset + count)
            items = batch_pairs["item"][section]
            ranked = np.lexsort((items, -scores[section]))[:10]
            rows[request] = " ".join(map(str, items[ranked]))
            offset += count
        start = stop
    save_answers(w, output, keys, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=".") as tmp:
        extra(args.data_dir, Path("answer_extra.csv"), Path(tmp).resolve())
