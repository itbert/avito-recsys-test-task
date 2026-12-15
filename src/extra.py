"""Расчёт расширенного ответа частями."""

import argparse
import json
import subprocess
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
)


def extra(data: Path, output: Path, w: Path):
    cfg = json.loads(Path("configs/final.json").read_text())
    for name in ["catalog", "history", "requests"]:
        source = "requests_extra" if name == "requests" else name
        (w / f"{name}.parquet").symlink_to((data / f"{source}.parquet").resolve())
    compile_code(w)
    prepare(w, w)
    subprocess.run([w / "sort", w / "events.bin", w / "sorted"], check=True)
    (w / "events.bin").unlink()
    rank_candidates(w, output, build(w, 0, cfg["mode"], cfg["pool"]), cfg)


def rank_candidates(data: Path, output: Path, prefix: Path, cfg: dict):
    model = release_model(cfg)
    q, p = read(prefix)
    keys = request_ids(data)
    rows = [None] * len(keys)
    start = 0
    for first in range(0, len(q), 10000):
        batch = q[first : first + 10000]
        stop = start + int(batch.n.sum())
        pairs = p[start:stop]
        scores = model.predict(pairs["x"]) if len(pairs) else np.empty(0)
        offset = 0
        for request, n in zip(batch.request, batch.n):
            section = slice(offset, offset + n)
            ids = pairs["item"][section]
            idx = np.lexsort((ids, -scores[section]))[:10]
            rows[request] = " ".join(map(str, ids[idx]))
            offset += n
        start = stop
    save_answers(data, output, keys, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=".") as tmp:
        extra(args.data_dir, Path("answer_extra.csv"), Path(tmp).resolve())
