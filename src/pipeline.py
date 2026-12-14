import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
from catboost import CatBoost

from .check import check
from .evaluate import INTENT, NAMES, metrics, order, read
from .prepare import complete_missing, prepare
from .rank import Ranker, fit


def compile_code(w: Path) -> None:
    flags = ["-std=c++17", "-O3"]
    if sys.platform == "darwin":
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX15.2.sdk")
        if sdk.exists():
            flags += ["-isysroot", str(sdk), "-mmacosx-version-min=15.0"]
    for name in ("sort", "engine"):
        command = ["c++", *flags, f"src/{name}.cpp", "-o", w / name]
        subprocess.run(command, check=True)


def sort_events(work_dir: Path) -> None:
    events = work_dir / "events.bin"
    subprocess.run([work_dir / "sort", events, work_dir / "sorted"], check=True)
    events.unlink()


def build(w, day, mode, k=100, bucket=0):
    prefix = w / f"{mode}{day}"
    subprocess.run(
        [w / "engine", w / "sorted", prefix, str(day), mode, str(k), str(bucket)],
        check=True,
    )
    return prefix


def train(w, days, variant, source):
    queries, pairs = zip(*(read(w / f"{source}{day}") for day in days))
    features = np.concatenate([batch["x"] for batch in pairs])
    labels = np.concatenate([batch["y"] for batch in pairs])
    query_sizes = np.concatenate([batch.n for batch in queries])
    return fit(features, labels, query_sizes, NAMES + INTENT, variant)


def request_ids(data: Path):
    with duckdb.connect() as db:
        return db.execute(
            "select request_id from read_parquet(?)", [str(data / "requests.parquet")]
        ).fetchall()


def save_answers(data: Path, output: Path, ids, rows: list[str | None]) -> None:
    complete_missing(data, rows)
    # Временный файл рядом с итоговым CSV можно заменить атомарно.
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        tmp = Path(staging) / output.name
        with tmp.open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            writer.writerows((key[0], row) for key, row in zip(ids, rows, strict=True))
        print(check(data, tmp), flush=True)
        tmp.replace(output)


def write(data, output, q, p, scores):
    ids = request_ids(data)
    ranked = order(q, p, scores)
    rows = [None] * len(ids)
    offset = 0
    for request, count in zip(q.request, q.n):
        top = ranked[offset : offset + min(10, count)]
        items = p["item"][top]
        rows[request] = " ".join(map(str, items))
        offset += count
    save_answers(data, output, ids, rows)


def release_model(cfg):
    model = CatBoost()
    model.load_model("configs/ranker.cbm")
    if model.feature_names_ != NAMES + INTENT:
        raise ValueError("Unexpected model schema")
    return Ranker(model)


def infer(w, data, output, cfg, pretrained=False):
    start = time.perf_counter()
    model = (
        release_model(cfg)
        if pretrained
        else train(w, cfg["train"], cfg["model"], cfg["source"])
    )
    print(
        "model seconds and bytes", time.perf_counter() - start, model.size(), flush=True
    )
    prefix = build(w, 0, cfg["mode"], cfg["pool"])
    queries, pairs = read(prefix)
    if not len(pairs):
        write(data, output, queries, pairs, None)
        return

    print(
        "index+features bytes",
        pairs.nbytes + queries.nbytes,
        "retrieval_us",
        np.percentile(queries.micros, [50, 95, 99]),
        flush=True,
    )
    start = time.perf_counter()
    features = pairs["x"]
    scores = model.predict(features)
    print("rank seconds", time.perf_counter() - start, flush=True)
    np.testing.assert_allclose(
        scores[:100], model.predict(features[:100]), atol=1e-12, rtol=0
    )
    fallback = 0
    offset = 0
    personal = NAMES.index("p_kind")
    graph = NAMES.index("g_multi")
    for count in queries.n:
        group = features[offset : offset + count]
        fallback += int(
            not np.any(group[:, personal]) and not np.any(group[:, graph])
        )
        offset += count
    print("popularity only", fallback, flush=True)
    write(data, output, queries, pairs, scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--action", choices=["infer", "validate"], default="infer")
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    if args.pretrained and args.action != "infer":
        parser.error("--pretrained requires infer")
    cfg = json.loads(Path("configs/final.json").read_text())
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        w = Path(tmp).resolve()
        compile_code(w)
        prepare(args.data_dir, w)
        print("prepare seconds", time.perf_counter() - start, flush=True)
        sort_events(w)
        print("sorted seconds cumulative", time.perf_counter() - start, flush=True)
        if not args.pretrained:
            for day in cfg["train"]:
                build(w, day, cfg["source"])
        if args.action == "infer":
            infer(w, args.data_dir, args.output, cfg, args.pretrained)
        else:
            model = train(w, cfg["train"], cfg["model"], cfg["source"])
            for day in cfg["dev"] + [cfg["holdout"]]:
                bucket = cfg["control_bucket"] if day == cfg["holdout"] else 0
                prefix = build(w, day, cfg["mode"], cfg["pool"], bucket)
                queries, pairs = read(prefix)
                result, _ = metrics(queries, pairs, model.predict(pairs["x"]))
                print(day, json.dumps(result), flush=True)
    print("total seconds", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
