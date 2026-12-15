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
from .rank import Ensemble, Ranker, fit


def compile_code(w):
    flags = ["-std=c++17", "-O3"]
    if sys.platform == "darwin":
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX15.2.sdk")
        if sdk.exists():
            flags += ["-isysroot", str(sdk), "-mmacosx-version-min=15.0"]
    for name in ["sort", "engine"]:
        subprocess.run(["c++", *flags, f"src/{name}.cpp", "-o", w / name], check=True)


def build(w, day, mode, k=100, bucket=0):
    prefix = w / f"{mode}{day}"
    subprocess.run(
        [w / "engine", w / "sorted", prefix, str(day), mode, str(k), str(bucket)],
        check=True,
    )
    return prefix


def train(w, days, variant, source):
    queries, pairs = zip(*(read(w / f"{source}{day}") for day in days))
    return fit(
        np.concatenate([p["x"] for p in pairs]),
        np.concatenate([p["y"] for p in pairs]),
        np.concatenate([q.n for q in queries]),
        NAMES + INTENT,
        variant,
    )


def request_ids(data: Path):
    with duckdb.connect() as db:
        return db.execute(
            "select request_id from read_parquet(?)", [str(data / "requests.parquet")]
        ).fetchall()


def save_answers(data: Path, output: Path, ids, rows: list[str | None]) -> None:
    complete_missing(data, rows)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        tmp = Path(staging) / output.name
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            writer.writerows((key[0], row) for key, row in zip(ids, rows, strict=True))
        print(check(data, tmp), flush=True)
        tmp.replace(output)


def write(data, output, q, p, scores):
    ids = request_ids(data)
    idx = order(q, p, scores)
    rows = [None] * len(ids)
    offset = 0
    for request, n in zip(q.request, q.n):
        items = p["item"][idx[offset : offset + min(10, n)]]
        rows[request] = " ".join(map(str, items))
        offset += n
    save_answers(data, output, ids, rows)


def load_ranker(path):
    model = CatBoost().load_model(str(path))
    if model.feature_names_ != NAMES + INTENT:
        raise ValueError(f"Unexpected model schema in {path}")
    return Ranker(model)


def ensemble(cfg, primary):
    baseline = load_ranker("configs/base_ranker.cbm")
    return Ensemble(primary, baseline, cfg["model_weight"])


def release_model(cfg):
    return ensemble(cfg, load_ranker("configs/ranker.cbm"))


def infer(w, data, output, cfg, pretrained=False):

    start = time.perf_counter()
    model = (
        release_model(cfg)
        if pretrained
        else ensemble(cfg, train(w, cfg["train"], cfg["model"], cfg["source"]))
    )
    print(
        "model seconds and bytes", time.perf_counter() - start, model.size(), flush=True
    )
    prefix = build(w, 0, cfg["mode"], cfg["pool"])
    q, p = read(prefix)
    if not len(p):
        write(data, output, q, p, None)
        return

    print(
        "index+features bytes",
        p.nbytes + q.nbytes,
        "retrieval_us",
        np.percentile(q.micros, [50, 95, 99]),
        flush=True,
    )
    start = time.perf_counter()
    scores = model.predict(p["x"])
    print("rank seconds", time.perf_counter() - start, flush=True)
    np.testing.assert_allclose(
        scores[:100], model.predict(p["x"][:100]), atol=1e-12, rtol=0
    )
    fallback = 0
    start = 0
    for n in q.n:
        x = p["x"][start : start + n]
        fallback += int(
            not np.any(x[:, NAMES.index("p_kind")])
            and not np.any(x[:, NAMES.index("g_multi")])
        )
        start += n
    print("popularity only", fallback, flush=True)
    write(data, output, q, p, scores)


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
        subprocess.run([w / "sort", w / "events.bin", w / "sorted"], check=True)
        (w / "events.bin").unlink()
        print("sorted seconds cumulative", time.perf_counter() - start, flush=True)
        if not args.pretrained:
            for d in cfg["train"]:
                build(w, d, cfg["source"], cfg["training_pool"])
        if args.action == "infer":
            infer(w, args.data_dir, args.output, cfg, args.pretrained)
        else:
            model = ensemble(cfg, train(w, cfg["train"], cfg["model"], cfg["source"]))
            for day in cfg["dev"] + [cfg["holdout"]]:
                bucket = cfg["control_bucket"] if day == cfg["holdout"] else 0
                q, p = read(build(w, day, cfg["mode"], cfg["pool"], bucket))
                result, _ = metrics(q, p, model.predict(p["x"]))
                print(day, json.dumps(result), flush=True)
    print("total seconds", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
