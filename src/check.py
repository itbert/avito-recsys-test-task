"""Проверка каждой строки ответа по исходным файлам Parquet."""

import argparse
import csv
import json
import re
import time
from itertools import zip_longest
from pathlib import Path

import duckdb

ITEM_ID = re.compile(r"0|-?[1-9][0-9]*")


def parse(path: Path, requests: list[str]) -> list[list[int]]:
    answers = []
    with path.open(encoding="utf-8", newline="") as stream:
        if stream.readline().rstrip("\r\n") != "request_id,item_ids":
            raise ValueError("Expected request_id,item_ids")
        records = csv.reader(stream, strict=True)
        for line, (request, row) in enumerate(zip_longest(requests, records), 2):
            if not row or len(row) != 2 or row[0] != request:
                raise ValueError(f"Line {line}: unexpected or missing request")
            tokens = row[1].split(" ") if row[1] else []
            if len(tokens) > 10 or any(not ITEM_ID.fullmatch(token) for token in tokens):
                raise ValueError(f"Line {line}: invalid item_ids")
            items = list(map(int, tokens))
            if len(items) != len(set(items)):
                raise ValueError(f"Line {line}: duplicate item")
            answers.append(items)
    return answers


def check(data_dir: Path, output: Path) -> dict:
    start = time.perf_counter()
    memory_limit = "2300MB" if output.stat().st_size > 5_000_000 else "610MB"
    with duckdb.connect(config={"threads": 2, "memory_limit": memory_limit}) as db:
        for name in ("requests", "catalog", "history"):
            db.read_parquet(str(data_dir / f"{name}.parquet")).create_view(name)
        ids = [key for (key,) in db.execute("SELECT request_id FROM requests").fetchall()]
        if len(set(ids)) != len(ids):
            raise ValueError("Ambiguous request IDs")
        answers = parse(output, ids)
        db.execute(
            """
            CREATE TEMP TABLE response AS
            SELECT unnest(?::VARCHAR[]) request_id, unnest(?::BIGINT[][]) items
        """,
            [ids, answers],
        )
        db.execute("""
            CREATE TEMP TABLE anchors AS
            SELECT q.*, c.microcat_id, c.region_id, c.item_id IS NOT NULL active
            FROM requests q LEFT JOIN catalog c ON c.item_id=q.anchor_item_id
        """)
        if db.execute("SELECT count(*) FROM anchors").fetchone()[0] != len(ids):
            raise ValueError("Duplicate catalog anchor")
        # Если объявления нет в снимке, ищем просмотр в точный момент запроса.
        if db.execute("SELECT count(*) FROM anchors WHERE NOT active").fetchone()[0]:
            db.execute("""
                UPDATE anchors SET microcat_id=m, region_id=r FROM (
                    SELECT q.request_id, min(h.microcat_id) m, min(h.region_id) r
                    FROM anchors q JOIN history h USING(user_id)
                    WHERE NOT q.active AND h.event_type='view'
                      AND h.item_id=q.anchor_item_id
                      AND h.event_time_offset_us=q.anchor_view_offset_us
                    GROUP BY q.request_id
                    HAVING count(DISTINCT (h.microcat_id,h.region_id))=1
                ) s WHERE anchors.request_id=s.request_id
            """)
        db.execute("""
            CREATE TEMP TABLE contacted AS
            SELECT DISTINCT user_id,item_id FROM history SEMI JOIN requests USING(user_id)
            WHERE event_type='first_text_message'
        """)
        bad = db.execute("""
            WITH submitted AS (SELECT request_id, unnest(items) item_id FROM response)
            SELECT s.request_id, s.item_id
            FROM submitted s JOIN anchors a USING(request_id)
            LEFT JOIN catalog c ON s.item_id=c.item_id
            LEFT JOIN contacted h ON h.user_id=a.user_id AND h.item_id=s.item_id
            GROUP BY s.request_id, s.item_id
            HAVING count(*)<>1 OR NOT bool_and(
                c.item_id IS NOT NULL AND h.item_id IS NULL AND a.anchor_item_id<>s.item_id
                AND coalesce(c.microcat_id=a.microcat_id AND c.region_id=a.region_id,false)
            ) LIMIT 5
        """).fetchall()
        if bad:
            raise ValueError(f"Ineligible items or ambiguous metadata: {bad}")
        short = sum(len(items) < 10 for items in answers)
        if short:
            # Для короткой выдачи считаем доступные объявления по всему каталогу.
            bad = db.execute("""
                WITH brief AS (
                    SELECT a.*, len(items) n FROM anchors a JOIN response USING(request_id)
                    WHERE len(items)<10
                ), available AS (
                    SELECT DISTINCT c.item_id, c.microcat_id, c.region_id
                    FROM catalog c SEMI JOIN brief USING(microcat_id,region_id)
                ), sizes AS (
                    SELECT microcat_id,region_id,count(*) total
                    FROM available GROUP BY ALL
                ), blocked AS (
                    SELECT b.request_id, count(*) excluded
                    FROM brief b JOIN contacted h USING(user_id)
                    JOIN available v USING(item_id,microcat_id,region_id)
                    WHERE h.item_id<>b.anchor_item_id GROUP BY b.request_id
                )
                SELECT request_id,n,coalesce(total,0)-(active AND region_id IS NOT NULL AND microcat_id IS NOT NULL)::INT-coalesce(excluded,0) eligible
                FROM brief LEFT JOIN sizes USING(microcat_id,region_id)
                LEFT JOIN blocked USING(request_id) WHERE eligible<>n LIMIT 5
            """).fetchall()
            if bad:
                raise ValueError(f"Incomplete lists (request, length, eligible): {bad}")
    return {
        "requests": len(ids),
        "items": sum(map(len, answers)),
        "short": short,
        "empty": answers.count([]),
        "violations": 0,
        "bytes": output.stat().st_size,
        "seconds": round(time.perf_counter() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    print(json.dumps(check(args.data_dir, args.output)))
