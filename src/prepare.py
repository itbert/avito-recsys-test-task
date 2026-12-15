from pathlib import Path

import duckdb
import numpy as np


def prepare(data: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(config={"threads": 5, "memory_limit": "3GB"})
    for name in ["catalog", "history", "requests"]:
        db.read_parquet(str(data / (name + ".parquet"))).create_view(name)
    sql = """
    SELECT microcat_id,coalesce(region_id,0) as region_id,user_id,item_id,location_id,
           event_time_offset_us as stamp,
           CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2
            WHEN 'first_text_message' THEN 3 ELSE error('event') END as kind
    FROM history UNION ALL
    SELECT microcat_id,coalesce(region_id,0) as region_id,0,item_id,location_id,0,0 FROM catalog UNION ALL
    SELECT microcat_id,coalesce(region_id,0) as region_id,user_id,item_id,location_id,anchor_view_offset_us,3+idx
    FROM (SELECT *,row_number() over () idx FROM requests) q
    JOIN catalog ON item_id=anchor_item_id
    """
    with (out / "events.bin").open("wb") as f:
        for part in sql.strip().split("UNION ALL"):
            if "FROM history" in part:
                total = db.execute("select count(*) from history").fetchone()[0]
                blocks = (
                    part.replace(
                        "FROM history",
                        "FROM read_parquet(?, file_row_number=true) WHERE file_row_number >= ? AND file_row_number < ?",
                    )
                    for _ in range(0, total, 6000000)
                )
            else:
                blocks = [part]
            for j, block in enumerate(blocks):
                params = (
                    [str(data / "history.parquet"), j * 6000000, (j + 1) * 6000000]
                    if "?" in block
                    else []
                )
                a = db.execute(block, params).fetchnumpy()
                if any(np.ma.is_masked(v) for v in a.values()):
                    raise ValueError("null field")
                rows = np.empty((len(next(iter(a.values()))), 8), dtype="<i4")
                for i, col in enumerate(a.values()):
                    if i == 5:
                        rows[:, 6:8].view("<i8")[:, 0] = col
                    else:
                        rows[:, min(i, 5)] = col
                rows.tofile(f)
                print("prepared", len(rows), flush=True)
                del rows, a
    db.close()


def complete_missing(data: Path, rows: list[str | None]) -> None:
    """Заполнить ответы для запросов без опорного объявления в каталоге."""
    missing = [i for i, row in enumerate(rows) if row is None]
    if not missing:
        return

    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        for name in ("requests", "catalog", "history"):
            db.read_parquet(str(data / f"{name}.parquet")).create_view(name)
        db.execute(
            """
            CREATE TEMP TABLE pending AS
            SELECT q.*, c.item_id IS NOT NULL active, c.region_id, c.microcat_id
            FROM (SELECT *,row_number() OVER ()-1 idx FROM requests) q
            LEFT JOIN catalog c ON q.anchor_item_id=c.item_id
            WHERE idx IN (SELECT unnest(?::BIGINT[]))
        """,
            [missing],
        )
        if db.execute("""
            SELECT 1 FROM pending
            WHERE active AND region_id IS NOT NULL AND microcat_id IS NOT NULL
            LIMIT 1
        """).fetchone():
            raise ValueError("Engine omitted a request with a known active anchor")

        # У совпавших просмотров должны совпадать микрокатегория и регион.
        db.execute("""
            CREATE TEMP TABLE resolved AS
            SELECT q.idx, q.user_id, q.anchor_item_id,
                   min(h.microcat_id) microcat_id, min(h.region_id) region_id
            FROM pending q JOIN history h ON q.user_id=h.user_id
              AND h.item_id=q.anchor_item_id
              AND h.event_time_offset_us=q.anchor_view_offset_us
            WHERE NOT q.active AND h.event_type='view' AND h.event_time_offset_us<0
            GROUP BY q.idx,q.user_id,q.anchor_item_id
            HAVING bool_and(h.microcat_id IS NOT NULL AND h.region_id IS NOT NULL)
               AND min(h.microcat_id)=max(h.microcat_id)
               AND min(h.region_id)=max(h.region_id)
        """)
        recovered = db.execute("SELECT count(*) FROM resolved").fetchone()[0]
        print(
            "anchor recovered",
            recovered,
            "unresolved",
            len(missing) - recovered,
            flush=True,
        )
        for i in missing:
            rows[i] = ""
        if not recovered:
            return

        db.execute("""
            CREATE TEMP TABLE blocked AS
            SELECT DISTINCT h.user_id,h.item_id
            FROM history h SEMI JOIN resolved USING(user_id)
            WHERE event_type='first_text_message' AND event_time_offset_us<0
        """)
        result = db.execute("""
            WITH demand AS (
                SELECT q.*,10+coalesce(b.n,0) budget
                FROM resolved q LEFT JOIN (
                    SELECT user_id,count(*) n FROM blocked GROUP BY user_id
                ) b USING(user_id)
            ), inventory AS (
                SELECT c.item_id,c.microcat_id,c.region_id,d.cap
                FROM catalog c JOIN (
                    SELECT microcat_id,region_id,max(budget) cap FROM demand GROUP BY ALL
                ) d USING(microcat_id,region_id)
            ), traffic AS (
                SELECT item_id, sum(CASE event_type WHEN 'first_text_message' THEN 7
                                  WHEN 'favorite' THEN 3 ELSE 1 END) score
                FROM history SEMI JOIN inventory USING(item_id)
                WHERE event_time_offset_us>=-86400000000 AND event_time_offset_us<0
                GROUP BY item_id
            ), leaders AS (
                SELECT i.*,row_number() OVER (
                    PARTITION BY microcat_id,region_id ORDER BY score DESC NULLS LAST,item_id
                ) pos FROM inventory i LEFT JOIN traffic USING(item_id)
                QUALIFY pos<=cap
            )
            SELECT idx, string_agg(item_id::VARCHAR,' ' ORDER BY pos)
            FROM (
                SELECT q.idx,l.item_id,l.pos FROM demand q
                JOIN leaders l USING(microcat_id,region_id)
                ANTI JOIN blocked b ON b.user_id=q.user_id AND b.item_id=l.item_id
                WHERE l.item_id<>q.anchor_item_id AND l.pos<=q.budget
                QUALIFY row_number() OVER (PARTITION BY q.idx ORDER BY l.pos)<=10
            ) GROUP BY idx
        """).fetchall()
        for i, answer in result:
            rows[i] = answer
