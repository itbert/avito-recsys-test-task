import numpy as np

NAMES = [
    "views",
    "favs",
    "messages",
    "users",
    "recent",
    "v24",
    "m24",
    "f24",
    "v6",
    "m6",
    "first",
    "last",
    "hot",
    "msg_rate",
    "fav_rate",
    "trend",
    "same_location",
    "p_location",
    "p_activity",
    "size",
    "anchor_users",
    "anchor_messages",
    "age",
    "p_banned",
    "p_views",
    "p_favs",
    "p_last",
    "p_first",
    "p_kind",
    "p_position",
    "p_distance",
    "g_co",
    "g_near",
    "g_forward",
    "g_intent",
    "g_multi",
    "g_similarity",
    "g_weighted",
    "g_cosine",
    "g_lift",
    "pop_rank",
    "local_rank",
    "f_score",
    "f_rank",
    "f_sources",
    "conversion24",
    "velocity",
    "breadth",
]
FIELDS = [
    "request",
    "user",
    "anchor",
    "category",
    "region",
    "size",
    "activity",
    "age",
    "truth",
    "viewed",
    "faved",
    "n",
    "micros",
    "cold",
    "excluded",
]
INTENT = [
    "v1",
    "v3",
    "f6",
    "m72",
    "v72",
    "last_message",
    "last_favorite",
    "visitors24",
    "delayed",
    "instant",
    "repeat",
    "previous",
    "rate72",
    "share6",
    "intensity",
    "p_dwell",
    "p_total_dwell",
    "p_favorite_age",
    "p_views24",
    "p_actions24",
    "p_messages24",
    "p_contact_age",
    "p_favorites",
    "p_local24",
    "p_local_share",
    "g_support",
    "g_edges",
    "g_recent",
    "g_messages",
    "g_favorites",
    "g_close",
    "g_common",
    "g_deep",
    "g_strength",
    "g_recent_strength",
    "p_gap",
]
WIDE_PAIR = np.dtype(
    [("item", "i4"), ("y", "i4"), ("x", "f4", len(NAMES) + len(INTENT))]
)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, DISCOUNT.cumsum()]


def read(prefix):
    q = np.fromfile(str(prefix) + ".q", dtype=[(n, "i4") for n in FIELDS]).view(
        np.recarray
    )

    dtype = WIDE_PAIR
    pairs = (
        np.memmap(str(prefix) + ".x", dtype=dtype, mode="r")
        if q.n.sum()
        else np.empty(0, dtype=dtype)
    )
    assert q.n.sum() == len(pairs)
    return q, pairs


def order(q, pairs, scores=None):
    idx = np.arange(len(pairs))
    if scores is None:
        return idx
    return np.lexsort((pairs["item"], -scores, np.repeat(np.arange(len(q)), q.n)))


def metrics(q, pairs, scores=None):
    counts = q.n
    row = np.repeat(np.arange(len(q)), counts)
    rank = np.arange(len(row)) - np.repeat(np.cumsum(counts) - counts, counts)
    idx = order(q, pairs, scores)
    mask = rank < 10
    hits = np.zeros((len(q), 10))

    # Засчитываем первое попадание. Позиции остальных объявлений не сдвигаем.
    def distinct_y(index):
        y = pairs["y"][index].copy()
        positive = np.flatnonzero(y)
        keys = (row[positive] << 32) + pairs["item"][index[positive]].astype(np.uint32)
        _, first = np.unique(keys, return_index=True)
        y[positive] = 0
        y[positive[first]] = 1
        return y

    pre = distinct_y(np.arange(len(row)))
    ranked = distinct_y(idx) if scores is not None else pre
    hits[row[mask], rank[mask]] = ranked[mask]
    top = (row[mask] << 32) + pairs["item"][idx[mask]].astype(np.uint32)
    violations = len(top) - len(np.unique(top))
    if "anchor" in q.dtype.names:
        violations += int((pairs["item"][idx[mask]] == q.anchor[row[mask]]).sum())
    total = q.truth
    pos = total > 0
    result = {
        "queries": len(q),
        "positive": int(pos.sum()),
        "targets": int(total.sum()),
        "short": int((counts < 10).sum()),
        "coverage": len(np.unique(pairs["item"][idx[mask]])),
        "violations": violations,
    }

    def record(name, v):
        result[name] = float(v[pos].mean()) if pos.any() else 0
        result[name + "_all"] = float(v.mean())

    for k in (1, 5, 10):
        ndcg = (hits[:, :k] * DISCOUNT[:k]).sum(1) / np.where(
            pos, IDEAL[np.minimum(total, k)], 1
        )
        record("ndcg" + str(k), ndcg)
    record("hit10", hits.any(1))
    for k in (10, 50, 100, 200):
        if k > counts.max():
            continue
        retrieved = np.bincount(row, weights=pre * (rank < k), minlength=len(q)).astype(
            int
        )
        record("recall" + str(k), retrieved / np.maximum(1, total))
        record(
            "oracle" + str(k),
            IDEAL[np.minimum(10, retrieved)]
            / np.where(pos, IDEAL[np.minimum(10, total)], 1),
        )
    return result, ndcg
