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
QUERY_RECORD = np.dtype([(name, "i4") for name in FIELDS])
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, DISCOUNT.cumsum()]


def read(prefix):
    queries = np.fromfile(f"{prefix}.q", dtype=QUERY_RECORD).view(np.recarray)
    count = queries.n.sum()
    if count:
        pairs = np.memmap(f"{prefix}.x", dtype=WIDE_PAIR, mode="r")
    else:
        pairs = np.empty(0, dtype=WIDE_PAIR)
    assert count == len(pairs)
    return queries, pairs


def order(q, pairs, scores=None):
    if scores is None:
        return np.arange(len(pairs))
    query_index = np.repeat(np.arange(len(q)), q.n)
    return np.lexsort((pairs["item"], -scores, query_index))


def metrics(q, pairs, scores=None):
    counts = q.n
    query_index = np.repeat(np.arange(len(q)), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    rank = np.arange(len(query_index)) - starts
    ranked_index = order(q, pairs, scores)
    top_ten = rank < 10
    hits = np.zeros((len(q), 10))

    # Повторный кандидат сохраняет позицию, но не засчитывается как попадание.
    def unique_hits(index):
        labels = pairs["y"][index].copy()
        positive = np.flatnonzero(labels)
        items = pairs["item"][index[positive]].astype(np.uint32)
        keys = (query_index[positive] << 32) + items
        _, first = np.unique(keys, return_index=True)
        labels[positive] = 0
        labels[positive[first]] = 1
        return labels

    retrieved_hits = unique_hits(np.arange(len(query_index)))
    ranked_hits = unique_hits(ranked_index) if scores is not None else retrieved_hits
    top_queries = query_index[top_ten]
    top_items = pairs["item"][ranked_index[top_ten]]
    hits[top_queries, rank[top_ten]] = ranked_hits[top_ten]
    keys = (top_queries << 32) + top_items.astype(np.uint32)
    violations = len(keys) - len(np.unique(keys))
    if "anchor" in q.dtype.names:
        violations += int((top_items == q.anchor[top_queries]).sum())
    total = q.truth
    pos = total > 0
    result = {
        "queries": len(q),
        "positive": int(pos.sum()),
        "targets": int(total.sum()),
        "short": int((counts < 10).sum()),
        "coverage": len(np.unique(top_items)),
        "violations": violations,
    }

    def record(name, values):
        result[name] = float(values[pos].mean()) if pos.any() else 0
        result[name + "_all"] = float(values.mean())

    for k in (1, 5, 10):
        ndcg = (hits[:, :k] * DISCOUNT[:k]).sum(1) / np.where(
            pos, IDEAL[np.minimum(total, k)], 1
        )
        record("ndcg" + str(k), ndcg)
    record("hit10", hits.any(1))
    for k in (10, 50, 100, 200):
        if k > counts.max():
            continue
        retrieved = np.bincount(
            query_index, weights=retrieved_hits * (rank < k), minlength=len(q)
        ).astype(int)
        record("recall" + str(k), retrieved / np.maximum(1, total))
        record(
            "oracle" + str(k),
            IDEAL[np.minimum(10, retrieved)]
            / np.where(pos, IDEAL[np.minimum(10, total)], 1),
        )
    return result, ndcg
