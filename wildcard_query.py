"""Wildcard queries over event streams: the operations the miners are built from.

A query is a sequence over the stream alphabet plus the wildcard `STAR`, which matches
exactly one stream symbol. This module has no search and no data handling, only functions
on streams and queries:

- matching (`IndexedStream`),
- the strictness order (`maximal_queries`) and the one-step moves in it
  (`stricter_neighbors`, `looser_gapped`),
- the gap form of a query (`to_gapped`, `from_gapped`, `matches_gapped`, ...),
- `maximal_gaps`, the strictest gaps a fixed skeleton allows (with its helpers), and
- `simplify_gaps`, which shortens a query without changing what it matches.

Gap form: a query is `(skeleton, gaps)`. `skeleton` holds the concrete symbols and
`gaps[i]` is the number of wildcards before `skeleton[i]`; the last entry of `gaps` is the
number of wildcards after the final symbol. So `* a * * b` is `(("a", "b"), (1, 2, 0))`.
"""

from bisect import bisect_left
from collections import defaultdict

STAR = "*"  # wildcard: matches exactly one stream symbol; never a stream symbol itself


# --------------------------------------------------------------------------- matching
class IndexedStream:
    """An event stream with a per-symbol position index for fast matching."""

    evaluations = None  # enabled only on per-run copies of dataset streams

    def __init__(self, seq):
        self.n = len(seq)
        self.positions = defaultdict(list)
        for i, sym in enumerate(seq):
            self.positions[sym].append(i)

    def matches(self, query):
        """`stream |= query` for a flat query (wildcards as `STAR` entries).

        Greedy left to right: a concrete symbol jumps to its next occurrence (binary
        search), a wildcard takes the next position. The earliest position is always the
        best one, because it leaves the longest suffix for the rest of the query.
        """
        if self.evaluations is not None:
            self.evaluations += 1
        pos = 0  # next free stream position
        for sym in query:
            if sym == STAR:
                pos += 1
            else:
                occurrences = self.positions.get(sym)
                if not occurrences:
                    return False
                k = bisect_left(occurrences, pos)
                if k == len(occurrences):
                    return False
                pos = occurrences[k] + 1
            if pos > self.n:
                return False
        return True


# ------------------------------------------------------------------ strictness order
def maximal_queries(queries):
    """Keep the flat queries that no other query in the collection is stricter than.

    `q'` is stricter than `q` iff every stream matching `q'` also matches `q`. That is
    decided syntactically: `q` must match `q'` read as a stream (a wildcard of `q`
    absorbs any one symbol of `q'`, a concrete symbol only the same symbol).
    """
    queries = list(dict.fromkeys(queries))
    as_streams = [IndexedStream(q) for q in queries]
    keep = []
    for i, q in enumerate(queries):
        dominated = any(
            j != i and len(queries[j]) >= len(q) and as_streams[j].matches(q)
            for j in range(len(queries))
        )
        if not dominated:
            keep.append(q)
    return keep

# This is only for Bottom Up.
def stricter_neighbors(query, alphabet):
    """Flat queries one step stricter than `query`: insert a wildcard anywhere, or
    replace a wildcard by a concrete symbol."""
    out = {}
    for i in range(len(query) + 1):
        out[query[:i] + (STAR,) + query[i:]] = None
    for i, sym in enumerate(query):
        if sym == STAR:
            for a in alphabet:
                out[query[:i] + (a,) + query[i + 1:]] = None
    return list(out)


# --------------------------------------------------------------------------- gap form
def to_gapped(query):
    """Flat query -> (skeleton, gaps)."""
    skeleton, gaps, run = [], [], 0
    for s in query:
        if s == STAR:
            run += 1
        else:
            skeleton.append(s)
            gaps.append(run)
            run = 0
    gaps.append(run)
    return tuple(skeleton), tuple(gaps)


def from_gapped(skeleton, gaps):
    """(skeleton, gaps) -> flat query."""
    out = [STAR] * gaps[0]
    for sym, g in zip(skeleton, gaps[1:]):
        out.append(sym)
        out.extend([STAR] * g)
    return tuple(out)


def render_gapped(skeleton, gaps, names=None):
    """Readable gap form, e.g. `cmd.exe *{25} conhost.exe`."""
    names = names or {}

    def stars(g):
        return "*" if g == 1 else f"*{{{g}}}"

    parts = [stars(gaps[0])] if gaps[0] else []
    for sym, g in zip(skeleton, gaps[1:]):
        parts.append(str(names.get(sym, sym)))
        if g:
            parts.append(stars(g))
    return " ".join(parts) or "<empty>"


def matches_gapped(stream, skeleton, gaps):
    """Same answer as `stream.matches(from_gapped(skeleton, gaps))`, one step per symbol."""
    if stream.evaluations is not None:
        stream.evaluations += 1
    pos = gaps[0]
    if pos > stream.n:
        return False
    for sym, g in zip(skeleton, gaps[1:]):
        occurrences = stream.positions.get(sym)
        if not occurrences:
            return False
        k = bisect_left(occurrences, pos)
        if k == len(occurrences):
            return False
        pos = occurrences[k] + 1 + g  # the symbol, then the g wildcards after it
        if pos > stream.n:
            return False
    return True


def count_matches_gapped(streams, skeleton, gaps):
    return sum(1 for s in streams if matches_gapped(s, skeleton, gaps))


def looser_gapped(skeleton, gaps):
    """States one relaxation step looser than (skeleton, gaps): delete one wildcard, or
    replace a concrete symbol by a wildcard (its two neighboring gaps merge into
    `g_left + 1 + g_right`)."""
    out = []
    for i, g in enumerate(gaps):
        if g > 0:
            out.append((skeleton, gaps[:i] + (g - 1,) + gaps[i + 1:]))
    for j in range(len(skeleton)):
        merged = gaps[j] + 1 + gaps[j + 1]
        out.append((skeleton[:j] + skeleton[j + 1:], gaps[:j] + (merged,) + gaps[j + 2:]))
    return out


def maximal_gapped(states):
    """`maximal_queries` for (skeleton, gaps) states."""
    flat = maximal_queries([from_gapped(sk, g) for sk, g in states])
    return [to_gapped(q) for q in flat]


# ------------------------------------------------- largest gaps for a fixed skeleton
def matches_skeleton(stream, skeleton):
    """`skeleton` (no wildcards) occurs in `stream` as a subsequence."""
    return matches_gapped(stream, skeleton, (0,) * (len(skeleton) + 1))


def pareto_maximal(vectors):
    """Keep the vectors that no other vector dominates (componentwise >=)."""
    vectors = list(dict.fromkeys(vectors))
    return [
        v for v in vectors
        if not any(w != v and all(a <= b for a, b in zip(v, w)) for w in vectors)
    ]


def embedding_caps(stream, skeleton):
    """Largest gaps allowed by each embedding of `skeleton` in `stream` (Pareto-maximal).

    For an embedding at positions p_1 < ... < p_k the caps are
    (p_1, p_2 - p_1 - 1, ..., n - 1 - p_k); for the empty skeleton just (n,).
    """
    n = stream.n
    found = []

    def extend(i, prev, caps):
        if i == len(skeleton):
            found.append(tuple(caps) + (n - 1 - prev,))
            return
        for pos in stream.positions.get(skeleton[i], ()):
            if pos > prev:
                extend(i + 1, pos, caps + [pos - prev - 1])

    extend(0, -1, [])
    # Distinct embeddings give distinct vectors with equal sum n - len(skeleton).
    # None can dominate another.
    return found


def maximal_gaps(skeleton, positives, max_nodes=None, starts=None):
    """All maximal gap vectors g such that (skeleton, g) matches every positive.

    With a fixed skeleton a larger gap is a stricter query, so these are the queries with
    the fewest matched negatives. Every feasible gap vector lies below the caps of some
    embedding of the skeleton in the shortest positive (`starts`, by default all of them).
    The search starts at each cap and removes one wildcard at a time until all positives
    match. A matching vector is not relaxed further (looser vectors are not maximal).
    Returns (vectors, complete).
    """
    vectors, complete, _ = search_gaps(skeleton, positives, max_nodes, starts)
    return vectors, complete


def search_gaps(skeleton, positives, max_nodes=None, starts=None, *, reject=None):
    """Like maximal_gaps, also returning the number of gap states processed."""
    if max_nodes == 0:
        return [], False, 0
    if starts is None:
        starts = embedding_caps(min(positives, key=lambda p: p.n), skeleton)
    stack = []
    visited = set()

    def push(vector):
        if vector not in visited:
            visited.add(vector)
            if reject is None or not reject((skeleton, vector)):
                stack.append(vector)

    for vector in starts:
        push(vector)
    hits = []
    expanded = 0
    while stack:
        if max_nodes is not None and expanded >= max_nodes:
            return pareto_maximal(hits), False, expanded
        expanded += 1
        gaps = stack.pop()
        if all(matches_gapped(p, skeleton, gaps) for p in positives):
            hits.append(gaps)
            continue
        for i, g in enumerate(gaps):
            if g > 0:
                child = gaps[:i] + (g - 1,) + gaps[i + 1:]
                push(child)
    return pareto_maximal(hits), True, expanded


def simplify_gaps(skeleton, gaps, positives, negatives):
    """Shrink every gap (binary search) while the matched negatives stay the same.

    A maximal query has the largest gaps the positives allow, and many of those wildcards
    only make it stricter without keeping any negative out. With every other gap fixed, a
    smaller gap only adds matches, so "same number of matched negatives" means "same
    set", and that predicate is false below some threshold and true from it upward.

    Gaps are processed left to right against the already shrunk earlier gaps, so the
    result is a local minimum, not necessarily the global minimum total length. It matches
    the same streams on this data but is no longer the strictest query: on unseen streams
    it may match more.
    """
    assert all(matches_gapped(p, skeleton, gaps) for p in positives), \
        "simplify_gaps expects a query that matches all positives"
    target = count_matches_gapped(negatives, skeleton, gaps)
    gaps = list(gaps)
    for i in range(len(gaps)):
        lo, hi = 0, gaps[i]  # invariant: gap `hi` keeps the matched negatives unchanged
        while lo < hi:
            mid = (lo + hi) // 2
            gaps[i] = mid
            if count_matches_gapped(negatives, skeleton, tuple(gaps)) == target:
                hi = mid
            else:
                lo = mid + 1
        gaps[i] = lo
    return skeleton, tuple(gaps)
