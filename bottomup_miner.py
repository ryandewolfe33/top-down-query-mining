"""Bottom-up query mining with wildcards (importable version of `bottomup.ipynb`).

Start from the loosest queries and make them stricter. The set S of queries matching all
positives is closed downward, so a query that fails a positive is dropped together with
everything stricter. The maximal elements of S are the candidates; the negatives only
rank them afterwards.

Two searches are offered:
- `run_query_bfs()`: level-by-level BFS from the empty query (insert a wildcard anywhere,
  or replace a wildcard by a concrete symbol). Complete, but the number of live queries
  grows geometrically with the level, so it needs a `max_nodes` budget on long streams.
- `run_maximal_skeletons()`: grow concrete-letter skeletons bottom-up and keep the maximal
  ones that match every positive, then add the largest wildcard gaps that still match
  every positive. Only maximal skeletons are kept, so it is a heuristic (may miss a
  better query with a shorter skeleton).

Usage:
    miner = BottomUpMiner(positive_seqs, negative_seqs, names=names)
    result = miner.run(strategy="maximal-skeleton")
    miner.show(result.simplified)
"""

from miner_base import MiningResult, QueryMiner
from wildcard_query import (
    matches_skeleton,
    stricter_neighbors,
    to_gapped,
)


# ----------------------------------------------------------------- level-by-level search
def bottom_up(positives, alphabet, max_nodes=None, verbose=True):
    """Maximal queries matching all `positives`, found by BFS up the query poset.

    `positives` are `IndexedStream`s. Returns (maximal, complete, expanded) with flat queries.
    `complete` is False when `max_nodes` stopped the search; `maximal` then holds only the
    maximal queries found so far. Because the moves include inserting a wildcard at any
    position, every stricter query in S is reachable by a chain inside S, so "no stricter
    neighbor in S" is a global test and no extra descriptive filter is needed.
    """
    live = {}  # query -> does it match all positives?

    def is_live(q):
        if q not in live:
            live[q] = all(p.matches(q) for p in positives)
        return live[q]

    frontier = [()]
    visited = {()}
    maximal = []
    expanded = 0
    level = 0
    while frontier:
        level += 1
        next_frontier = []
        for q in frontier:
            if max_nodes is not None and expanded >= max_nodes:
                if verbose:
                    print(f"stopped by max_nodes={max_nodes} during level {level}")
                return maximal, False, expanded
            expanded += 1
            live_children = [c for c in stricter_neighbors(q, alphabet) if is_live(c)]
            if not live_children:
                maximal.append(q)
            for c in live_children:
                if c not in visited:
                    visited.add(c)
                    next_frontier.append(c)
        if verbose:
            print(f"level {level:3d}: {len(next_frontier):8d} live queries, "
                  f"{len(maximal):6d} maximal so far, {expanded:8d} expanded")
        frontier = next_frontier
    return maximal, True, expanded


# --------------------------------------------------------- skeleton first, wildcards after
def _skeleton_children(skeleton, alphabet):
    """Skeletons one concrete letter longer: insert any common letter at any position."""
    out = {}
    for i in range(len(skeleton) + 1):
        for a in alphabet:
            out[skeleton[:i] + (a,) + skeleton[i:]] = None
    return list(out)


def maximal_skeletons_bottom_up(positives, alphabet, max_nodes=None, verbose=True):
    """Maximal skeletons (concrete letters only) that match every positive, bottom-up.

    Grow a tree from the empty skeleton by inserting one common letter at a time, keeping
    only skeletons that are a subsequence of every positive. A branch stops where no
    longer skeleton still matches all positives; that skeleton is maximal. Negatives are
    not used here (a skeleton matching a negative may still give a correct query once
    wildcards are inserted). Returns (skeletons, complete, expanded); `complete` is False when
    `max_nodes` stopped the search.

    Only maximal skeletons are kept, so a shorter skeleton that matches fewer negatives
    after inserting wildcards can be missed: this makes the method a heuristic.
    """
    from functools import cache

    @cache
    def feasible(sk):
        return all(matches_skeleton(p, sk) for p in positives)

    frontier = [()]
    visited = {()}
    maximal = []
    expanded = 0
    complete = True
    while frontier:
        nxt = []
        for sk in frontier:
            if max_nodes is not None and expanded >= max_nodes:
                complete = False
                break
            expanded += 1
            live_children = [c for c in _skeleton_children(sk, alphabet)
                             if feasible(c)]
            if not live_children:  # cannot grow further and still match all positives
                maximal.append(sk)
            for c in live_children:
                if c not in visited:
                    visited.add(c)
                    nxt.append(c)
        if not complete:
            break
        frontier = nxt
    if verbose:
        print(f"bottom-up skeletons: {len(maximal)} maximal skeleton(s), {expanded} expanded")
    return maximal, complete, expanded


# --------------------------------------------------------------------------- the miner
class BottomUpMiner(QueryMiner):
    """Bottom-up search (see module docstring). Data handling is in `QueryMiner`."""

    _aliases = {"bfs": "direct", "levels": "direct", "query-bfs": "direct",
                "maximal-skeletons": "maximal-skeleton", "skeleton-first": "maximal-skeleton"}

    def _run(self, strategy):
        if strategy == "maximal-skeleton":
            return self._maximal_skeleton()
        if strategy != "direct":
            raise ValueError(f"unknown bottom-up strategy {strategy!r}")
        maximal, complete, expanded = bottom_up(self.positives, self.alphabet,
                                                 self.max_nodes, self.verbose)
        return self._result("Bottom-up / Direct", [to_gapped(q) for q in maximal],
                            complete, expanded)

    def _maximal_skeleton(self) -> MiningResult:
        """Maximal skeletons first, wildcards after (heuristic).

        Phase 1: grow skeletons of common letters bottom-up and keep the maximal ones
                 that match every positive (`maximal_skeletons_bottom_up`, positives only).
        Phase 2: for each skeleton insert the largest wildcard gaps that still match all
                 positives (`maximal_gaps`).
        Phase 3: rank by matched negatives and simplify (in `_result`).

        Only maximal skeletons are used, so a query with a shorter skeleton that matches
        fewer negatives can be missed; `best` is an upper bound, not guaranteed optimal.
        """
        skeletons, complete, expanded = maximal_skeletons_bottom_up(
            self.positives, self.alphabet, self.max_nodes, self.verbose)
        return self._finish_skeletons("Bottom-up / Maximal skeletons", skeletons,
                                      complete, expanded)

    def run_query_bfs(self):
        return self.run("direct")

    def run_maximal_skeletons(self):
        return self.run("maximal-skeleton")

    run_levels = run_query_bfs
    run_skeleton_first = run_maximal_skeletons
