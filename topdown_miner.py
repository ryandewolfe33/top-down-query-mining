"""Top-down query mining with wildcards (importable version of `topdown.ipynb`).

Start from the shortest positive stream and relax it one step at a time. Looser queries
match more streams, so along any relaxation path the matched negatives and the matched
positives never decrease:
- a state matching > `best` negatives (and everything looser) cannot win: prune;
- the first state on a path that matches all positives is an endpoint: relaxing it
  further only adds negatives.
States are expanded best-first (fewest matched negatives, then fewest unmatched
positives), so a good incumbent is found early.

Three strategies, selected in `run(strategy=...)`:
- "direct" (default): relax the whole query, letters and gaps together, one step at a time.
  Negatives prune once a first endpoint is known (`best`).
- "all-skeleton": allow non-maximal skeletons too, subject to pruning. Split the query into skeleton (concrete letters) and gaps. Start from the
  seed's common letters (e.g. `abcdabc`), drop letters, and for every skeleton that
  matches all positives put in the largest gaps directly (`maximal_gaps`) instead of
  relaxing one wildcard at a time. Uses negatives to prune. See `search_skeleton`.
- "maximal-skeleton": collect the maximal skeletons top-down using the positives only
  (drop letters until matching all positives, keep the ones no longer skeleton beats),
  then insert gaps, then rank by negatives. A heuristic: only maximal skeletons are kept.
  See `run_maximal_skeletons`.

Usage:
    miner = TopDownMiner(positive_seqs, negative_seqs, names=names, max_nodes=50_000)
    result = miner.run()                      # or miner.run(strategy="all-skeleton")
    miner.show(result.simplified)
"""

import heapq

from miner_base import MiningResult, QueryMiner
from wildcard_query import (
    STAR,
    count_matches_gapped,
    looser_gapped,
    matches_skeleton,
    maximal_gapped,
    to_gapped,
)


class TopDownMiner(QueryMiner):
    """Top-down search (see module docstring). Data handling is in `QueryMiner`."""

    @property
    def seed_raw(self):
        """The shortest positive stream."""
        return min(self.positive_seqs, key=len)

    @property
    def seed(self):
        """Shortest positive read as a query, symbols outside the common alphabet
        replaced by wildcards. Every query matching all positives is looser than it."""
        keep = set(self.alphabet)
        return tuple(s if s in keep else STAR for s in self.seed_raw)

    def _n_unmatched(self, state):
        return len(self.positives) - count_matches_gapped(self.positives, *state)

    def search(self):
        """Run the branch-and-bound search on the gap form.

        Returns (best, endpoints, complete, expanded); `endpoints` is a set of states
        that match all positives with exactly `best` matched negatives. They may still
        contain non-maximal states (see `run`). The search relaxes one step at a time on
        purpose: jumping along a single gap by binary search is not safe, because a
        positive may need two gaps to shrink together and the jump can skip a maximal
        query.
        """
        start = to_gapped(self.seed)
        counter = 0  # unique tie-breaker so heap entries never compare states
        def cost(state):
            if not self._prune:
                return 0  # rank endpoints against negatives only after traversal
            if self._cap == 0:
                return int(self._reject(state))
            return count_matches_gapped(self.negatives, *state)

        bound = self._cap if self._prune and self._cap is not None else float("inf")
        initial = cost(start)
        if initial > bound:
            if self._cap != 0:
                self._pruned += 1
            return float("inf"), set(), True, 0
        heap = [(initial, self._n_unmatched(start), counter, start)]
        visited = {start}
        best = bound
        endpoints = set()
        expanded = 0
        while heap:
            neg, unmatched, _, state = heapq.heappop(heap)
            if neg > best:
                self._pruned += 1 + len(heap)
                break  # heap is ordered by negative count
            if self.max_nodes is not None and expanded >= self.max_nodes:
                if self.verbose:
                    print(f"stopped by max_nodes={self.max_nodes}")
                return best, endpoints, False, expanded
            expanded += 1
            if unmatched == 0:  # endpoint: matches all positives
                if neg < best:
                    best, endpoints = neg, {state}
                else:
                    endpoints.add(state)
                continue
            for c in looser_gapped(*state):
                if c in visited:
                    continue
                visited.add(c)
                c_neg = cost(c)
                if c_neg > best:
                    if self._cap != 0:
                        self._pruned += 1
                    continue
                counter += 1
                heapq.heappush(heap, (c_neg, self._n_unmatched(c), counter, c))
            if self.verbose and expanded % 200 == 0:
                print(f"expanded {expanded:7d} | best = {best} | heap {len(heap)}")
        if self.verbose:
            print(f"finished: expanded {expanded}, best = {best}, "
                  f"{len(endpoints)} endpoint(s) reach it")
        return best, endpoints, True, expanded

    def search_skeleton(self, *, max_neg=None):
        """Return scores, completion and total processed states."""
        found, complete, sk, gaps = self._search_skeleton(max_neg)
        return found, complete, sk + gaps

    def _search_skeleton(self, max_neg):
        """Skeleton strategy: drop letters from the seed's common letters, gaps in one step.

        A state is a subset E of the positions of the seed's common letters (the shortest
        positive with every other event a wildcard). Its skeleton is the letters at E, and
        its seed query keeps those letters and the exact distances between them. Every
        query matching all positives is below the seed query of some E, and dropping a
        letter from E turns a letter into a wildcard, which only matches more negatives.
        So the negatives matched by the seed query of E are a lower bound for E and for
        every subset of it, and that is what prunes.

        Best-first by that lower bound. If the skeleton of E matches all positives, the
        strictest gaps it allows are computed directly (`maximal_gaps`, starting from the
        seed query's gaps) and scored on the negatives. Then the children of E (one letter
        dropped) are queued, unless their lower bound already exceeds `best`.

        Returns (found, complete, expanded, gap_count). `found` maps (skeleton, gaps) -> matched
        negatives for every query evaluated, `expanded` is the number of subsets popped.
        `max_nodes` bounds the sum of both counts; `complete` is False when it stopped the search.
        """
        raw = self.seed_raw
        n = len(raw)
        common = set(self.alphabet)
        root = tuple(i for i, s in enumerate(raw) if s in common)

        def seed_query(E):
            """Gap form of the seed with only the positions in E concrete."""
            gaps, prev = [], -1
            for i in E:
                gaps.append(i - prev - 1)
                prev = i
            gaps.append(n - 1 - prev)
            return tuple(raw[i] for i in E), tuple(gaps)

        counter = 0  # unique tie-breaker so heap entries never compare tuples of positions
        def lower_bound(positions):
            if not self._prune:
                return 0
            return count_matches_gapped(self.negatives, *seed_query(positions))

        heap = [(lower_bound(root), counter, root)]
        visited = {root}
        # `best` doubles as the pruning bound: a state (and its subsets) is dropped once
        # its matched-negative lower bound exceeds `best`. `max_neg` caps it from the
        # start, so anything matching more than `max_neg` negatives is pruned immediately;
        # max_neg=0 keeps only zero-negative queries (and may return nothing).
        best = float("inf") if max_neg is None else max_neg
        found = {}
        gap_count = 0
        expanded = 0
        complete = True
        while heap:
            lower, _, E = heapq.heappop(heap)
            if lower > best:
                self._pruned += 1 + len(heap)
                break  # popped lower bounds never decrease, so nothing left can win
            if self.max_nodes is not None and expanded + gap_count >= self.max_nodes:
                complete = False
                if self.verbose:
                    print(f"stopped by max_nodes={self.max_nodes}")
                break
            expanded += 1
            skeleton, caps = seed_query(E)
            if all(matches_skeleton(p, skeleton) for p in self.positives):
                vectors, ok, count = self._gaps(skeleton, expanded + gap_count, [caps])
                gap_count += count
                for gaps in vectors:
                    if not self._prune:
                        found[(skeleton, gaps)] = 0  # defer scoring to _result
                        continue
                    n_neg = count_matches_gapped(self.negatives, skeleton, gaps)
                    if max_neg is not None and n_neg > max_neg:
                        continue  # over the cap: not an acceptable result
                    found[(skeleton, gaps)] = n_neg
                    best = min(best, n_neg)
                if not ok:
                    complete = False
                    break
            for j in range(len(E)):
                child = E[:j] + E[j + 1:]
                if child in visited:
                    continue
                visited.add(child)
                child_lower = lower_bound(child)
                if child_lower > best:
                    self._pruned += 1
                    continue
                counter += 1
                heapq.heappush(heap, (child_lower, counter, child))
        if self.verbose:
            print(f"skeleton search: {expanded} of {2 ** len(root)} letter subsets evaluated, "
                  f"best = {best}")
        return found, complete, expanded, gap_count

    def maximal_skeletons_top_down(self, prune_at_maximal=True):
        """Return maximal common skeletons, completion and processed state count.

        Every proper subsequence of a feasible skeleton is non-maximal.
        Disable pruning only to compare with exhaustive traversal.
        """
        root = tuple(s for s in self.seed if s != STAR)

        def feasible(sk):
            return all(matches_skeleton(p, sk) for p in self.positives)

        def is_maximal(sk):
            return not any(feasible(sk[:i] + (a,) + sk[i:])
                           for i in range(len(sk) + 1) for a in self.alphabet)

        # Positions matter only in the separate, gap-aware search_skeleton.
        stack = [root]
        visited = {root}
        maximal = []
        expanded = 0
        while stack:
            if self.max_nodes is not None and expanded >= self.max_nodes:
                return maximal, False, expanded
            sk = stack.pop()
            expanded += 1
            if feasible(sk):
                if is_maximal(sk):
                    maximal.append(sk)
                if prune_at_maximal:
                    continue
            for j in range(len(sk)):
                child = sk[:j] + sk[j + 1:]
                if child not in visited:
                    visited.add(child)
                    stack.append(child)
        return maximal, True, expanded

    _top_down = True
    _stop_at_maximal = True
    _aliases = {"best-first": "direct", "query-relaxation": "direct", "relax": "direct",
                "maximal-skeletons": "maximal-skeleton", "skeleton-maximal": "maximal-skeleton",
                "skeleton-branch-and-bound": "all-skeleton", "skeleton": "all-skeleton"}

    def run_maximal_skeletons(self, prune_at_maximal=True) -> MiningResult:
        from copy import copy
        worker = copy(self)
        worker._stop_at_maximal = prune_at_maximal
        return worker.run("maximal-skeleton")

    run_skeleton_maximal = run_maximal_skeletons

    def _run(self, strategy):
        if strategy == "maximal-skeleton":
            return self._finish_skeletons(
                "Top-down / Maximal skeletons", *self.maximal_skeletons_top_down(self._stop_at_maximal)
            )
        if strategy == "direct":
            _, endpoints, complete, expanded = self.search()
            return self._result("Top-down / Direct", maximal_gapped(endpoints), complete, expanded)
        if strategy == "all-skeleton":
            found, complete, expanded, gap_count = self._search_skeleton(self._cap)
            best = min(found.values(), default=float("inf"))
            states = maximal_gapped([s for s, n in found.items() if n == best])
            return self._result("Top-down / All skeletons", states, complete,
                                expanded + gap_count, expanded, gap_count)
        raise ValueError(f"unknown top-down strategy {strategy!r}")
