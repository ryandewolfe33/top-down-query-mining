"""Shared base of the query miners: the data and everything that does not depend on the
search direction.

`QueryMiner` holds the positive and negative streams (raw and indexed), the symbol names,
the common alphabet, and the budget/verbosity settings. It also turns the maximal queries
a search found into a `MiningResult` (ranked by matched negatives, best ones simplified)
and prints queries. Subclasses implement `_run()`:

- `topdown_miner.TopDownMiner`
- `bottomup_miner.BottomUpMiner`

Task: find queries that match every positive stream and as few negative streams as
possible. `best == 0` means a correct query exists; otherwise `best` is the best-effort
optimum.
"""

import json
from copy import copy
from dataclasses import dataclass, field
from functools import cached_property

from wildcard_query import (
    IndexedStream, matches_gapped,
    maximal_gapped,
    search_gaps,
    count_matches_gapped,
    render_gapped,
    simplify_gaps,
)


@dataclass
class MiningResult:
    """Outcome of a search.

    method:      which search produced it, e.g. "Top-down / Direct" or "Bottom-up / Direct".
    best:        fewest matched negatives among the maximal queries found (infinity if
                 none was reached). Only an upper bound on the optimum when `complete`
                 is False, or for searches that may skip queries by design.
    complete:    False when `max_nodes` stopped the search.
    maximal:     the maximal queries (gap form) that reach `best`.
    ranked:      every maximal query found, as (matched negatives, state), fewest
                 negatives first and longer queries first on ties.
    simplified:  `maximal` with every gap shrunk by `simplify_gaps`, same order.
    expanded:    total search states processed, including feasible endpoints.
    exact:       whether the strategy is exact given a sufficient budget.
    pruned:      distinct pending or generated states rejected by negative bounds.
    match_evaluations: stream tests during search and ranking, or None if disabled.
    """
    method: str
    best: float
    complete: bool
    maximal: list = field(default_factory=list)
    ranked: list = field(default_factory=list)
    simplified: list = field(default_factory=list)
    expanded: int | None = None
    skeleton_expanded: int = 0
    gap_expanded: int = 0
    exact: bool = True
    match_evaluations: int | None = field(default=None, compare=False)
    pruned: int = 0

    @property
    def optimality_guaranteed(self):
        """A completed exact search certifies its result under the requested cap."""
        return self.complete and self.exact

    @property
    def total_expanded(self):
        return self.expanded


class QueryMiner:
    """Data and reporting shared by the top-down and bottom-up miners."""

    def __init__(self, positives, negatives, names=None, max_nodes=None, verbose=True):
        """`positives` / `negatives`: lists of symbol sequences (any hashable symbols,
        but not `STAR`). `names` optionally maps symbols to labels for printing.
        `max_nodes` bounds the search; when it triggers, `complete` is False.
        """
        positives = [tuple(s) for s in positives]
        negatives = [tuple(s) for s in negatives]
        if not positives:
            raise ValueError("need at least one positive stream")
        self.positive_seqs = positives
        self.negative_seqs = negatives
        self.positives = [IndexedStream(s) for s in positives]
        self.negatives = [IndexedStream(s) for s in negatives]
        self.names = names or {}
        self.max_nodes = max_nodes
        self.verbose = verbose

    @classmethod
    def from_files(cls, directory=".", **kwargs):
        """Load the real data: `sequences.npz` (one stream per process tree, symbols are
        process-name ids), `has_redteam.npy` (marks the positive trees) and
        `process_name_hash.json` (name -> id). Extra keyword arguments go to `__init__`.
        """
        import numpy as np  # only needed here

        with np.load(f"{directory}/sequences.npz") as data:
            sequences = [data[k].tolist() for k in data.files]
        is_positive = np.load(f"{directory}/has_redteam.npy")
        with open(f"{directory}/process_name_hash.json") as f:
            name_to_id = json.load(f)
        names = {i: (name or "<root>") for name, i in name_to_id.items()}
        positives = [s for s, r in zip(sequences, is_positive) if r]
        negatives = [s for s, r in zip(sequences, is_positive) if not r]
        return cls(positives, negatives, names=names, **kwargs)

    # ----- data
    @cached_property
    def alphabet(self):
        """Symbols occurring in every positive. A concrete symbol missing from some
        positive cannot occur in a query that matches all positives."""
        common = set(self.positive_seqs[0])
        for seq in self.positive_seqs[1:]:
            common &= set(seq)
        return sorted(common)

    def n_matched(self, state):
        """(matched positives, matched negatives) of a gap-form state."""
        return (count_matches_gapped(self.positives, *state),
                count_matches_gapped(self.negatives, *state))

    # ----- search interface
    _aliases = {}
    _top_down = False
    _cap = None
    _prune = True
    _pruned = 0

    def run(self, strategy=None, *, negative_pruning=None, max_neg=None,
            simplify=True, count_matches=False, method=None) -> MiningResult:
        """Run direct (default), maximal-skeleton, or top-down all-skeleton.

        method is a legacy alias. max_neg limits final cost even without
        pruning. Zero requests strict separation. Negative pruning defaults
        to top-down only. Maximal-skeleton can prune gaps with a fixed cap.
        Counting excludes simplification and query-to-query comparisons.
        simplify=False leaves result.simplified empty.
        """
        strategy = self._aliases.get(strategy, strategy)
        method = self._aliases.get(method, method)
        if method is not None:
            if strategy is not None and method != strategy:
                raise ValueError("conflicting method and strategy")
            strategy = method
        if strategy is None:
            strategy = "direct"
        if max_neg is not None and (type(max_neg) is not int or max_neg < 0):
            raise ValueError("max_neg must be a nonnegative integer or None")
        if negative_pruning and not self._top_down:
            raise ValueError("negative pruning requires top-down search")
        # Keep options local to this run while sharing the position indexes.
        _ = self.alphabet
        worker = copy(self)
        worker._prune = self._top_down if negative_pruning is None else negative_pruning
        worker._cap = max_neg
        if count_matches:
            worker.positives = list(map(copy, self.positives))
            worker.negatives = list(map(copy, self.negatives))
            for stream in worker.positives + worker.negatives:
                stream.evaluations = 0
        result = worker._run(strategy)
        result.pruned = worker._pruned
        if count_matches:
            result.match_evaluations = sum(s.evaluations for s in worker.positives + worker.negatives)
        if simplify:
            result.simplified = [simplify_gaps(sk, g, self.positives, self.negatives)
                                 for sk, g in result.maximal]
        return result

    def _run(self, strategy):
        raise NotImplementedError

    def _reject(self, state):
        hits = 0
        for stream in self.negatives:
            if matches_gapped(stream, *state):
                hits += 1
                if hits > self._cap:
                    self._pruned += 1
                    return True
        return False

    def _gaps(self, skeleton, used, starts=None):
        remaining = None if self.max_nodes is None else self.max_nodes - used
        reject = self._reject if self._prune and self._cap is not None else None
        return search_gaps(skeleton, self.positives, remaining, starts, reject=reject)

    def _finish_skeletons(self, method, skeletons, complete, expanded):
        """Both maximal-skeleton strategies share one budget across both phases."""
        states = []
        gap_count = 0
        for sk in sorted(skeletons):
            vectors, ok, count = self._gaps(sk, expanded + gap_count)
            gap_count += count
            states.extend((sk, g) for g in vectors)
            if not ok:
                complete = False
                break
        if self.verbose:
            print(f"{method}: {expanded} skeleton states, {gap_count} gap states")
        return self._result(method, maximal_gapped(states), complete,
                            expanded + gap_count, expanded, gap_count, exact=False)

    def _result(self, method, states, complete, expanded=None,
                skeleton_expanded=0, gap_expanded=0, *, exact=True):
        """Rank maximal states before optional simplification."""
        ranked = sorted(
            ((count_matches_gapped(self.negatives, sk, g), (sk, g)) for sk, g in states),
            key=lambda t: (t[0], -(len(t[1][0]) + sum(t[1][1]))),
        )
        if self._cap is not None:
            ranked = [item for item in ranked if item[0] <= self._cap]
        best = ranked[0][0] if ranked else float("inf")
        maximal = [state for n, state in ranked if n == best]
        return MiningResult(method, best, complete, maximal, ranked, [], expanded,
                            skeleton_expanded, gap_expanded, exact=exact)

    # ----- reporting
    def render(self, state):
        return render_gapped(*state, names=self.names)

    def show(self, states, limit=10):
        for state in list(states)[:limit]:
            n_pos, n_neg = self.n_matched(state)
            sk, gaps = state
            print(f"{n_neg:3d}/{len(self.negatives)} negatives, "
                  f"{n_pos}/{len(self.positives)} positives  "
                  f"len={len(sk) + sum(gaps):3d}  {self.render(state)}")
        if len(states) > limit:
            print(f"... {len(states) - limit} more")
