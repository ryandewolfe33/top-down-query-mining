import numpy as np
from itertools import combinations

ALPHABET = list("abcdefghij")
TOP = "abcdefghij"

## Copied from AI response to google search (gemini?)
def models(e: str, q: str) -> bool:
    # q for query, e for event
    i, j = 0, 0
    while i < len(q) and j < len(e):
        if q[i] == e[j] or q[i] == "*":
            i += 1
        j += 1
    return i == len(q)


def parents(query):
    for i in range(len(query)):
        if query[i] == "*":
            yield query[:i] + query[i+1:]
        else:
            yield query[:i] + "*" + query[i+1:]

def children(query):
    for i in range(len(query)):
        if query[i] == "*":
            for a in ALPHABET:
                c = query[:i] + a + query[i+1:]
                if models(TOP, c):
                    yield c
    for i in range(len(query)):
        c = query[:i] + "*" + query[i:]
        if models(TOP, c):
            yield c


def get_all_vertices():
    vertices = set()
    to_process = {TOP}

    while len(to_process) > 0:
        process = to_process.pop()
        vertices.add(process)
        for parent in parents(process):
            if parent not in vertices:
                to_process.add(parent)

    return vertices


def synthetic_sample(
    answer_length,
    negative_length,
    negative_prop,
    rng = None,
):
    """Sample 2 answers from the sub-poset of ABCDEFGHIJH
    and a set of postive and negative queries. The search
    should start at ABCDEFGHIJ even if some of the postive
    queries are shorter. Parameters control the depth of 
    answers, depth of negative examples, and the number of
    negative examples provided.
    
    Parameters
    ----------
    answer_length: int
        Requested length of the answers to the query
        mining problem. At least to queries in the
        solution will have this length. Higher lengths
        should favour top-down.
    
    negative_length: int
        Layer at which negative queries are taken. No effect
        if it is lower than the answer length. Higher values
        should favour top-down.
    
    negative_prop: float
        Proportion of the queries at the negative layer
        (not including those essential to find the answers)
        to sample for the negative set. High values should
        favour top-down.
    
    rng: np.random.Generator | None
        Source of randomness, pass for reproducible results.
    
    Returns:
    a: set
        Sampled answer queries.

    p: set
        Set of postivie queries.

    n: set
        Set of negative queries.
    """
    if rng is None:
        rng = np.random.default_rng()
    all_queries = get_all_vertices()
    possible_answers = list(filter(lambda q: len(q) == answer_length and "*" not in q, all_queries))
    a1 = rng.choice(possible_answers)
    a1_set = set(a1)
    intersection_size = 0
    n_unused = len(ALPHABET) - answer_length
    if n_unused < answer_length:
        intersection_size = len(ALPHABET) - 2*n_unused
    possible_answers = list(filter(lambda q: len(a1_set.intersection(set(q))) == intersection_size, possible_answers))
    a2 = rng.choice(possible_answers)
    a = {a1, a2}

    # interleave a1 and a2 in all ways to make the postive set
    # to ensure a1 and a2 are the longest common subsequences
    # Gentle modification from AI response from a google search
    p = set()
    l = len(a1) + len(a2)
    # Choose which indices in the combined length (m + n) will hold characters from s1
    for i1 in combinations(range(l), len(a1)):
        result = np.empty(l, dtype='<U1')
        i1 = np.array(i1)
        i1.sort()
        i2 = np.setdiff1d(np.arange(l), i1, assume_unique=True)
        result[i1] = np.array(list(a1))
        result[i2] = np.array(list(a2))
        p.add("".join(result))

    # sample negative sets
    n = set()
    possible_negatives = list(filter(lambda q: len(q) == negative_length and "*" not in q and not models(q, a1) and not models(q, a2), all_queries))
    n_negatives = int(len(possible_negatives) * negative_prop)
    if n_negatives > 0:
        n = set(rng.choice(possible_negatives, size=n_negatives, replace=False))

    return a, frozenset(p), frozenset(n)


def synthetic_sample_single(
    answer_length,
    k,
    n_positives=30,
    n_negatives=30,
    alphabet_size=100,
    rng=None,
    max_tries=100000,
    as_tokens=False,
):
    """Sample a single hidden answer with length-controlled positives
    and as many (or as few) negatives as requested.

    This matches the "one hidden answer" setup: the answer is a string of
    ``answer_length`` distinct symbols drawn from an alphabet of size
    ``alphabet_size``. Every positive is the answer with ``k`` random symbols
    inserted, so each positive has length ``answer_length + k`` and the answer
    is a subsequence of it. Every negative is a random string of length
    ``answer_length + k`` that the answer does NOT match (is not a subsequence
    of). The data is therefore separable: the answer matches all positives and
    no negative.

    Parameters
    ----------
    answer_length: int
        Length L of the hidden answer (number of distinct symbols).

    k: int
        Number of random symbols inserted into the answer to build each
        positive. Every positive and every negative has length L + k.

    n_positives: int
        Number of positive examples to generate. Positives are sampled without
        replacement from the set of distinct length-(L+k) supersequences of the
        answer. If fewer distinct positives exist than requested, all of them
        are returned.

    n_negatives: int | None
        Number of negative examples to generate. Pass ``None`` (or a very large
        number) together with a modest alphabet/length to get "as many as
        possible": generation stops when ``max_tries`` is exhausted.

    alphabet_size: int
        Size of the symbol alphabet. Symbols are integers 0..alphabet_size-1
        rendered as strings so the length is unambiguous even past 26 symbols.

    rng: np.random.Generator | None
        Source of randomness, pass for reproducible results.

    max_tries: int
        Safety cap on rejection-sampling attempts for both positives and
        negatives, so the function always terminates.

    Returns
    -------
    answer: str
        The single hidden answer (symbols joined by comma, see note below).

    p: set
        Set of positive strings, each of length L + k.

    n: set
        Set of negative strings, each of length L + k.

    Notes
    -----
    Symbols are joined with "," so that multi-digit symbol ids stay readable
    (e.g. "3,17,2"). ``models`` here compares symbol-by-symbol on the split
    token lists, not character-by-character, so a 100-symbol alphabet works.
    """
    if rng is None:
        rng = np.random.default_rng()

    length = answer_length + k
    symbols = np.arange(alphabet_size)

    # --- single hidden answer: L distinct symbols ---
    answer_tokens = list(rng.choice(symbols, size=answer_length, replace=False))

    def models_tokens(query_tokens, event_tokens):
        # is query_tokens a subsequence of event_tokens
        i, j = 0, 0
        while i < len(query_tokens) and j < len(event_tokens):
            if query_tokens[i] == event_tokens[j]:
                i += 1
            j += 1
        return i == len(query_tokens)

    def encode(tokens):
        return ",".join(str(int(t)) for t in tokens)

    answer = encode(answer_tokens)

    # --- positives: answer with k random symbols inserted ---
    p = set()
    tries = 0
    while len(p) < n_positives and tries < max_tries:
        tries += 1
        tokens = list(answer_tokens)
        for _ in range(k):
            pos = rng.integers(0, len(tokens) + 1)
            sym = int(rng.choice(symbols))
            tokens.insert(pos, sym)
        # answer is a subsequence of tokens by construction
        p.add(encode(tokens))

    # --- negatives: random length-(L+k) strings not matched by the answer ---
    n = set()
    target_neg = float("inf") if n_negatives is None else n_negatives
    tries = 0
    while len(n) < target_neg and tries < max_tries:
        tries += 1
        tokens = [int(s) for s in rng.choice(symbols, size=length, replace=True)]
        if models_tokens(answer_tokens, tokens):
            continue  # answer matches -> would not be a valid negative
        n.add(tuple(int(t) for t in tokens) if as_tokens else encode(tokens))

    if as_tokens:
        # return integer-token sequences, ready to feed the miners directly
        answer_t = tuple(int(t) for t in answer_tokens)
        p_t = [tuple(int(t) for t in s.split(",")) for s in p]
        n_t = list(n)
        return answer_t, p_t, n_t

    return answer, p, n
