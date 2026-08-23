"""
Token counting and linguistic evaluation metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence


def _levenshtein_le1(a: str, b: str) -> bool:
    """True if a and b differ by at most one edit (insert/delete/substitute)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = sum(1 for x, y in zip(a, b) if x != y)
        return diffs <= 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = edits = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            edits += 1
            j += 1
            if edits > 1:
                return False
    return True


def build_candidate_root_families(
    sentences: Iterable[str],
    tokenizer,
    max_families: int = 200,
    max_keys_for_near_match: int = 4000,
    seed: int = 0,
) -> List[List[str]]:
    """
    Corpus-derived candidate root families: words whose factorized
    consonant/root streams are identical, or within one edit, group
    together as a candidate shared-root family.

    This is a heuristic, automated proxy for true linguistic root
    families and WILL contain false positives (e.g. unrelated words that
    happen to share a short consonant skeleton). Must be spot-checked by
    a human before being treated as gold data - see scripts/03_root_consistency_eval.py.

    PERFORMANCE NOTE: the near-match (<=1 edit) pass compares every pair
    of distinct consonant-stream keys, which is O(num_unique_keys^2). On
    a real multi-million-character corpus the number of unique
    consonant-stream keys can be tens of thousands, making an
    unbounded version of this pass impractically slow (and, in the
    worst case where few near-matches are found early, it would not
    even benefit from the `max_families` early-exit). To keep this
    tractable regardless of corpus size, if there are more than
    `max_keys_for_near_match` unique keys we randomly sample down to
    that many BEFORE doing the O(n^2) near-match pass. This is a
    heuristic coverage trade-off (some true near-matches may be missed
    on very large vocabularies) and should be reported as such.
    """
    import random as _random

    words = set()
    for s in sentences:
        for w in s.split(" "):
            if w:
                words.add(w)

    root_to_words = defaultdict(list)
    for w in words:
        consonants, _vowels = tokenizer.factorize_word(w)
        root_to_words[consonants].append(w)

    families = [ws for ws in root_to_words.values() if len(ws) >= 2]

    keys = list(root_to_words.keys())
    if len(keys) > max_keys_for_near_match:
        rng = _random.Random(seed)
        keys = rng.sample(keys, max_keys_for_near_match)

    near_families = []
    for i, k1 in enumerate(keys):
        if len(near_families) >= max_families:
            break
        for k2 in keys[i + 1:]:
            if _levenshtein_le1(k1, k2):
                combined = root_to_words[k1] + root_to_words[k2]
                if len(combined) >= 2:
                    near_families.append(combined)

    return (families + near_families)[:max_families]


def _longest_common_substring_len(a: str, b: str) -> int:
    """Length of the longest CONTIGUOUS common substring between a and b
    (not longest common subsequence). Standard O(len(a)*len(b)) DP."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
                if curr[j] > best:
                    best = curr[j]
        prev = curr
    return best


def build_candidate_root_families_v2(
    sentences: Iterable[str],
    tokenizer,
    max_families: int = 200,
    max_keys_for_near_match: int = 4000,
    seed: int = 0,
    min_surface_substring: int = 2,
) -> List[List[str]]:
    """
    TIGHTENED heuristic (follow-up pass): starts from the same
    exact-match / <=1-edit consonant-root grouping as
    build_candidate_root_families(), but adds a SECOND, independent
    filter operating on the ORIGINAL (non-factorized) surface words:
    two words are only kept connected in the same family if they also
    share a contiguous substring of at least `min_surface_substring`
    characters in their original spelling.

    Motivation (found during manual review of v1's spot-check file):
    the two clearest documented false positives -- "(ማጋባት)"/"(መጋቢት)"
    ("to marry off" vs. the unrelated month "March") and the
    ከፈቷት/ክፍተት/ክፍተቱ family (mixing "she opened it" into a
    gap/gap-the family) -- both arise from EXACT consonant-root-stream
    collisions, not the near-match (<=1 edit) path. This is a more
    fundamental limitation than an edit-distance artifact: in a
    root-and-pattern script, unrelated words can coincidentally share
    an entire consonantal skeleton. A surface-form overlap requirement
    is a simple, tooling-free way to catch this: true inflectional
    variants of the same root almost always still share a run of
    literal characters (a shared prefix/stem) in the ORIGINAL spelling,
    while root-skeleton collisions between semantically unrelated words
    typically do not.

    Implementation: rather than accepting/rejecting a whole candidate
    family as a unit (which would throw away good members alongside
    bad ones), each candidate family from the v1 grouping is treated as
    a graph over its member words, with an edge between two words iff
    they pass the surface-substring check. Connected components of size
    >= 2 become the v2 families -- this naturally SPLITS a family like
    {ከፈቷት, ክፍተት, ክፍተቱ} into {ክፍተት, ክፍተቱ} (kept, real inflectional pair)
    and drops the now-isolated ከፈቷት, rather than discarding the whole
    family or keeping the bad member.

    A part-of-speech or corpus-distributional-similarity filter (also
    suggested as options) was NOT implemented: neither POS tags nor a
    trained embedding/co-occurrence model exists in this codebase, and
    building either well within this pass's time budget would risk
    introducing new, unvalidated failure modes rather than closing a
    known one. The surface-substring filter uses only what's already
    computed (the original word strings) and is easy to audit by hand.
    """
    v1_families = build_candidate_root_families(
        sentences, tokenizer, max_families=max_families,
        max_keys_for_near_match=max_keys_for_near_match, seed=seed,
    )

    v2_families: List[List[str]] = []
    for family in v1_families:
        # Union-Find over this family's members, edges = surface overlap.
        parent = {w: w for w in family}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        n = len(family)
        for i in range(n):
            for j in range(i + 1, n):
                if _longest_common_substring_len(family[i], family[j]) >= min_surface_substring:
                    union(family[i], family[j])

        components: Dict[str, List[str]] = defaultdict(list)
        for w in family:
            components[find(w)].append(w)

        for comp in components.values():
            if len(comp) >= 2:
                v2_families.append(comp)

    return v2_families[:max_families] if max_families else v2_families


def token_stats(all_tokens: Sequence[str], num_words: int, num_chars: int) -> Dict:
    """
    Calculates tokenization summary statistics: total tokens, vocabulary size,
    tokens per word, and tokens per character.
    """
    dictionary = Counter(all_tokens)
    total_tokens = len(all_tokens)
    lengths = [len(t) for t in all_tokens]
    return {
        "total_tokens": total_tokens,
        "num_words": num_words,
        "num_chars": num_chars,
        "vocabulary_size": len(dictionary),
        "tokens_per_word": (total_tokens / num_words) if num_words else float("nan"),
        "tokens_per_character": (total_tokens / num_chars) if num_chars else float("nan"),
        "average_token_length": (sum(lengths) / len(lengths)) if lengths else float("nan"),
        "dictionary": dict(dictionary),
    }


def root_token_consistency(
    root_families: List[List[str]],
    tokenize_word_fn,
) -> Dict:
    """
    Evaluates root-token consistency on a set of candidate root families.

    root_families: list of families; each family is a list of surface
        words that share a linguistic root but differ in inflection.
    tokenize_word_fn: callable(word) -> list[str] tokens for that word,
        for whichever system (Normal BPE / proposed / hybrid) is being
        evaluated.

    Metric:
        root-token consistency =
            correctly shared root representation / total relevant root occurrences
    """
    if not root_families:
        return {
            "num_families": 0,
            "strict_all_pairs_consistency": float("nan"),
            "any_shared_token_consistency": float("nan"),
            "per_family": [],
        }

    per_family = []
    strict_hits = 0
    any_hits = 0

    for family in root_families:
        token_lists = [tokenize_word_fn(w) for w in family]
        token_sets = [set(tl) for tl in token_lists]

        if len(token_sets) < 2:
            continue

        pair_shares = []
        for i in range(len(token_sets)):
            for j in range(i + 1, len(token_sets)):
                pair_shares.append(len(token_sets[i] & token_sets[j]) > 0)

        all_pairs_share = all(pair_shares) if pair_shares else False
        any_pair_shares = any(pair_shares) if pair_shares else False

        strict_hits += int(all_pairs_share)
        any_hits += int(any_pair_shares)

        per_family.append({
            "words": family,
            "tokens": token_lists,
            "all_pairs_share_token": all_pairs_share,
            "any_pair_shares_token": any_pair_shares,
        })

    n = len(per_family)
    return {
        "num_families": n,
        "strict_all_pairs_consistency": (strict_hits / n) if n else float("nan"),
        "any_shared_token_consistency": (any_hits / n) if n else float("nan"),
        "per_family": per_family,
    }


def morphological_generalization(
    root_families: List[List[str]],
    tokenize_word_fn,
    holdout_index_per_family: List[int],
) -> Dict:
    """
    Evaluates morphological generalization.

    For each family, one inflected form (given by
    holdout_index_per_family[i]) is treated as "unseen"/held out. We
    measure whether the held-out word's tokens overlap with the tokens
    of the SEEN forms of the same family (a proxy for "does the
    tokenizer expose a reusable unit that lets an unseen form connect
    back to the forms the model actually trained on").

    NOTE: this is a tokenization-level proxy for generalization, not a
    trained-model generalization result. The decisive evidence is the LM
    experiment (section 20); this metric is diagnostic only, and must be
    reported as such, with explicit sample sizes, per section 19's
    caution about small-N evaluation.
    """
    results = []
    hits = 0
    n = 0

    for family, holdout_idx in zip(root_families, holdout_index_per_family):
        if len(family) < 2:
            continue
        held_out_word = family[holdout_idx]
        seen_words = [w for i, w in enumerate(family) if i != holdout_idx]

        held_out_tokens = set(tokenize_word_fn(held_out_word))
        seen_token_union = set()
        for w in seen_words:
            seen_token_union |= set(tokenize_word_fn(w))

        overlap = len(held_out_tokens & seen_token_union) > 0
        hits += int(overlap)
        n += 1
        results.append({
            "family": family,
            "held_out_word": held_out_word,
            "held_out_tokens": sorted(held_out_tokens),
            "seen_token_union": sorted(seen_token_union),
            "overlap": overlap,
        })

    return {
        "num_families_evaluated": n,
        "generalization_rate": (hits / n) if n else float("nan"),
        "per_family": results,
    }
