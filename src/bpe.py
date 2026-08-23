"""
BPE2 (pair-based), BPE3 (triple-based, experimental), and NormalBPE
(baseline, trained on the full original corpus).

Methodological rule: NormalBPE must always be trained on the COMPLETE original
text, never on leftover words filtered by the proposed tokenizer. This
module enforces that by giving NormalBPE no knowledge of the hybrid
selection process at all - it is a fully independent baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple


class _BaseBPE:
    """
    Shared merge-learning / merge-application logic.

    PERFORMANCE NOTE (added during hardening for a real ~22M-character
    corpus): the original implementation recomputed n-gram counts over
    the ENTIRE corpus on every single merge step (O(num_merges x
    corpus_size)), and applied merges to words by looping through every
    learned merge in order regardless of relevance (O(num_merges x
    word_length) even when nothing applied). Both are fine for toy
    examples but make training/tokenizing a real multi-million-character
    corpus impractical.

    This version:
      - train(): maintains an incrementally-updated index of n-gram ->
        count and n-gram -> {sequence indices containing it}. After each
        merge, only the sequences that actually contained the merged
        n-gram are rescanned (their own length, not the whole corpus).
      - apply_merges(): uses the learned merge PRIORITY (merge_ranks) to
        repeatedly find and apply only the highest-priority applicable
        merge in the current symbol sequence, stopping as soon as no
        known merge matches, instead of blindly trying every learned
        merge in order.

    Both changes produce IDENTICAL final merge lists / tokenization
    output to the original algorithm (same greedy "most frequent
    n-gram, in order" rule; same "apply highest-priority merge
    repeatedly" rule for encoding) -- they are pure performance fixes,
    not behavior changes.
    """

    NGRAM_LEN = 2

    def __init__(self, num_merges: int = 100, min_frequency: int = 2):
        self.num_merges = num_merges
        self.min_frequency = min_frequency
        self.merges: List[Tuple[str, ...]] = []  # ordered list of merged n-grams
        self.merge_ranks: Dict[Tuple[str, ...], int] = {}

    def _apply_merge(self, seq: List[str], ngram: Tuple[str, ...]) -> List[str]:
        n = len(ngram)
        merged_token = "".join(ngram)
        out = []
        i = 0
        while i < len(seq):
            if tuple(seq[i:i + n]) == ngram:
                out.append(merged_token)
                i += n
            else:
                out.append(seq[i])
                i += 1
        return out

    def train(self, char_sequences: List[List[str]]) -> None:
        n = self.NGRAM_LEN
        sequences = [list(seq) for seq in char_sequences]

        ngram_counts: Counter = Counter()
        ngram_to_seqs: Dict[Tuple[str, ...], set] = defaultdict(set)

        for idx, seq in enumerate(sequences):
            for i in range(len(seq) - n + 1):
                ng = tuple(seq[i:i + n])
                ngram_counts[ng] += 1
                ngram_to_seqs[ng].add(idx)

        for _ in range(self.num_merges):
            if not ngram_counts:
                break
            best_ngram, best_count = ngram_counts.most_common(1)[0]
            if best_count < self.min_frequency:
                break

            self.merge_ranks[best_ngram] = len(self.merges)
            self.merges.append(best_ngram)

            affected = ngram_to_seqs.pop(best_ngram, set())
            for idx in affected:
                old_seq = sequences[idx]

                # Remove this sequence's old contribution to every n-gram
                # count it participated in (not just the merged one).
                for i in range(len(old_seq) - n + 1):
                    ng = tuple(old_seq[i:i + n])
                    if ng in ngram_counts:
                        ngram_counts[ng] -= 1
                        if ngram_counts[ng] <= 0:
                            del ngram_counts[ng]
                    if ng in ngram_to_seqs:
                        ngram_to_seqs[ng].discard(idx)
                        if not ngram_to_seqs[ng]:
                            del ngram_to_seqs[ng]

                new_seq = self._apply_merge(old_seq, best_ngram)
                sequences[idx] = new_seq

                # Add this sequence's new contribution.
                for i in range(len(new_seq) - n + 1):
                    ng = tuple(new_seq[i:i + n])
                    ngram_counts[ng] += 1
                    ngram_to_seqs[ng].add(idx)

    def apply_merges(self, seq: List[str]) -> List[str]:
        """
        Apply learned merges to a fresh symbol sequence, always applying
        the highest-priority (earliest-learned) applicable merge first,
        repeating until no learned n-gram is present. Equivalent output
        to applying self.merges in learned order and re-scanning after
        each one, but skips merges that don't apply instead of always
        checking all of them.
        """
        seq = list(seq)
        if not self.merge_ranks:
            return seq
        n = self.NGRAM_LEN
        while True:
            best_rank = None
            best_pos = None
            for i in range(len(seq) - n + 1):
                candidate = tuple(seq[i:i + n])
                rank = self.merge_ranks.get(candidate)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos is None:
                break
            merged_token = "".join(seq[best_pos:best_pos + n])
            seq = seq[:best_pos] + [merged_token] + seq[best_pos + n:]
        return seq


class BPE2(_BaseBPE):
    """Standard pair-based BPE."""

    NGRAM_LEN = 2

    def tokenize(self, char_sequence: List[str]) -> List[str]:
        return self.apply_merges(list(char_sequence))


class BPE3(_BaseBPE):
    """
    Experimental triple-based BPE: merges the most frequent (A, B, C)
    triple instead of the most frequent pair.
    """

    NGRAM_LEN = 3

    def tokenize(self, char_sequence: List[str]) -> List[str]:
        return self.apply_merges(list(char_sequence))


class NormalBPE(_BaseBPE):
    """
    Baseline BPE trained on and applied to the raw ORIGINAL text
    (character-level start, standard pairwise merges), independent of any
    Ethiopic factorization. It must always see the complete original corpus.
    """

    def train_on_corpus(self, sentences: List[str]) -> None:
        char_sequences = [list(sentence) for sentence in sentences]
        bpe2 = BPE2(num_merges=self.num_merges, min_frequency=self.min_frequency)
        bpe2.train(char_sequences)
        self.merges = bpe2.merges
        self.merge_ranks = bpe2.merge_ranks

    def tokenize_word(self, word: str) -> List[str]:
        return self.apply_merges(list(word))

    def tokenize_sentence(self, sentence: str) -> Dict[str, List[str]]:
        """Return {word: token_list} for every word in the sentence, in order."""
        result = {}
        for word in sentence.split(" "):
            result.setdefault(word, self.tokenize_word(word))
        return result
