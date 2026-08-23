"""
HybridTokenizer: word-level selection between the proposed
(factorized+BPE) representation and the Normal BPE representation.

CRITICAL rule: Normal BPE is trained ONCE on the
complete original corpus and is never retrained on "leftover" words that
the proposed tokenizer didn't merge. The hybrid tokenizer is a pure
per-word SELECTION mechanism between two already-computed
representations; it must not alter either representation's training
process.

Selection rule:
    IF the proposed pipeline found an actual merged consonant token for
       this word (i.e. len(token) > 1 somewhere in the consonant token
       list) THEN use the proposed/defactorized representation for that
       word.
    ELSE use the Normal BPE tokenization of that same word.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .bpe import BPE2, BPE3, NormalBPE
from .defactorizer import BPEDefactorizer
from .ethiopic_tokenizer import EthiopicTokenizer


class HybridTokenizer:
    def __init__(
        self,
        proposed_bpe,  # trained BPE2 or BPE3 instance, operating on consonant streams
        normal_bpe: NormalBPE,  # trained NormalBPE instance, on the FULL original corpus
        ethiopic_tokenizer: EthiopicTokenizer = None,
    ):
        self.proposed_bpe = proposed_bpe
        self.normal_bpe = normal_bpe
        self.ethiopic_tokenizer = ethiopic_tokenizer or EthiopicTokenizer()
        self.defactorizer = BPEDefactorizer(self.ethiopic_tokenizer)

    def _has_consonant_merge(self, consonant_tokens: List[str]) -> bool:
        return any(len(tok) > 1 for tok in consonant_tokens)

    def _apply_merges(self, char_seq: List[str]) -> List[str]:
        return self.proposed_bpe.apply_merges(list(char_seq))

    def tokenize_word(self, word: str) -> Tuple[List[str], str]:
        """
        Returns (token_list, source) where source is "proposed" or "normal".
        """
        consonants, vowels = self.ethiopic_tokenizer.factorize_word(word)
        consonant_tokens = self._apply_merges(list(consonants))

        if self._has_consonant_merge(consonant_tokens):
            reconstructed = self.defactorizer.process(consonant_tokens, vowels)
            return reconstructed, "proposed"

        # Fall back to Normal BPE's tokenization of this same original word.
        # IMPORTANT: normal_bpe was trained on the full corpus already;
        # we are only *applying* it here, never retraining.
        normal_tokens = self.normal_bpe.tokenize_word(word)
        return normal_tokens, "normal"

    def tokenize(self, sentence: str) -> Dict[str, object]:
        words = sentence.split(" ")
        all_tokens: List[str] = []
        sources: List[str] = []
        proposed_words = 0
        normal_words = 0

        for word in words:
            tokens, source = self.tokenize_word(word)
            all_tokens.extend(tokens)
            sources.append(source)
            if source == "proposed":
                proposed_words += 1
            else:
                normal_words += 1

        return {
            "tokens": all_tokens,
            "word_sources": sources,
            "proposed_word_count": proposed_words,
            "normal_word_count": normal_words,
        }
