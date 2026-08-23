"""
EthiopicBPEPipeline: end-to-end orchestration of
factorize -> BPE2/BPE3 -> defactorize for the proposed tokenizer arm.
"""

from __future__ import annotations

from typing import List

from .bpe import BPE2, BPE3
from .defactorizer import BPEDefactorizer
from .ethiopic_tokenizer import EthiopicTokenizer


class EthiopicBPEPipeline:
    def __init__(self, variant: str = "bpe2", num_merges: int = 100, min_frequency: int = 2):
        if variant not in ("bpe2", "bpe3"):
            raise ValueError("variant must be 'bpe2' or 'bpe3'")
        self.variant = variant
        self.tokenizer = EthiopicTokenizer()
        self.bpe = (
            BPE2(num_merges=num_merges, min_frequency=min_frequency)
            if variant == "bpe2"
            else BPE3(num_merges=num_merges, min_frequency=min_frequency)
        )
        self.defactorizer = BPEDefactorizer(self.tokenizer)
        self._trained = False

    def train(self, sentences: List[str]) -> None:
        char_sequences = []
        for sentence in sentences:
            for word in sentence.split(" "):
                consonants, _vowels = self.tokenizer.factorize_word(word)
                if consonants:
                    char_sequences.append(list(consonants))
        self.bpe.train(char_sequences)
        self._trained = True

    def tokenize_word(self, word: str):
        consonants, vowels = self.tokenizer.factorize_word(word)
        consonant_tokens = self.bpe.apply_merges(list(consonants))
        has_merge = any(len(tok) > 1 for tok in consonant_tokens)
        surface_tokens = self.defactorizer.process(consonant_tokens, vowels)
        return {
            "consonant_tokens": consonant_tokens,
            "surface_tokens": surface_tokens,
            "has_merge": has_merge,
        }

    def tokenize(self, sentence: str):
        words = sentence.split(" ")
        all_tokens: List[str] = []
        merged_word_count = 0
        for word in words:
            result = self.tokenize_word(word)
            all_tokens.extend(result["surface_tokens"])
            if result["has_merge"]:
                merged_word_count += 1
        return {
            "tokens": all_tokens,
            "merged_word_count": merged_word_count,
            "total_words": len(words),
        }
