"""
ThreeWayComparison: Normal BPE vs proposed factorized BPE vs Hybrid.
"""

from __future__ import annotations

from typing import Dict, List

from .bpe import NormalBPE
from .hybrid import HybridTokenizer
from .metrics import token_stats
from .pipeline import EthiopicBPEPipeline


class ThreeWayComparison:
    def __init__(
        self,
        normal_bpe: NormalBPE,
        proposed_pipeline: EthiopicBPEPipeline,
        hybrid_tokenizer: HybridTokenizer,
    ):
        self.normal_bpe = normal_bpe
        self.proposed_pipeline = proposed_pipeline
        self.hybrid_tokenizer = hybrid_tokenizer

    def analyze(self, sentence: str) -> Dict:
        words = sentence.split(" ")
        num_words = len(words)
        num_chars = len(sentence)

        # A. Normal BPE
        normal_tokens: List[str] = []
        for word in words:
            normal_tokens.extend(self.normal_bpe.tokenize_word(word))
        normal_stats = token_stats(normal_tokens, num_words, num_chars)

        # B. Proposed factorized BPE
        proposed_result = self.proposed_pipeline.tokenize(sentence)
        proposed_stats = token_stats(proposed_result["tokens"], num_words, num_chars)
        proposed_stats["merged_word_count"] = proposed_result["merged_word_count"]
        proposed_stats["total_words"] = proposed_result["total_words"]

        # C. Hybrid
        hybrid_result = self.hybrid_tokenizer.tokenize(sentence)
        hybrid_stats = token_stats(hybrid_result["tokens"], num_words, num_chars)
        hybrid_stats["proposed_word_count"] = hybrid_result["proposed_word_count"]
        hybrid_stats["normal_word_count"] = hybrid_result["normal_word_count"]

        return {
            "sentence": sentence,
            "num_words": num_words,
            "normal_bpe": normal_stats,
            "proposed_bpe": proposed_stats,
            "hybrid": hybrid_stats,
        }
