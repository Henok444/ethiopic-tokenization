"""
BPEDefactorizer: reconstructs Ethiopic text from a BPE'd consonant stream
plus the original (unmerged) vowel stream.

Rule:
    merged consonant token   -> preserve as a merged/root token, as-is
    unmerged consonant char  -> pair with its ORIGINAL corresponding
                                 vowel (by original character position)
                                 and reconstruct one Ethiopic character

Implementation details: to avoid position mismatch when merges occur,
vowels are tracked for every character position in the ORIGINAL consonant
string, using position-indexed alignment for unmerged consonant tokens.
"""

from __future__ import annotations

from typing import List

from .ethiopic_tokenizer import EthiopicTokenizer, VOWEL_BASE, ETHIOPIC_START, ETHIOPIC_END


class BPEDefactorizer:
    def __init__(self, tokenizer: EthiopicTokenizer = None):
        self.tokenizer = tokenizer or EthiopicTokenizer()

    def _is_vowel_token(self, token: str) -> bool:
        return len(token) == 1 and VOWEL_BASE <= ord(token) <= VOWEL_BASE + 7

    def _is_consonant_token(self, token: str) -> bool:
        if len(token) == 0:
            return False
        return all(ETHIOPIC_START <= ord(c) <= ETHIOPIC_END for c in token)

    def _defactor_char(self, root: str, vowel: str):
        return self.tokenizer._defactor_char(root, vowel)

    def process(self, bpe_consonant_tokens: List[str], original_vowel_string: str) -> List[str]:
        """
        bpe_consonant_tokens: token list produced by BPE2/BPE3 over the
            factorized consonant/root string for ONE word (tokens may be
            single characters, or merged multi-character strings).
        original_vowel_string: the untouched, position-aligned vowel
            stream for that same word (same length as the pre-BPE
            consonant string).

        Returns a list of output "surface units": merged consonant tokens
        are preserved verbatim (they represent a discovered root
        structure and are NOT reconstructed into a single surface
        character), while single unmerged consonant tokens are
        reconstructed into their original Ethiopic surface character
        using their own original positional vowel.
        """
        output = []
        position = 0  # index into original_vowel_string / pre-BPE consonant string

        for token in bpe_consonant_tokens:
            token_len = len(token)

            if token_len > 1:
                # Merged consonant/root token: preserve as-is (section 8).
                output.append(token)
                position += token_len
                continue

            # Unmerged single consonant: pair with ITS OWN original vowel
            # at this exact position (not a globally-advancing pointer).
            root = token
            vowel = original_vowel_string[position]
            position += 1

            if vowel == " ":
                # pass-through character (punctuation/digit/Latin/etc.)
                output.append(root)
                continue

            char = self._defactor_char(root, vowel)
            output.append(char if char is not None else root)

        return output
