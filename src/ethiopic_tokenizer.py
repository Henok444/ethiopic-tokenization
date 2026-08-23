"""
EthiopicTokenizer: reversible factorization of Ethiopic syllabic characters
into a consonant/root stream and a vowel/order stream.

This implementation replaces naive codepoint modulo schemes:

    order = (codepoint - 0x1200) % 8
    root_codepoint = codepoint + (5 - order)

applied uniformly across the 0x1200-0x137F range. A full audit of
every codepoint in that range (see results/00_data_audit.md) found three classes of problems:

1. Regular 7-order rows are laid out in blocks of 8, where positions 0-6 are vowel orders 1st-7th. Position 7 ("8th order") is not a consistent vowel order across rows.
2. Labialized sub-series (e.g. Q-series at 0x1248, K-series at 0x12B0) only have 5 real characters per row. The other 3 slots in those 8-wide blocks are unassigned codepoints.
3. The range 0x1360-0x137C contains punctuation, word-space, and numerals, while 0x135D-0x135F contains combining marks. Both must be passed through unchanged.


This module fixes all three issues:

- A precomputed, audit-derived table (`_ROW_ORDER_COUNT`, `_VALID_CODEPOINTS`)
  is used instead of a blind modulo, so factorization/defactorization only
  ever operates on real, assigned Ethiopic syllable codepoints.
- Non-syllable codepoints in the Ethiopic block (punctuation, numerals,
  combining marks) are treated as "pass-through" characters, identically
  to non-Ethiopic characters.
- defactorize() never invents an unassigned codepoint; if it would have
  to, it raises a clear error rather than silently emitting garbage.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Optional, Tuple

ETHIOPIC_START = 0x1200
ETHIOPIC_END = 0x137F

# Ge'ez has (up to) 7 traditional vowel orders. We standardize the
# root/canonical form to the 5th order slot within a row, matching the
# original prototype's convention (root <-> 5th order "E" form), but we
# only ever do so for codepoints we have verified are real, assigned
# ETHIOPIC SYLLABLE characters belonging to a regular consonant row.
ROOT_ORDER = 5

# Vowel-order marker alphabet: order i -> chr(VOWEL_BASE + i). VOWEL_BASE
# is chosen (0x12A0, "GLOTTAL A" row) purely as a private marker
# alphabet, matching the original prototype's convention. These marker
# characters are never emitted as "real" Ethiopic text; they only appear
# inside the intermediate vowel-stream representation.
VOWEL_BASE = 0x12A0

# Non-syllabic sub-ranges inside the Ethiopic block that must be passed
# through unchanged rather than factorized. Derived directly from the
# codepoint audit (see module docstring, point 3).
_PASSTHROUGH_RANGES = [
    (0x135D, 0x135F),  # combining gemination / vowel length marks
    (0x1360, 0x137C),  # section mark, wordspace, punctuation, numerals
    (0x137D, 0x137F),  # unassigned tail of the block
]


def _is_passthrough(codepoint: int) -> bool:
    for lo, hi in _PASSTHROUGH_RANGES:
        if lo <= codepoint <= hi:
            return True
    return False


def _build_row_table():
    """
    Build a table of (row_base -> list of assigned offsets within the row)
    for every row of 8 codepoints in the syllable-bearing part of the
    Ethiopic block (0x1200 to 0x135C inclusive), using unicodedata as the
    ground truth for which codepoints are actually assigned ETHIOPIC
    SYLLABLE characters (as opposed to unassigned slots).
    """
    rows = {}
    for row_base in range(ETHIOPIC_START, 0x135D, 8):
        offsets = []
        for offset in range(8):
            cp = row_base + offset
            if cp > 0x135C:
                break
            ch = chr(cp)
            try:
                name = unicodedata.name(ch)
            except ValueError:
                name = None
            if name is not None and name.startswith("ETHIOPIC SYLLABLE"):
                offsets.append(offset)
        if offsets:
            rows[row_base] = offsets
    return rows


# row_base -> sorted list of assigned offsets (0-7) within that row.
_ROW_TABLE = _build_row_table()

# Fast lookup: codepoint -> (row_base, offset) for every assigned syllable.
_CODEPOINT_TO_ROW_OFFSET = {}
for _row_base, _offsets in _ROW_TABLE.items():
    for _offset in _offsets:
        _CODEPOINT_TO_ROW_OFFSET[_row_base + _offset] = (_row_base, _offset)


@dataclass
class FactorResult:
    root: str
    vowel: str


class EthiopicTokenizer:
    """
    Factorizes Ethiopic syllables into a consonant/root stream and a
    vowel/order stream, and reverses the process losslessly.

    Non-Ethiopic characters, and non-syllabic Ethiopic characters
    (punctuation, numerals, combining marks), are passed through
    unchanged in the consonant stream, with a single space placeholder
    in the vowel stream (matching the original prototype's convention
    for "no factorization applies here").
    """

    ETHIOPIC_START = ETHIOPIC_START
    ETHIOPIC_END = ETHIOPIC_END
    VOWEL_BASE = VOWEL_BASE

    def _factor_char(self, char: str) -> Optional[Tuple[str, str]]:
        codepoint = ord(char)

        if not (self.ETHIOPIC_START <= codepoint <= self.ETHIOPIC_END):
            return None

        if _is_passthrough(codepoint):
            return None

        row_offset = _CODEPOINT_TO_ROW_OFFSET.get(codepoint)
        if row_offset is None:
            # Assigned-but-unrecognized or unassigned codepoint inside the
            # block (should not happen for real corpus text, but do not
            # silently mis-factorize it). Treat as pass-through.
            return None

        row_base, offset = row_offset
        row_offsets = _ROW_TABLE[row_base]

        # Root codepoint: the character at the row's canonical root slot.
        # If the row doesn't contain the ideal ROOT_ORDER slot (e.g. a
        # 5-wide labialized row missing some orders), fall back to the
        # first available offset in that row as the row's canonical root,
        # so every row has a single, well-defined, ALWAYS-VALID root
        # character.
        root_offset = ROOT_ORDER if ROOT_ORDER in row_offsets else row_offsets[0]
        root_codepoint = row_base + root_offset
        root = chr(root_codepoint)

        # Vowel marker encodes the row's *position within its row*, not
        # a fixed universal vowel order, since row widths differ (5 vs 8).
        # We store the actual offset so defactorize can invert exactly.
        vowel = chr(self.VOWEL_BASE + offset)

        return root, vowel

    def factorize_word(self, word: str) -> Tuple[str, str]:
        consonants = []
        vowels = []

        for char in word:
            result = self._factor_char(char)

            if result is None:
                consonants.append(char)
                vowels.append(" ")
            else:
                root, vowel = result
                consonants.append(root)
                vowels.append(vowel)

        return "".join(consonants), "".join(vowels)

    def factorize(self, sentence: str) -> str:
        words = sentence.split(" ")
        output = []

        for word in words:
            consonants, vowels = self.factorize_word(word)
            output.append(consonants)
            output.append(vowels)

        return "\t".join(output)

    def _defactor_char(self, root: str, vowel: str) -> Optional[str]:
        root_codepoint = ord(root)
        vowel_codepoint = ord(vowel)

        if not (self.ETHIOPIC_START <= root_codepoint <= self.ETHIOPIC_END):
            return None

        if not (self.VOWEL_BASE <= vowel_codepoint <= self.VOWEL_BASE + 7):
            return None

        row_offset = _CODEPOINT_TO_ROW_OFFSET.get(root_codepoint)
        if row_offset is None:
            return None
        row_base, _root_actual_offset = row_offset

        target_offset = vowel_codepoint - self.VOWEL_BASE
        row_offsets = _ROW_TABLE[row_base]
        if target_offset not in row_offsets:
            raise ValueError(
                f"Cannot reconstruct: row at 0x{row_base:04X} has no "
                f"assigned character at offset {target_offset} "
                f"(this row only has offsets {row_offsets}). Refusing to "
                f"fabricate an unassigned Ethiopic codepoint."
            )

        original_codepoint = row_base + target_offset
        return chr(original_codepoint)

    def defactorize(self, factorized: str) -> str:
        tokens = factorized.split("\t")

        if len(tokens) % 2 != 0:
            raise ValueError("Factorized sentence must contain pairs.")

        words = []

        for i in range(0, len(tokens), 2):
            consonant_word = tokens[i]
            vowel_word = tokens[i + 1]

            if len(consonant_word) != len(vowel_word):
                raise ValueError(
                    "Consonant and vowel words must have the same length "
                    f"(got {len(consonant_word)} vs {len(vowel_word)} for "
                    f"{consonant_word!r} / {vowel_word!r})."
                )

            reconstructed = []

            for root, vowel in zip(consonant_word, vowel_word):
                if vowel == " ":
                    # pass-through character, stored verbatim as "root"
                    reconstructed.append(root)
                    continue
                char = self._defactor_char(root, vowel)
                if char is None:
                    reconstructed.append(root)
                else:
                    reconstructed.append(char)

            words.append("".join(reconstructed))

        return " ".join(words)
