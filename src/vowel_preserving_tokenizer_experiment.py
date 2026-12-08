#!/usr/bin/env python3
"""
vowel_preserving_tokenizer_experiment.py
=========================================

Self-contained (no dependency on the rest of the project repo) script that
builds and evaluates a NEW tokenizer design alongside the existing ones:

    normal_bpe      - baseline: standard BPE on raw, unfactorized text
    proposed_v1     - EXISTING design: factorize -> BPE on consonant stream
                       -> defactorize. When a merge fires, the merged span's
                       vowel identity is DISCARDED (replaced by the
                       canonical/root vowel form). Only unmerged single
                       characters get their real original vowel restored.
    hybrid_v1       - per word: use proposed_v1 if it found a merge for that
                       word, else fall back to normal_bpe's tokenization of
                       that word.
    proposed_v2     - NEW design (this script): factorize -> BPE on
                       consonant stream (same merges as v1) -> for EVERY
                       resulting consonant chunk (merged or not), ALSO emit
                       a paired "vowel token" = the exact original
                       vowel-marker substring covering that same span.
                       Nothing is discarded. Verified lossless below.
    hybrid_v2       - same per-word fallback rule as hybrid_v1, but using
                       proposed_v2's (consonant_token, vowel_token) pairs
                       instead of proposed_v1's lossy single tokens.

WHY proposed_v2 exists
-----------------------
proposed_v1 (and therefore hybrid_v1) has a real, previously-undocumented
property: whenever a BPE merge fires on a span of the consonant stream, the
individual vowels that were actually present in that span are thrown away
and replaced with each character's fixed canonical root form. Concretely,
for the word "ድርድሩን", the merge ('ድር','ድር') produces the token 'ድርድር' -- but
the true 4th character was 'ሩ' (ru), not 'ር' (bare r); that vowel is gone
from the token stream entirely, permanently. `reconstruction_loss_rate` in
this script's output measures exactly how often this happens across the
corpus for proposed_v1 / hybrid_v1.

proposed_v2 fixes this by never discarding a span's vowel identity: every
consonant chunk (of length L, merged or not) is paired with the L-character
substring of the ORIGINAL vowel stream covering that same span, and that
substring is emitted as its own token, right next to the consonant token.
Because both pieces are present in the output, the original word can always
be reconstructed exactly -- this script proves that directly (see
`reconstruction_loss_rate` for proposed_v2 / hybrid_v2, which should be
0.0000 every time; if it isn't, something is broken and the script will
tell you).

The obvious cost: proposed_v2 emits roughly twice as many tokens per
"chunk" as proposed_v1 (one consonant token + one vowel token instead of
one lossy merged token), so tokens_per_word for v2 is expected to be
noticeably higher than v1. That tradeoff -- fewer tokens (v1, lossy) vs.
more tokens but zero information loss (v2) -- is exactly what this script's
comparison is designed to make concrete and measurable, not just
qualitative.

Design choice worth stating plainly: the vowel token for a chunk is the RAW
vowel-marker substring, not itself BPE-compressed. An independently-trained
BPE pass over the vowel stream was deliberately NOT used, because its
learned merge boundaries would not, in general, line up with the consonant
stream's merge boundaries, which would break the simple "one consonant
token, one paired vowel token, same span" guarantee this design relies on
for guaranteed-lossless reconstruction. This keeps the vowel-token
vocabulary uncompressed (see the vocabulary size numbers in RESULT.md) --
a real, measured cost of choosing simplicity/correctness over compactness.
This is a documented design decision, not an oversight; a jointly-aligned
compression scheme for both streams is a reasonable follow-up but is a
materially harder problem (aligning two independently-merged sequences)
and was out of scope for this pass.

WHAT THIS SCRIPT DOES, IN ORDER
--------------------------------
1. Loads a training corpus: real data if found at --data-dir/--train,
   otherwise a small built-in demo corpus (so the script runs immediately
   with zero setup).
2. Trains: NormalBPE (on raw text) and a consonant-stream BPE (shared by
   both proposed_v1 and proposed_v2, since the MERGE LEARNING step is
   identical between the two designs -- only defactorization differs).
3. Tokenizes the entire corpus with all 5 systems.
4. Computes, per system: tokens_per_word, tokens_per_character,
   vocabulary (the full token dictionary), reconstruction_loss_rate
   (fraction of words whose tokens don't losslessly reconstruct the
   original), and root-token consistency (on corpus-derived candidate
   root families, same edit-distance heuristic as the main project).
5. Writes RESULT.md, a comparison figure (PNG), and one vocabulary .txt
   file per system.

WHERE TO PUT THIS FILE AND HOW TO RUN IT
------------------------------------------
Place this file at the ROOT of your project repo, i.e. alongside your
`data/` folder:

    ethiopic-tokenization/
    |-- data/
    |   |-- amharic.train.clean.text      <- used automatically if present
    |-- vowel_preserving_tokenizer_experiment.py   <- this file, put it here

Then from a terminal, inside that same folder:

    pip install matplotlib
    python3 vowel_preserving_tokenizer_experiment.py

That's it -- no other project files are required; this script does not
import anything from src/. If `data/amharic.train.clean.text` exists, it's
used automatically (capped at --limit-lines lines for speed; raise or
remove the cap with --limit-lines 0 for the full file, which will be much
slower with this single-file, non-cached implementation). If that file
doesn't exist, a small built-in demo corpus is used instead so the script
still runs immediately.

Optional arguments (all have sensible defaults):

    --data-dir DIR        default: data
    --train FILENAME      default: amharic.train.clean.text
    --limit-lines N        default: 3000 (0 = no limit, use full file)
    --num-merges N          default: 60
    --min-frequency N       default: 2
    --out-dir DIR          default: vowel_experiment_results
    --demo-sentence TEXT    default: a built-in example (edit via this flag,
                            or just edit DEFAULT_DEMO_SENTENCE below)

RESULTS ARE WRITTEN TO
------------------------
    vowel_experiment_results/RESULT.md                  <- read this first
    vowel_experiment_results/comparison_metrics.png      <- the figure
    vowel_experiment_results/metrics.csv                 <- raw numbers
    vowel_experiment_results/vocab_<system_name>.txt      <- one per system,
                                                            full token list
(created relative to wherever you run the `python3` command from, unless
--out-dir is given an absolute path)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ============================================================================
# SECTION 1 -- Ethiopic factorization (ported from the main project's
# hardened src/ethiopic_tokenizer.py; identical algorithm, just inlined so
# this file has zero dependency on the rest of the repo).
# ============================================================================

ETHIOPIC_START = 0x1200
ETHIOPIC_END = 0x137F
ROOT_ORDER = 5
VOWEL_BASE = 0x12A0

_PASSTHROUGH_RANGES = [(0x135D, 0x135F), (0x1360, 0x137C), (0x137D, 0x137F)]


def _is_passthrough(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _PASSTHROUGH_RANGES)


def _build_row_table():
    rows = {}
    for row_base in range(ETHIOPIC_START, 0x135D, 8):
        offsets = []
        for offset in range(8):
            cp = row_base + offset
            if cp > 0x135C:
                break
            try:
                name = unicodedata.name(chr(cp))
            except ValueError:
                name = None
            if name is not None and name.startswith("ETHIOPIC SYLLABLE"):
                offsets.append(offset)
        if offsets:
            rows[row_base] = offsets
    return rows


_ROW_TABLE = _build_row_table()
_CODEPOINT_TO_ROW_OFFSET = {}
for _rb, _offs in _ROW_TABLE.items():
    for _o in _offs:
        _CODEPOINT_TO_ROW_OFFSET[_rb + _o] = (_rb, _o)


class EthiopicTokenizer:
    """Factorizes Ethiopic syllables into (consonant/root, vowel/order)
    streams of equal length, and can reverse the split exactly."""

    def factor_char(self, char: str) -> Optional[Tuple[str, str]]:
        cp = ord(char)
        if not (ETHIOPIC_START <= cp <= ETHIOPIC_END) or _is_passthrough(cp):
            return None
        row_offset = _CODEPOINT_TO_ROW_OFFSET.get(cp)
        if row_offset is None:
            return None
        row_base, offset = row_offset
        row_offsets = _ROW_TABLE[row_base]
        root_offset = ROOT_ORDER if ROOT_ORDER in row_offsets else row_offsets[0]
        root = chr(row_base + root_offset)
        vowel = chr(VOWEL_BASE + offset)
        return root, vowel

    def factorize_word(self, word: str) -> Tuple[str, str]:
        cons, vow = [], []
        for ch in word:
            r = self.factor_char(ch)
            if r is None:
                cons.append(ch)
                vow.append(" ")
            else:
                c, v = r
                cons.append(c)
                vow.append(v)
        return "".join(cons), "".join(vow)

    def defactor_char(self, root: str, vowel: str) -> Optional[str]:
        rcp, vcp = ord(root), ord(vowel)
        if not (ETHIOPIC_START <= rcp <= ETHIOPIC_END):
            return None
        if not (VOWEL_BASE <= vcp <= VOWEL_BASE + 7):
            return None
        row_offset = _CODEPOINT_TO_ROW_OFFSET.get(rcp)
        if row_offset is None:
            return None
        row_base, _ = row_offset
        target = vcp - VOWEL_BASE
        row_offsets = _ROW_TABLE[row_base]
        if target not in row_offsets:
            return None  # would fabricate an unassigned codepoint -- refuse
        return chr(row_base + target)


# ============================================================================
# SECTION 2 -- Efficient BPE (pairwise). Same indexed-incremental algorithm
# as the main project's src/bpe.py: only rescans sequences actually touched
# by each merge, instead of the whole corpus every time.
# ============================================================================

class BPE:
    def __init__(self, num_merges: int = 60, min_frequency: int = 2):
        self.num_merges = num_merges
        self.min_frequency = min_frequency
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}

    def _apply_merge(self, seq: List[str], pair: Tuple[str, str]) -> List[str]:
        merged = pair[0] + pair[1]
        out, i = [], 0
        while i < len(seq):
            if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                out.append(merged)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    def train(self, char_sequences: List[List[str]]) -> None:
        sequences = [list(s) for s in char_sequences]
        pair_counts: Counter = Counter()
        pair_to_seqs: Dict[Tuple[str, str], set] = defaultdict(set)
        for idx, seq in enumerate(sequences):
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += 1
                pair_to_seqs[p].add(idx)

        for _ in range(self.num_merges):
            if not pair_counts:
                break
            best, count = pair_counts.most_common(1)[0]
            if count < self.min_frequency:
                break
            self.merge_ranks[best] = len(self.merges)
            self.merges.append(best)

            affected = pair_to_seqs.pop(best, set())
            for idx in affected:
                old_seq = sequences[idx]
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    if p in pair_counts:
                        pair_counts[p] -= 1
                        if pair_counts[p] <= 0:
                            del pair_counts[p]
                    if p in pair_to_seqs:
                        pair_to_seqs[p].discard(idx)
                        if not pair_to_seqs[p]:
                            del pair_to_seqs[p]
                new_seq = self._apply_merge(old_seq, best)
                sequences[idx] = new_seq
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += 1
                    pair_to_seqs[p].add(idx)

    def apply_merges(self, seq: List[str]) -> List[str]:
        seq = list(seq)
        if not self.merge_ranks:
            return seq
        while True:
            best_rank, best_pos = None, None
            for i in range(len(seq) - 1):
                cand = (seq[i], seq[i + 1])
                rank = self.merge_ranks.get(cand)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pos = rank, i
            if best_pos is None:
                break
            merged = seq[best_pos] + seq[best_pos + 1]
            seq = seq[:best_pos] + [merged] + seq[best_pos + 2:]
        return seq


class NormalBPE(BPE):
    """Baseline: trained directly on raw (unfactorized) text."""

    def train_on_corpus(self, sentences: List[str]) -> None:
        self.train([list(s) for s in sentences])

    def tokenize_word(self, word: str) -> List[str]:
        return self.apply_merges(list(word))


# ============================================================================
# SECTION 3 -- proposed_v1: EXISTING design (factorize -> BPE on consonant
# stream -> defactorize). Merged spans are preserved as raw root/consonant
# characters; their true vowel identity is discarded. Unmerged single
# characters get their real original vowel restored.
# ============================================================================

class ProposedV1:
    def __init__(self, tokenizer: EthiopicTokenizer, consonant_bpe: BPE):
        self.tokenizer = tokenizer
        self.bpe = consonant_bpe

    def tokenize_word(self, word: str) -> Dict[str, object]:
        consonants, vowels = self.tokenizer.factorize_word(word)
        consonant_tokens = self.bpe.apply_merges(list(consonants))
        has_merge = any(len(t) > 1 for t in consonant_tokens)

        surface_tokens = []
        position = 0
        for tok in consonant_tokens:
            L = len(tok)
            if L > 1:
                surface_tokens.append(tok)  # merged: vowel identity DISCARDED
                position += L
                continue
            root = tok
            vowel = vowels[position]
            position += 1
            if vowel == " ":
                surface_tokens.append(root)
                continue
            ch = self.tokenizer.defactor_char(root, vowel)
            surface_tokens.append(ch if ch is not None else root)

        return {
            "consonant_tokens": consonant_tokens,
            "surface_tokens": surface_tokens,
            "has_merge": has_merge,
        }


# ============================================================================
# SECTION 4 -- proposed_v2: NEW design (this script). For every consonant
# chunk (merged or not), ALSO emit a paired vowel token: the exact original
# vowel-marker substring covering that same span. Nothing is discarded.
# `reconstruct` proves this is losslessly reversible.
# ============================================================================

class ProposedV2:
    def __init__(self, tokenizer: EthiopicTokenizer, consonant_bpe: BPE):
        self.tokenizer = tokenizer
        self.bpe = consonant_bpe

    def tokenize_word(self, word: str) -> Dict[str, object]:
        consonants, vowels = self.tokenizer.factorize_word(word)
        consonant_tokens = self.bpe.apply_merges(list(consonants))
        has_merge = any(len(t) > 1 for t in consonant_tokens)

        interleaved = []      # [consonant_tok, vowel_tok, consonant_tok, vowel_tok, ...]
        position = 0
        for tok in consonant_tokens:
            L = len(tok)
            vowel_chunk = vowels[position:position + L]
            position += L
            interleaved.append(tok)
            interleaved.append(vowel_chunk)

        return {
            "consonant_tokens": consonant_tokens,
            "tokens": interleaved,
            "has_merge": has_merge,
        }

    def reconstruct(self, interleaved_tokens: List[str]) -> str:
        """Proves losslessness: rebuild the exact original word from
        (consonant_chunk, vowel_chunk) pairs by zipping each chunk's
        characters position-by-position and defactoring each pair."""
        chars = []
        for i in range(0, len(interleaved_tokens), 2):
            cons_chunk = interleaved_tokens[i]
            vow_chunk = interleaved_tokens[i + 1]
            for root, vowel in zip(cons_chunk, vow_chunk):
                if vowel == " ":
                    chars.append(root)
                    continue
                ch = self.tokenizer.defactor_char(root, vowel)
                chars.append(ch if ch is not None else root)
        return "".join(chars)


# ============================================================================
# SECTION 5 -- Hybrid selection (shared rule for both v1 and v2): per word,
# use the proposed representation if it found >=1 merge, else fall back to
# Normal BPE's tokenization of that same word (Normal BPE is never
# retrained -- only applied).
# ============================================================================

class Hybrid:
    def __init__(self, proposed, normal_bpe: NormalBPE, is_v2: bool):
        self.proposed = proposed
        self.normal_bpe = normal_bpe
        self.is_v2 = is_v2

    def tokenize_word(self, word: str) -> Tuple[List[str], str]:
        result = self.proposed.tokenize_word(word)
        if result["has_merge"]:
            tokens = result["tokens"] if self.is_v2 else result["surface_tokens"]
            return tokens, "proposed"
        return self.normal_bpe.tokenize_word(word), "normal"


# ============================================================================
# SECTION 6 -- Root-token consistency: TWO separate evaluation sets.
#
# (a) Corpus-derived candidate families (heuristic): words whose consonant
#     streams are identical or within 1 edit. Automated, will contain some
#     false positives -- this is the SAME heuristic used throughout the main
#     project, kept here for continuity/comparison.
#
# (b) A REAL gold-standard set, sourced from actual published research on
#     Amharic root-and-pattern morphology (not corpus-derived, not
#     fabricated) -- see GOLD_ROOT_FAMILIES below for citations. This is
#     the "find words from real research" set (the MoVoC paper -- Morphology
#     -Aware Subword Construction for Ge'ez Script Languages, Teklehaymanot,
#     Fazlija & Nejdl, EMNLP Findings 2025 -- is exactly this kind of prior
#     work: a real morphology-aware Amharic/Tigrinya subword construction
#     method, evaluated against real morphological structure, not just a
#     heuristic corpus grouping. This script does not reuse MoVoC's private
#     vocabulary/dataset, but follows the same spirit: ground the
#     consistency evaluation in real, citable linguistic examples, not only
#     automated heuristics).
# ============================================================================

def levenshtein_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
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


def build_heuristic_families(sentences: List[str], tokenizer: EthiopicTokenizer,
                              max_families: int = 200) -> List[List[str]]:
    words = set()
    for s in sentences:
        for w in s.split(" "):
            if w:
                words.add(w)
    root_to_words = defaultdict(list)
    for w in words:
        cons, _ = tokenizer.factorize_word(w)
        root_to_words[cons].append(w)
    families = [ws for ws in root_to_words.values() if len(ws) >= 2]

    keys = list(root_to_words.keys())
    near = []
    for i, k1 in enumerate(keys):
        if len(near) >= max_families:
            break
        for k2 in keys[i + 1:]:
            if levenshtein_le1(k1, k2):
                combined = root_to_words[k1] + root_to_words[k2]
                if len(combined) >= 2:
                    near.append(combined)
    return (families + near)[:max_families]


# Real Amharic root-and-pattern families, sourced from published research
# (not invented, not corpus-derived). Citations given per family.
GOLD_ROOT_FAMILIES = [
    {
        "root": "ስ-ብ-ር (s-b-r, \"break\")",
        "words": ["ሰበረ", "ስበር", "ስብራት", "አሳበረ", "ሰባራ", "አሳብራት", "ተሰብሮ"],
        "source": (
            "Yeshambel, Mothe & Assabie, \"Amharic Adhoc Information "
            "Retrieval System Based on Morphological Features\", Applied "
            "Sciences 12(3):1294, 2022, https://doi.org/10.3390/app12031294 "
            "-- directly lists these 7 forms as sharing the single root s-b-r."
        ),
        "gloss": "to break / a break / broken",
    },
    {
        # Only single attested stems per root in the source; additional
        # common inflected forms below were added from general knowledge of
        # Amharic verb morphology, NOT independently verified against a
        # citation the way the ስ-ብ-ር family above was. Marked clearly.
        "root": "ን-ግ-ር (n-g-r, \"tell/speak\") -- PARTIALLY SOURCED",
        "words": ["ንገር", "ነገረ", "ነገረኝ"],
        "source": (
            "Root and the stem \"ንገር\" are directly from the same MDPI paper "
            "as above (Table showing verbal stems ንገር/ላመድ/ሰከር from roots "
            "n-g-r/l-m-d/s-k-r). \"ነገረ\" and \"ነገረኝ\" are common inflected "
            "forms of the SAME root added from general Amharic morphology "
            "knowledge, not independently confirmed against a citation."
        ),
        "gloss": "to tell/say (partially sourced family, see note)",
    },
]


def root_token_consistency(families: List[List[str]], tokenize_fn) -> Dict:
    if not families:
        return {"num_families": 0, "strict": float("nan"), "any_shared": float("nan")}
    strict_hits, any_hits, n = 0, 0, 0
    for fam in families:
        token_lists = [set(tokenize_fn(w)) for w in fam]
        if len(token_lists) < 2:
            continue
        pairs = []
        for i in range(len(token_lists)):
            for j in range(i + 1, len(token_lists)):
                pairs.append(len(token_lists[i] & token_lists[j]) > 0)
        strict_hits += int(all(pairs))
        any_hits += int(any(pairs))
        n += 1
    return {
        "num_families": n,
        "strict": strict_hits / n if n else float("nan"),
        "any_shared": any_hits / n if n else float("nan"),
    }


def token_stats(all_tokens: List[str], num_words: int, num_chars: int) -> Dict:
    vocab = set(all_tokens)
    return {
        "total_tokens": len(all_tokens),
        "vocabulary_size": len(vocab),
        "vocabulary": vocab,
        "tokens_per_word": len(all_tokens) / num_words if num_words else float("nan"),
        "tokens_per_character": len(all_tokens) / num_chars if num_chars else float("nan"),
    }


# ============================================================================
# SECTION 7 -- Corpus loading: real data if present, else a built-in demo
# corpus so the script runs immediately with zero setup.
# ============================================================================

DEMO_CORPUS = [
    "ሰላም ለዓለም", "እንደምን አለህ", "ክፍተት አለ", "ክፍተቱ ትልቅ ነው",
    "ድርድር ተጀመረ", "ድርድሩን አጠናቀቁ", "ቋንቋ ትምህርት ቤት",
    "ልጅ ትምህርት ቤት ሄደ", "ልጆች ትምህርት ወደዱ", "መጽሐፍ አነበብኩ", "መጽሐፉን መለስኩ",
    "ብርጭቆው ተሰብሮ ወደቀ", "ብርጭቆ ስበር", "ብርጭቆውን ሰበረ", "ስብራት አለበት",
    "እግሩ ተሰብሮ ሆስፒታል ገባ", "በሩን ክፈት", "በሩ ክፍት ነው", "ክፍት ቦታ አለ",
]

DEFAULT_DEMO_SENTENCE = "ብርጭቆው ተሰብሮ ክፍተት ፈጠረ እና ልጆች ደነገጡ።"


def load_corpus(data_dir: str, train_filename: str, limit_lines: int) -> Tuple[List[str], bool]:
    path = Path(data_dir) / train_filename
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
        if limit_lines and limit_lines > 0:
            lines = lines[:limit_lines]
        return lines, True
    return list(DEMO_CORPUS), False


# ============================================================================
# SECTION 8 -- Main pipeline
# ============================================================================

def run_pipeline(args):
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sentences, used_real_data = load_corpus(args.data_dir, args.train, args.limit_lines)
    print(f"Loaded {len(sentences)} training sentences "
          f"({'REAL data' if used_real_data else 'BUILT-IN DEMO corpus, no real data found'}).")

    tok = EthiopicTokenizer()

    print("Training Normal BPE (baseline, raw text)...")
    normal_bpe = NormalBPE(num_merges=args.num_merges, min_frequency=args.min_frequency)
    normal_bpe.train_on_corpus(sentences)
    print(f"  {len(normal_bpe.merges)} merges learned.")

    print("Training consonant-stream BPE (shared by proposed_v1 and proposed_v2)...")
    consonant_char_seqs = []
    for s in sentences:
        for w in s.split(" "):
            if w:
                cons, _ = tok.factorize_word(w)
                consonant_char_seqs.append(list(cons))
    consonant_bpe = BPE(num_merges=args.num_merges, min_frequency=args.min_frequency)
    consonant_bpe.train(consonant_char_seqs)
    print(f"  {len(consonant_bpe.merges)} merges learned.")

    proposed_v1 = ProposedV1(tok, consonant_bpe)
    proposed_v2 = ProposedV2(tok, consonant_bpe)
    hybrid_v1 = Hybrid(proposed_v1, normal_bpe, is_v2=False)
    hybrid_v2 = Hybrid(proposed_v2, normal_bpe, is_v2=True)

    # ---- Tokenize the whole corpus with all 5 systems, track everything ----
    print("Tokenizing full corpus with all 5 systems...")
    all_words = [w for s in sentences for w in s.split(" ") if w]
    num_chars = sum(len(s) for s in sentences)

    system_tokens = {name: [] for name in
                      ["normal_bpe", "proposed_v1", "proposed_v2", "hybrid_v1", "hybrid_v2"]}
    recon_failures = {"proposed_v1": 0, "proposed_v2": 0, "hybrid_v1": 0, "hybrid_v2": 0}
    hybrid_v1_proposed_words = 0
    hybrid_v2_proposed_words = 0

    for w in all_words:
        n_tok = normal_bpe.tokenize_word(w)
        system_tokens["normal_bpe"].extend(n_tok)

        r1 = proposed_v1.tokenize_word(w)
        system_tokens["proposed_v1"].extend(r1["surface_tokens"])
        if "".join(r1["surface_tokens"]) != w:
            recon_failures["proposed_v1"] += 1

        r2 = proposed_v2.tokenize_word(w)
        system_tokens["proposed_v2"].extend(r2["tokens"])
        if proposed_v2.reconstruct(r2["tokens"]) != w:
            recon_failures["proposed_v2"] += 1

        h1_tok, h1_src = hybrid_v1.tokenize_word(w)
        system_tokens["hybrid_v1"].extend(h1_tok)
        if h1_src == "proposed":
            hybrid_v1_proposed_words += 1
            if "".join(h1_tok) != w:
                recon_failures["hybrid_v1"] += 1

        h2_tok, h2_src = hybrid_v2.tokenize_word(w)
        system_tokens["hybrid_v2"].extend(h2_tok)
        if h2_src == "proposed":
            hybrid_v2_proposed_words += 1
            if proposed_v2.reconstruct(h2_tok) != w:
                recon_failures["hybrid_v2"] += 1

    num_words = len(all_words)
    stats = {}
    for name, toks in system_tokens.items():
        s = token_stats(toks, num_words, num_chars)
        s["reconstruction_loss_rate"] = recon_failures.get(name, 0) / num_words if name != "normal_bpe" else 0.0
        stats[name] = s
    stats["hybrid_v1"]["pct_words_proposed"] = hybrid_v1_proposed_words / num_words
    stats["hybrid_v2"]["pct_words_proposed"] = hybrid_v2_proposed_words / num_words

    # ---- Root-token consistency: heuristic corpus-derived families ----
    print("Building heuristic corpus-derived root families...")
    heuristic_families = build_heuristic_families(sentences, tok)
    print(f"  {len(heuristic_families)} candidate families found.")

    def tok_fn_normal(w): return normal_bpe.tokenize_word(w)
    def tok_fn_v1(w): return proposed_v1.tokenize_word(w)["surface_tokens"]
    def tok_fn_v2(w): return proposed_v2.tokenize_word(w)["tokens"]
    def tok_fn_h1(w): return hybrid_v1.tokenize_word(w)[0]
    def tok_fn_h2(w): return hybrid_v2.tokenize_word(w)[0]

    tokenize_fns = {
        "normal_bpe": tok_fn_normal, "proposed_v1": tok_fn_v1, "proposed_v2": tok_fn_v2,
        "hybrid_v1": tok_fn_h1, "hybrid_v2": tok_fn_h2,
    }

    consistency_heuristic = {name: root_token_consistency(heuristic_families, fn)
                              for name, fn in tokenize_fns.items()}

    # ---- Root-token consistency: REAL, cited gold families ----
    print("Evaluating on REAL, cited gold root families...")
    gold_family_word_lists = [fam["words"] for fam in GOLD_ROOT_FAMILIES]
    consistency_gold = {name: root_token_consistency(gold_family_word_lists, fn)
                         for name, fn in tokenize_fns.items()}

    # ---- Demo sentence, illustrative side-by-side ----
    demo_sentence = args.demo_sentence
    demo_words = demo_sentence.split(" ")
    demo_rows = {}
    demo_rows["normal_bpe"] = [t for w in demo_words for t in normal_bpe.tokenize_word(w)]
    demo_rows["proposed_v1"] = []
    for w in demo_words:
        demo_rows["proposed_v1"].extend(proposed_v1.tokenize_word(w)["surface_tokens"])
    demo_rows["proposed_v2"] = []
    for w in demo_words:
        demo_rows["proposed_v2"].extend(proposed_v2.tokenize_word(w)["tokens"])
    demo_rows["hybrid_v1"] = []
    for w in demo_words:
        demo_rows["hybrid_v1"].extend(hybrid_v1.tokenize_word(w)[0])
    demo_rows["hybrid_v2"] = []
    for w in demo_words:
        demo_rows["hybrid_v2"].extend(hybrid_v2.tokenize_word(w)[0])

    elapsed = time.time() - t_start
    print(f"Pipeline complete in {elapsed:.1f}s. Writing outputs to {out_dir}/ ...")

    write_vocab_files(out_dir, stats)
    write_figure(out_dir, stats, consistency_heuristic, consistency_gold)
    write_result_md(
        out_dir, args, sentences, used_real_data, normal_bpe, consonant_bpe,
        stats, heuristic_families, consistency_heuristic, consistency_gold,
        demo_sentence, demo_words, demo_rows, elapsed,
    )
    print("Done.")
    print(f"  -> {out_dir}/RESULT.md")
    print(f"  -> {out_dir}/comparison_metrics.png")
    print(f"  -> {out_dir}/vocab_<system>.txt (5 files)")


# ============================================================================
# SECTION 9 -- Vocabulary dump (one .txt per system, full token list)
# ============================================================================

def write_vocab_files(out_dir: Path, stats: Dict):
    for name, s in stats.items():
        path = out_dir / f"vocab_{name}.txt"
        with path.open("w", encoding="utf-8") as f:
            f.write(f"# Vocabulary (dictionary) for {name}\n")
            f.write(f"# {s['vocabulary_size']} distinct tokens\n\n")
            for tok in sorted(s["vocabulary"]):
                f.write(tok + "\n")


# ============================================================================
# SECTION 10 -- Comparison figure (4 panels)
# ============================================================================

def write_figure(out_dir: Path, stats: Dict, consistency_heuristic: Dict, consistency_gold: Dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(stats.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0][0]
    ax.bar(names, [stats[n]["tokens_per_word"] for n in names], color="#4C72B0")
    ax.set_title("Tokens per word (lower = more compact)")
    ax.tick_params(axis="x", rotation=30)

    ax = axes[0][1]
    ax.bar(names, [stats[n]["vocabulary_size"] for n in names], color="#DD8452")
    ax.set_title("Vocabulary size (dictionary size)")
    ax.tick_params(axis="x", rotation=30)

    ax = axes[1][0]
    width = 0.35
    x = range(len(names))
    ax.bar([i - width / 2 for i in x], [consistency_heuristic[n]["strict"] for n in names],
           width=width, label="heuristic families", color="#55A868")
    ax.bar([i + width / 2 for i in x], [consistency_gold[n]["strict"] for n in names],
           width=width, label="REAL cited families", color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30)
    ax.set_title("Strict root-token consistency")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)

    ax = axes[1][1]
    ax.bar(names, [stats[n]["reconstruction_loss_rate"] for n in names], color="#8172B2")
    ax.set_title("Reconstruction loss rate\n(fraction of words NOT losslessly recovered)")
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(0, max(0.05, max(stats[n]["reconstruction_loss_rate"] for n in names) * 1.2))

    plt.tight_layout()
    fig.savefig(out_dir / "comparison_metrics.png", dpi=150)
    plt.close(fig)


# ============================================================================
# SECTION 11 -- RESULT.md
# ============================================================================

def write_result_md(out_dir, args, sentences, used_real_data, normal_bpe, consonant_bpe,
                     stats, heuristic_families, consistency_heuristic, consistency_gold,
                     demo_sentence, demo_words, demo_rows, elapsed):
    lines = []
    lines.append("# Vowel-Preserving Tokenizer Experiment -- Results\n")
    lines.append(f"Corpus: {'REAL data (' + args.train + ')' if used_real_data else 'BUILT-IN DEMO corpus (no real data file found at ' + args.data_dir + '/' + args.train + ')'}")
    lines.append(f"Sentences used: {len(sentences)} (limit_lines={args.limit_lines or 'none'})")
    lines.append(f"num_merges={args.num_merges}, min_frequency={args.min_frequency}")
    lines.append(f"Pipeline wall-clock time: {elapsed:.1f}s\n")

    lines.append("## Systems compared\n")
    lines.append("- **normal_bpe** -- baseline, standard BPE on raw unfactorized text")
    lines.append("- **proposed_v1** -- EXISTING design: factorize -> BPE on consonant stream -> defactorize. "
                  "Vowel identity is DISCARDED for any merged span.")
    lines.append("- **proposed_v2** -- NEW design (this script): same consonant merges as v1, but every "
                  "chunk (merged or not) also emits a paired vowel token. Nothing is discarded.")
    lines.append("- **hybrid_v1** / **hybrid_v2** -- per word, use the corresponding proposed_* representation "
                  "if it found >=1 merge, else fall back to normal_bpe's tokenization of that word.\n")

    lines.append("## Headline comparison\n")
    lines.append("| system | tokens/word | tokens/char | vocab size | reconstruction loss rate |")
    lines.append("|---|---|---|---|---|")
    for name in stats:
        s = stats[name]
        lines.append(f"| {name} | {s['tokens_per_word']:.4f} | {s['tokens_per_character']:.4f} | "
                      f"{s['vocabulary_size']} | {s['reconstruction_loss_rate']:.4f} |")
    lines.append("")
    lines.append("**`reconstruction_loss_rate`** = fraction of corpus words where joining the system's tokens "
                  "back together does NOT exactly reproduce the original word. For `normal_bpe` this is 0 by "
                  "construction (standard BPE always reconstructs exactly). For `proposed_v2`/`hybrid_v2` this "
                  "should ALSO be 0.0000 -- that is the entire point of the v2 design, and this script verifies "
                  "it directly (via `ProposedV2.reconstruct`) rather than just asserting it. For `proposed_v1`/"
                  "`hybrid_v1`, any nonzero value here is direct, measured evidence of the vowel-discarding "
                  "behavior of the existing design.\n")

    lines.append("## Root-token consistency\n")
    lines.append("Two separate evaluation sets, reported side by side:\n")
    lines.append("1. **Heuristic, corpus-derived families** -- words whose consonant streams are identical or "
                  f"within 1 edit, automatically mined from THIS run's training corpus ({len(heuristic_families)} "
                  "candidate families found). Same method used throughout the main project; known to contain "
                  "some false positives (unrelated words sharing a consonant skeleton by coincidence).")
    lines.append("2. **Real, cited gold families** -- sourced from actual published Amharic morphology research, "
                  "not mined from this corpus and not fabricated. See citations below.\n")

    lines.append("| system | heuristic: strict | heuristic: any-shared | gold: strict | gold: any-shared |")
    lines.append("|---|---|---|---|---|")
    for name in stats:
        ch, cg = consistency_heuristic[name], consistency_gold[name]
        lines.append(f"| {name} | {ch['strict']:.4f} | {ch['any_shared']:.4f} | {cg['strict']:.4f} | {cg['any_shared']:.4f} |")
    lines.append("")

    lines.append("### Gold family sources (real research, not corpus-derived)\n")
    for fam in GOLD_ROOT_FAMILIES:
        lines.append(f"- **{fam['root']}** ({fam['gloss']}): {', '.join(fam['words'])}")
        lines.append(f"  - Source: {fam['source']}")
    lines.append("")
    lines.append("Also directly relevant prior work (not reused as a dataset here, cited for context): "
                  "Teklehaymanot, Fazlija & Nejdl, \"MoVoC: Morphology-Aware Subword Construction for "
                  "Ge'ez Script Languages\", Findings of ACL: EMNLP 2025, "
                  "https://aclanthology.org/2025.findings-emnlp.706/ -- a real morphology-aware subword "
                  "construction method for Amharic/Tigrinya, evaluated against real morphological structure "
                  "rather than only heuristic corpus grouping, which is the same spirit this script's gold-family "
                  "evaluation follows.\n")

    lines.append("## Illustrative example: one sentence, all 5 systems\n")
    lines.append(f"`{demo_sentence}`\n")
    for name in ["normal_bpe", "proposed_v1", "proposed_v2", "hybrid_v1", "hybrid_v2"]:
        lines.append(f"- **{name}** ({len(demo_rows[name])} tokens): {demo_rows[name]}")
    lines.append("")

    lines.append("## Merges learned\n")
    lines.append(f"Normal BPE: {len(normal_bpe.merges)} merges")
    lines.append(f"Consonant-stream BPE (shared by v1/v2): {len(consonant_bpe.merges)} merges\n")

    lines.append("## Vocabulary (dictionary) files\n")
    lines.append("Full token list for every system, one file each, in this same output folder:")
    for name in stats:
        lines.append(f"- `vocab_{name}.txt` ({stats[name]['vocabulary_size']} tokens)")
    lines.append("")

    lines.append("## Figure\n")
    lines.append("`comparison_metrics.png` -- 4 panels: tokens/word, vocabulary size, strict root-consistency "
                  "(heuristic vs. gold, side by side), and reconstruction loss rate.\n")

    (out_dir / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train", default="amharic.train.clean.txt")
    parser.add_argument("--limit-lines", type=int, default=3000,
                         help="0 = no limit (use full file). Default 3000 for a fast first run.")
    parser.add_argument("--num-merges", type=int, default=60)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--out-dir", default="vowel_experiment_results")
    parser.add_argument("--demo-sentence", default=DEFAULT_DEMO_SENTENCE)
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
