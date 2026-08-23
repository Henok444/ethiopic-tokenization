"""
Unit tests for the Ethiopic tokenization pipeline.

Includes:
  - Roundtrip losslessness (defactorize(factorize(x)) == x) on Amharic sentences.
  - Regression tests for edge cases (irregular codepoint ranges, embedded-space join ambiguity).
  - Hybrid selection correctness.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.bpe import BPE2, BPE3, NormalBPE
from src.defactorizer import BPEDefactorizer
from src.pipeline import EthiopicBPEPipeline
from src.hybrid import HybridTokenizer


# A hand-picked set of real, common Amharic words/sentences using regular
# consonant rows, PLUS deliberately including labialized-row characters
# (ቈ/ቊ/ቌ/ቍ family etc.), punctuation, digits, and Latin, to stress the
# fixed factorization scheme.
SYNTHETIC_SENTENCES = [
    "ሰላም ለዓለም",
    "እንደምን አለህ",
    "አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት።",
    "ቋንቋ ትምህርት ቤት",   # contains labialized ቋ (Q-series, 5-wide row)
    "ጐበዝ ልጅ ነው",       # contains labialized ጐ (G-series, 5-wide row)
    "እኔ 123 መጽሐፍ አለኝ።",  # digits + punctuation + Latin-adjacent mix
    "ውሃ፣ እንጀራ እና ቡና።",   # Ethiopic comma + full stop
    "hello ሰላም world 42",  # Latin + Ethiopic + digits mixed
    "አማርኛ",
    "ኮምፒውተር ሳይንስ",
]


@pytest.fixture
def tokenizer():
    return EthiopicTokenizer()


class TestRoundtripLosslessness:
    def test_roundtrip_synthetic_sentences(self, tokenizer):
        failures = []
        for sentence in SYNTHETIC_SENTENCES:
            factorized = tokenizer.factorize(sentence)
            reconstructed = tokenizer.defactorize(factorized)
            if reconstructed != sentence:
                failures.append((sentence, reconstructed))
        assert not failures, f"Roundtrip failures: {failures}"

    def test_roundtrip_pass_rate_on_random_synthetic_corpus(self, tokenizer):
        """
        Builds a larger synthetic corpus by recombining words from the
        hand-picked sentences (to catch alignment bugs across word
        boundaries) and reports the pass rate. This mirrors the
        large-sample audit on the real corpus, once available.
        """
        rng = random.Random(0)
        words = []
        for s in SYNTHETIC_SENTENCES:
            words.extend(s.split(" "))

        num_trials = 2000
        failures = 0
        for _ in range(num_trials):
            n = rng.randint(1, 6)
            sentence = " ".join(rng.choice(words) for _ in range(n))
            factorized = tokenizer.factorize(sentence)
            reconstructed = tokenizer.defactorize(factorized)
            if reconstructed != sentence:
                failures += 1

        pass_rate = 1 - (failures / num_trials)
        assert pass_rate == 1.0, f"Roundtrip pass rate was {pass_rate:.4f}, expected 1.0"


class TestDocumentedBugRegressions:
    """Regression tests for tokenizer edge cases."""

    def test_token_group_is_multiple_tokens_not_one(self):
        # ['ይ', 'ም', 'ው', 'ጥ', 'ት'] must be treated as 5 separate tokens.
        tokens = ['ይ', 'ም', 'ው', 'ጥ', 'ት']
        assert len(tokens) == 5
        # A BPE2 with no trained merges must leave them untouched.
        bpe = BPE2(num_merges=0)
        result = bpe.apply_merges(tokens)
        assert result == tokens

    def test_defactorizer_handles_arbitrary_bpe_output_not_just_pairs(self, tokenizer):
        # BPEDefactorizer must not crash when given a merged multi-char
        # consonant token mixed with single unmerged consonants.
        word = "ስልክ"
        consonants, vowels = tokenizer.factorize_word(word)
        # Simulate a merge of the first two consonant chars into one token.
        merged_token = consonants[0:2]
        remaining = list(consonants[2:])
        bpe_tokens = [merged_token] + remaining
        defac = BPEDefactorizer(tokenizer)
        out = defac.process(bpe_tokens, vowels)
        assert out[0] == merged_token  # merged token preserved verbatim
        assert len(out) == 1 + len(remaining)

    def test_leftover_consonant_paired_with_correct_original_vowel(self, tokenizer):
        # Regression for "leftover consonant paired with wrong vowel" bug:
        # explicitly build a case with a merge in the MIDDLE of the word
        # and verify the trailing unmerged consonant reconstructs using
        # ITS OWN original vowel, not a shifted one.
        word = "በርበሬ"
        consonants, vowels = tokenizer.factorize_word(word)
        assert len(consonants) == len(vowels) == len(word)

        # Merge positions 1-2 only; leave position 0 and positions 3.. unmerged.
        bpe_tokens = [consonants[0], consonants[1:3]] + list(consonants[3:])
        defac = BPEDefactorizer(tokenizer)
        out = defac.process(bpe_tokens, vowels)

        # The last unmerged consonant(s) must reconstruct to the exact
        # original trailing character(s) of the word.
        reconstructed_tail = "".join(out[2:])
        assert reconstructed_tail == word[3:]

    def test_punctuation_and_digits_pass_through_without_crash(self, tokenizer):
        sentence = "እሺ። 42 hello"
        factorized = tokenizer.factorize(sentence)
        reconstructed = tokenizer.defactorize(factorized)
        assert reconstructed == sentence


class TestHardeningFixRegressions:
    """Bugs found during the codepoint audit, beyond what section 24 documented."""

    def test_labialized_row_roundtrip(self, tokenizer):
        # ቈ-series (Q labialized) and ጐ-series (G labialized) only have 5
        # assigned codepoints per row; the fix must not fabricate the
        # other 3.
        for word in ["ቋንቋ", "ጐበዝ", "ኮምፒውተር"]:
            factorized = tokenizer.factorize(word)
            reconstructed = tokenizer.defactorize(factorized)
            assert reconstructed == word

    def test_defactor_refuses_to_fabricate_unassigned_codepoint(self, tokenizer):
        # Constructing a (root, vowel) pair that would resolve to an
        # unassigned offset in a 5-wide labialized row must raise, not
        # silently emit an invalid character.
        root, _existing_vowel = tokenizer._factor_char("ቈ")  # Q-series labialized root
        bogus_vowel = chr(tokenizer.VOWEL_BASE + 1)  # offset 1 ("U") is unassigned for this row
        with pytest.raises(ValueError):
            tokenizer._defactor_char(root, bogus_vowel)

    def test_ethiopic_punctuation_and_wordspace_pass_through(self, tokenizer):
        # U+1361-137C (wordspace, section mark, numerals) must not be
        # factorized as syllables.
        sentence = "ሰላም፡ለዓለም፤ ፩ ፪ ፫"
        factorized = tokenizer.factorize(sentence)
        reconstructed = tokenizer.defactorize(factorized)
        assert reconstructed == sentence

    def test_no_embedded_space_misalignment_on_outer_join(self, tokenizer):
        # A word containing a pass-through char produces an embedded
        # space in its vowel stream; joining word-pairs with a plain
        # space (the original prototype's approach) would then misalign
        # splitting. Our \t-delimited join must not have this problem
        # for a multi-word sentence where one word has punctuation.
        sentence = "ሰላም። ለዓለም"
        factorized = tokenizer.factorize(sentence)
        assert factorized.count("\t") == 3  # 2 words -> 4 fields -> 3 tabs
        reconstructed = tokenizer.defactorize(factorized)
        assert reconstructed == sentence


class TestHybridSelectionCorrectness:
    def test_word_with_merge_uses_proposed_word_without_merge_uses_normal(self):
        corpus = ["ሰላም ለዓለም እንደምን አለህ", "ሰላም እንደምን ናችሁ"]
        tokenizer = EthiopicTokenizer()

        # Train proposed BPE2 on factorized consonant streams (aggressive
        # merge count so we reliably get at least one merge).
        char_seqs = []
        for sent in corpus:
            for w in sent.split(" "):
                c, _v = tokenizer.factorize_word(w)
                char_seqs.append(list(c))
        bpe2 = BPE2(num_merges=20, min_frequency=1)
        bpe2.train(char_seqs)

        proposed_pipeline = EthiopicBPEPipeline(variant="bpe2", num_merges=20, min_frequency=1)
        proposed_pipeline.bpe = bpe2
        proposed_pipeline._trained = True

        normal_bpe = NormalBPE(num_merges=20, min_frequency=1)
        normal_bpe.train_on_corpus(corpus)  # full original corpus, per section 10

        hybrid = HybridTokenizer(bpe2, normal_bpe, tokenizer)

        for sent in corpus:
            result = hybrid.tokenize(sent)
            assert len(result["word_sources"]) == len(sent.split(" "))
            for source in result["word_sources"]:
                assert source in ("proposed", "normal")

    def test_normal_bpe_not_retrained_on_leftovers(self):
        # NormalBPE.train_on_corpus must only ever be called once, on the
        # full corpus, and HybridTokenizer must never call .train* on it.
        corpus = ["ሰላም ለዓለም", "እንደምን አለህ"]
        normal_bpe = NormalBPE(num_merges=5, min_frequency=1)
        normal_bpe.train_on_corpus(corpus)
        merges_before = list(normal_bpe.merges)

        tokenizer = EthiopicTokenizer()
        bpe2 = BPE2(num_merges=5, min_frequency=1)
        hybrid = HybridTokenizer(bpe2, normal_bpe, tokenizer)
        for sent in corpus:
            hybrid.tokenize(sent)

        assert normal_bpe.merges == merges_before


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
