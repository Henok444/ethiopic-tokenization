# Complete Results Summary

This document presents the full experimental results evaluating the proposed **Morpheme-Aware Ethiopic (Amharic) Tokenizer** against standard Byte-Pair Encoding (BPE) and character-level baselines.

---

## 1. Overview & Methodology

Standard BPE operates on surface frequency in a script-agnostic manner. For non-Latin, morphologically rich scripts such as Ethiopic (Ge'ez), syllabic characters sharing a consonant root differ only by vowel order.

The proposed methodology introduces:
1. **Reversible Factorization:** Decomposes Ethiopic characters into a consonantal-base stream and a vowel/order stream prior to BPE.
2. **Root-Level BPE:** Pairwise (`proposed_bpe2`) and triple-merge (`proposed_bpe3`) BPE variants trained directly on the consonantal stream.
3. **Word-Level Hybrid Tokenization:** Selects between factorized and standard representations per word based on whether a consonant merge was applied (`hybrid_bpe2`, `hybrid_bpe3`).
4. **Unfiltered Baseline Control:** `normal_bpe` is trained on the complete, unfiltered corpus to ensure strict fairness.

---

## 2. Tokenization Statistics

Evaluated on the held-out test split at a merge budget of 200:

| Variant | Tokens / Word | Tokens / Char | Vocab Size | % Words w/ Proposed Merge |
| :--- | :---: | :---: | :---: | :---: |
| `normal_bpe` | 3.550 | 0.7232 | 381 | — |
| `proposed_bpe2` | 2.501 | 0.5095 | 500 | 84.9% |
| `proposed_bpe3` | 3.014 | 0.6141 | 499 | 42.2% |
| `hybrid_bpe2` | **2.500** | **0.5093** | 508 | 84.9% |
| `hybrid_bpe3` | 2.923 | 0.5955 | 564 | 42.2% |

**Key Finding:** Factoring out the vowel stream reduces surface symbol entropy, enabling pairwise factorized and hybrid tokenizers to achieve **~30% fewer tokens per word** than standard BPE at the same merge budget while maintaining a richer vocabulary.

---

## 3. Linguistic Metrics

### Root-Token Consistency (N = 200 Candidate Families)

| Variant | Strict (All-Pairs Share Token) | Any-Shared-Token |
| :--- | :---: | :---: |
| `normal_bpe` | 0.705 | 0.975 |
| **`proposed_bpe2`** | **0.940** | **0.995** |
| `proposed_bpe3` | 0.775 | 0.985 |
| **`hybrid_bpe2`** | **0.940** | **0.995** |
| `hybrid_bpe3` | 0.760 | 0.975 |

### Morphological Generalization (Held-out Inflected Forms)

| Variant | Generalization Rate |
| :--- | :---: |
| `normal_bpe` | 0.965 |
| **`proposed_bpe2`** | **0.985** |
| `proposed_bpe3` | 0.975 |
| **`hybrid_bpe2`** | **0.985** |
| `hybrid_bpe3` | 0.970 |

---

## 4. Ablation Study: Merge-Count Sweep (`hybrid_bpe2`)

| Merge Count | Tokens / Word | Vocab Size | Strict Root-Consistency | Any-Shared Consistency |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 3.998 | 362 | 0.710 | 0.980 |
| 10 | 3.686 | 372 | 0.750 | 0.985 |
| 50 | 3.116 | 415 | 0.895 | 0.985 |
| **200** | **2.518** | **578** | **0.960** | **0.990** |

---

## 5. Language Model Evaluation Across Budget Regimes

To rule out text exposure confounds, language models (~1.5M parameters) were evaluated across three budget regimes:
- **`fixed_steps`:** 800 optimizer steps across all variants.
- **`fixed_chars`:** Steps rescaled to match total character exposure.
- **`fixed_flops`:** Steps rescaled to match computational FLOPs.

### Normalized Bits-Per-Character (Dev Split)

| Variant | Fixed Steps | Fixed Chars | Fixed FLOPs |
| :--- | :---: | :---: | :---: |
| `normal_bpe` | 4.119 | 4.119 | 4.072 |
| **`proposed_bpe2`** | **3.298** | **3.372** | **3.298** |
| `proposed_bpe3` | 3.770 | 3.780 | 3.737 |
| **`hybrid_bpe2`** | **3.251** | **3.412** | **3.356** |
| `hybrid_bpe3` | 3.735 | 3.760 | 3.774 |
| `char_baseline` | 4.618 | 4.334 | 4.731 |

### Compression Gain relative to `normal_bpe`

| Regime | `hybrid_bpe2` Improvement | `proposed_bpe2` Improvement |
| :--- | :---: | :---: |
| `fixed_steps` | 21.1% lower bits/char | 19.9% lower bits/char |
| **`fixed_chars`** | **17.2% lower bits/char** | **18.1% lower bits/char** |
| **`fixed_flops`** | **17.6% lower bits/char** | **19.0% lower bits/char** |

**Conclusion:** The **17–21% reduction in bits-per-character** achieved by factorized and hybrid pairwise tokenizers is robust across all budget-matched training controls.
