# Vowel-Preserving Tokenizer Experiment -- Results

Corpus: REAL data (amharic.train.clean.txt)
Sentences used: 3000 (limit_lines=3000)
num_merges=60, min_frequency=2
Pipeline wall-clock time: 14.6s

## Systems compared

- **normal_bpe** -- baseline, standard BPE on raw unfactorized text
- **proposed_v1** -- EXISTING design: factorize -> BPE on consonant stream -> defactorize. Vowel identity is DISCARDED for any merged span.
- **proposed_v2** -- NEW design (this script): same consonant merges as v1, but every chunk (merged or not) also emits a paired vowel token. Nothing is discarded.
- **hybrid_v1** / **hybrid_v2** -- per word, use the corresponding proposed_* representation if it found >=1 merge, else fall back to normal_bpe's tokenization of that word.

## Headline comparison

| system | tokens/word | tokens/char | vocab size | reconstruction loss rate |
|---|---|---|---|---|
| normal_bpe | 3.9678 | 0.7774 | 331 | 0.0000 |
| proposed_v1 | 3.1326 | 0.6138 | 376 | 0.6300 |
| proposed_v2 | 6.2652 | 1.2275 | 267 | 0.0000 |
| hybrid_v1 | 3.1294 | 0.6131 | 380 | 0.6300 |
| hybrid_v2 | 5.3616 | 1.0505 | 489 | 0.0000 |

**`reconstruction_loss_rate`** = fraction of corpus words where joining the system's tokens back together does NOT exactly reproduce the original word. For `normal_bpe` this is 0 by construction (standard BPE always reconstructs exactly). For `proposed_v2`/`hybrid_v2` this should ALSO be 0.0000 -- that is the entire point of the v2 design, and this script verifies it directly (via `ProposedV2.reconstruct`) rather than just asserting it. For `proposed_v1`/`hybrid_v1`, any nonzero value here is direct, measured evidence of the vowel-discarding behavior of the existing design.

## Root-token consistency

Two separate evaluation sets, reported side by side:

1. **Heuristic, corpus-derived families** -- words whose consonant streams are identical or within 1 edit, automatically mined from THIS run's training corpus (200 candidate families found). Same method used throughout the main project; known to contain some false positives (unrelated words sharing a consonant skeleton by coincidence).
2. **Real, cited gold families** -- sourced from actual published Amharic morphology research, not mined from this corpus and not fabricated. See citations below.

| system | heuristic: strict | heuristic: any-shared | gold: strict | gold: any-shared |
|---|---|---|---|---|
| normal_bpe | 0.7200 | 0.9400 | 0.5000 | 1.0000 |
| proposed_v1 | 0.8650 | 0.9550 | 1.0000 | 1.0000 |
| proposed_v2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| hybrid_v1 | 0.8650 | 0.9550 | 1.0000 | 1.0000 |
| hybrid_v2 | 0.8650 | 0.9550 | 1.0000 | 1.0000 |

### Gold family sources (real research)

- **ስ-ብ-ር (s-b-r, "break")** (to break / a break / broken): ሰበረ, ስበር, ስብራት, አሳበረ, ሰባራ, አሳብራት, ተሰብሮ
  - Source: Yeshambel, Mothe & Assabie, "Amharic Adhoc Information Retrieval System Based on Morphological Features", Applied Sciences 12(3):1294, 2022, https://doi.org/10.3390/app12031294 -- directly lists these 7 forms as sharing the single root s-b-r.
- **ን-ግ-ር (n-g-r, "tell/speak") -- PARTIALLY SOURCED** (to tell/say (partially sourced family, see note)): ንገር, ነገረ, ነገረኝ
  - Source: Root and the stem "ንገር" are directly from the same MDPI paper as above (Table showing verbal stems ንገር/ላመድ/ሰከር from roots n-g-r/l-m-d/s-k-r). "ነገረ" and "ነገረኝ" are common inflected forms of the SAME root added from general Amharic morphology knowledge, not independently confirmed against a citation.

Also directly relevant prior work (not reused as a dataset here, cited for context): Teklehaymanot, Fazlija & Nejdl, "MoVoC: Morphology-Aware Subword Construction for Ge'ez Script Languages", Findings of ACL: EMNLP 2025, https://aclanthology.org/2025.findings-emnlp.706/ -- a real morphology-aware subword construction method for Amharic/Tigrinya, evaluated against real morphological structure rather than only heuristic corpus grouping, which is the same spirit this script's gold-family evaluation follows.

## Illustrative example: one sentence, all 5 systems

`ብርጭቆው ተሰብሮ ክፍተት ፈጠረ እና ልጆች ደነገጡ።`

- **normal_bpe** (26 tokens): ['ብ', 'ር', 'ጭ', 'ቆ', 'ው', 'ተ', 'ሰ', 'ብ', 'ሮ', 'ክ', 'ፍ', 'ተ', 'ት', 'ፈ', 'ጠ', 'ረ', 'እ', 'ና', 'ል', 'ጆ', 'ች', 'ደ', 'ነ', 'ገ', 'ጡ', '።']
- **proposed_v1** (20 tokens): ['ብር', 'ጭ', 'ቆ', 'ው', 'ተ', 'ሰ', 'ብር', 'ክ', 'ፍት', 'ት', 'ፈ', 'ጥር', 'እን', 'ል', 'ጆ', 'ች', 'ደ', 'ንግ', 'ጡ', '።']
- **proposed_v2** (40 tokens): ['ብር', 'እእ', 'ጭ', 'እ', 'ቅ', 'ኦ', 'ው', 'እ', 'ት', 'አ', 'ስ', 'አ', 'ብር', 'እኦ', 'ክ', 'እ', 'ፍት', 'እአ', 'ት', 'እ', 'ፍ', 'አ', 'ጥር', 'አአ', 'እን', 'እኣ', 'ል', 'እ', 'ጅ', 'ኦ', 'ች', 'እ', 'ድ', 'አ', 'ንግ', 'አአ', 'ጥ', 'ኡ', '።', ' ']
- **hybrid_v1** (20 tokens): ['ብር', 'ጭ', 'ቆ', 'ው', 'ተ', 'ሰ', 'ብር', 'ክ', 'ፍት', 'ት', 'ፈ', 'ጥር', 'እን', 'ል', 'ጆ', 'ች', 'ደ', 'ንግ', 'ጡ', '።']
- **hybrid_v2** (37 tokens): ['ብር', 'እእ', 'ጭ', 'እ', 'ቅ', 'ኦ', 'ው', 'እ', 'ት', 'አ', 'ስ', 'አ', 'ብር', 'እኦ', 'ክ', 'እ', 'ፍት', 'እአ', 'ት', 'እ', 'ፍ', 'አ', 'ጥር', 'አአ', 'እን', 'እኣ', 'ል', 'ጆ', 'ች', 'ድ', 'አ', 'ንግ', 'አአ', 'ጥ', 'ኡ', '።', ' ']

## Merges learned

Normal BPE: 60 merges
Consonant-stream BPE (shared by v1/v2): 60 merges

## Vocabulary (dictionary) files

Full token list for every system, one file each, in this same output folder:
- `vocab_normal_bpe.txt` (331 tokens)
- `vocab_proposed_v1.txt` (376 tokens)
- `vocab_proposed_v2.txt` (267 tokens)
- `vocab_hybrid_v1.txt` (380 tokens)
- `vocab_hybrid_v2.txt` (489 tokens)

## Figure

`comparison_metrics.png` -- 4 panels: tokens/word, vocabulary size, strict root-consistency (heuristic vs. gold, side by side), and reconstruction loss rate.
