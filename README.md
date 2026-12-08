# Consonantal Factorization Before Byte-Pair Encoding Improves Token Efficiency and Root Consistency in Amharic Tokenization

**Henok Woldebirhan** · research assignment, gheero AI/ML Residency (2026)

## Abstract

Standard byte-pair encoding (BPE) tokenizes Ethiopic (Ge'ez script) text by surface frequency alone. It does not use the fact that each Ethiopic syllable combines a consonant with a vowel order. This project splits every Ethiopic character into a consonant/root stream and a vowel/order stream, runs BPE on the consonant stream only, and then picks per word between this factorized representation and ordinary BPE (the *hybrid* tokenizer). On a held-out Amharic test split at 200 merges, the hybrid tokenizer uses 2.500 tokens per word against 3.550 for standard BPE (about 30% fewer), and the root families we tested share tokens more consistently (strict consistency 0.940 vs 0.705). A small transformer language model (about 1.5M parameters) trained on the hybrid tokens reaches 17–21% lower bits per character on the dev split than one trained on standard BPE. The gap holds when training is matched on optimizer steps, on characters seen, or on FLOPs. **Read the [Limitations](#limitations) section before using these numbers:** when a merge fires, the factorized and hybrid tokenizers drop vowel information, so their bits-per-character numbers do not measure the same thing as the baseline's.

## Key results

All numbers are copied from the files in `results/`. `results/RESULTS_SUMMARY.md` has the full tables.

**Tokenization and linguistic metrics.** Held-out **test** split, `merge_count = 200`. Sources: `results/tokenization_stats.csv`, `results/root_consistency_results.csv`, `results/generalization_results.csv`.

| Variant | Tokens / word | Tokens / char | Vocab size | Strict root consistency | Any-shared root consistency | Generalization rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal_bpe` | 3.550 | 0.7232 | 381 | 0.705 | 0.975 | 0.965 |
| `proposed_bpe2` | 2.501 | 0.5095 | 500 | 0.940 | 0.995 | 0.985 |
| `proposed_bpe3` | 3.014 | 0.6141 | 499 | 0.775 | 0.985 | 0.975 |
| **`hybrid_bpe2`** | **2.500** | **0.5093** | 508 | **0.940** | **0.995** | **0.985** |
| `hybrid_bpe3` | 2.923 | 0.5955 | 564 | 0.760 | 0.975 | 0.970 |

Root consistency is measured on 200 candidate root families that were mined automatically from the corpus. They are not a hand-checked gold set (see Limitations).

**Language-model bits per character.** **Dev** split, about 1.5M-parameter transformer. Sources: `results/lm_training_curves.csv` (fixed steps), `results/lm_training_curves_fixed_chars.csv`, `results/lm_training_curves_fixed_flops.csv`.

| Variant | Fixed steps | Fixed chars | Fixed FLOPs |
| :--- | :---: | :---: | :---: |
| `normal_bpe` | 4.119 | 4.119 | 4.072 |
| `proposed_bpe2` | 3.298 | 3.372 | 3.298 |
| `proposed_bpe3` | 3.770 | 3.780 | 3.737 |
| **`hybrid_bpe2`** | **3.251** | **3.412** | **3.356** |
| `hybrid_bpe3` | 3.735 | 3.760 | 3.774 |
| `char_baseline` | 4.618 | 4.334 | 4.731 |

Compared with `normal_bpe`, `hybrid_bpe2` is 21.1% lower (fixed steps), 17.2% lower (fixed chars) and 17.6% lower (fixed FLOPs). `proposed_bpe2` is 19.9%, 18.1% and 19.0% lower. Each value is taken from the final evaluation step of its run. For the fixed-steps run, the CSV stores per-token validation loss; bits per character = `val_loss / ln 2 × tokens_per_char`, using the dev-split tokens-per-character at 200 merges from `results/tokenization_stats.csv`.

<p align="center">
  <img src="results/figures/token_count_comparison.png" width="48%" alt="Tokens per word by tokenizer variant, test split, merge_count=200">
  <img src="results/figures/root_consistency_comparison.png" width="48%" alt="Root-token consistency by tokenizer variant">
</p>

`results/figures/` has two more figures: `pareto_token_cost_vs_performance.png` and `lm_training_curves.png`. The training curves show **per-token** validation loss. These values cannot be compared across tokenizers with different vocabularies, so use the bits-per-character table above instead.

**Merge-count ablation** (`hybrid_bpe2`, train split; `results/ablation_merge_count.csv`):

| Merge count | Tokens / word | Vocab size | Strict root consistency | Any-shared root consistency |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 3.998 | 362 | 0.710 | 0.980 |
| 10 | 3.686 | 372 | 0.750 | 0.985 |
| 50 | 3.116 | 415 | 0.895 | 0.985 |
| 200 | 2.518 | 578 | 0.960 | 0.990 |

The ablation scores root consistency on its own family set, so its value at 200 merges (0.960) is not the same as the 0.940 in the main table.

## Method

1. **Reversible factorization** (`src/ethiopic_tokenizer.py`). Each Ethiopic syllable is split into a root character and a vowel-order marker. A codepoint audit of U+1200–U+137F (`scripts/00_data_audit.py`) shows that the naive `(codepoint − 0x1200) % 8` rule is wrong for 10 irregular labialized rows and for 35 non-syllabic codepoints. The tokenizer therefore uses a per-row table derived from the audit and passes punctuation, numerals and the word space through unchanged. Character-level factorize → defactorize is lossless and covered by tests.
2. **Root-level BPE** (`src/bpe.py`, `src/pipeline.py`). BPE runs on the consonant stream, either with pairwise merges (`proposed_bpe2`) or with triple merges (`proposed_bpe3`).
3. **Defactorization** (`src/defactorizer.py`). A single consonant that was not merged gets its own original vowel back. A merged consonant token is kept as a root token.
4. **Hybrid selection** (`src/hybrid.py`). For each word, the hybrid uses the factorized representation if at least one consonant merge fired, and otherwise uses standard BPE's tokens for that word. Standard BPE is trained once on the full, unfiltered corpus and is never retrained on leftover words.
5. **Evaluation.** Tokens per word and per character, root-token consistency on candidate families mined from the corpus (`src/metrics.py`), generalization to held-out inflected forms, and a nanoGPT-style language model trained under three budget regimes (`src/budget_regimes.py`, `scripts/05_train_lm.py`, `scripts/08_lm_budget_regimes.py`).

## Limitations

- **The factorized and hybrid tokenizers lose information.** `src/defactorizer.py` keeps a merged consonant token as it is and drops the vowels of the characters it covers. For example, `ድርድሩን` contains the token `ድርድር`, so the `ሩ`/`ር` difference is lost. This means that the token streams of `proposed_*` and `hybrid_*` cannot always be decoded back to the original text, while `normal_bpe` and `char_baseline` can. As a result:
  - The bits-per-character comparison is not like-for-like. The factorized language models predict a reduced version of the text, so part of their lower bits per character can come from information that was dropped rather than from better modeling.
  - Root consistency is partly inflated for the same reason: once vowels are dropped, inflected forms of a root collapse to identical tokens.

  `src/vowel_preserving_tokenizer_experiment.py` measures how big this effect is. On a 3,000-line subset of the train split with 60 merges, 63% of words could not be reconstructed exactly by `proposed_v1`/`hybrid_v1` (the designs evaluated above). A lossless variant (`proposed_v2`/`hybrid_v2`) adds the vowel tokens back and reconstructs every word, but it uses more tokens per word than standard BPE (6.27 and 5.36 vs 3.97 on that subset). See `results/vowel_experiment/RESULT.md`. The full-scale results above have not been re-run with a lossless tokenizer.
- **The root families are heuristic.** They are mined automatically by matching consonant skeletons and contain false positives. `results/root_family_spotcheck.txt` is a sample for manual review that has not been reviewed yet.
- **The experiments are small.** The language models have about 1.5M parameters and train for at most 1,106 steps, with one seed (`seed: 0`) and no confidence intervals.
- **`results/00_data_audit.md` is out of date.** Its codepoint audit is valid, but its corpus-profiling section (1,500 train lines) comes from an earlier run on a synthetic placeholder corpus, not from the real corpus behind the other results.

## Data

The corpus is **not** included in this repository, and every file under `data/` except `data/.gitkeep` is git-ignored. The code expects three pre-cleaned, pre-split Amharic text files (UTF-8, one sentence per line), named as set in `config/experiment_config.yaml`:

```
data/amharic.train.clean.text
data/amharic.dev.clean.text
data/amharic.test.clean.text
```

The repository does not say where the corpus came from. Place your files at the paths above, or edit the `data:` section of the config to match your file names (for example, `.txt` instead of `.text`). `src/vowel_preserving_tokenizer_experiment.py` reads `data/amharic.train.clean.txt` by default; change this with `--train`. Cleaning and splitting are not part of this repository (`data_pipeline/README.md`). The reported train split contains about 8.5M characters (6,134,212 `normal_bpe` tokens at 0.7234 tokens/char, from `results/tokenization_stats.csv`).

## Reproduction

```bash
pip install -r requirements.txt
python -m pytest tests/ -q          # unit tests: lossless factorization, edge cases, hybrid selection
```

Run the pipeline stages in order (or use `notebooks/colab_runner.ipynb`). The language-model stages (05, 08) need a GPU to finish in reasonable time.

```bash
python scripts/00_data_audit.py --config config/experiment_config.yaml
python scripts/01_train_tokenizers.py --config config/experiment_config.yaml   # fills logs/tokenizer_cache/
python scripts/02_tokenization_metrics.py --config config/experiment_config.yaml
python scripts/03_root_consistency_eval.py --config config/experiment_config.yaml
python scripts/04_generalization_eval.py --config config/experiment_config.yaml
python scripts/05_train_lm.py --config config/experiment_config.yaml             # fixed_steps
python scripts/06_ablation_merge_count.py --config config/experiment_config.yaml
python scripts/07_make_plots.py
python scripts/08_lm_budget_regimes.py --config config/experiment_config.yaml    # fixed_chars, fixed_flops
python scripts/09_ablation_extended.py --config config/experiment_config.yaml
python scripts/03_root_consistency_eval_v2.py --config config/experiment_config.yaml

# Optional: measure vowel loss and compare with the lossless variant
python src/vowel_preserving_tokenizer_experiment.py --train amharic.train.clean.text --out-dir results/vowel_experiment
```

If you change the corpus or the merge settings, delete `logs/tokenizer_cache/` first. Otherwise later scripts reuse the cached tokenizers.

## Repository structure

```
config/         Experiment configuration (merge-count sweep, LM hyperparameters, seed)
data/           Corpus location (git-ignored; see Data)
data_pipeline/  Placeholder for data cleaning and splitting (not included)
src/            Tokenizer, BPE variants, defactorizer, hybrid selection, LM, metrics,
                and the standalone vowel-preserving experiment
scripts/        Pipeline stages 00–09
notebooks/      Colab runner for end-to-end execution
paper/          Figures for the write-up (manuscript not included)
results/        CSV metrics, figures, RESULTS_SUMMARY.md, vowel_experiment/
tests/          Unit tests
logs/           Tokenizer cache and run logs (git-ignored contents)
```

## Citation

```bibtex
@misc{woldebirhan2026consonantal,
  author       = {Henok Woldebirhan},
  title        = {Consonantal Factorization Before Byte-Pair Encoding Improves Token Efficiency and Root Consistency in Amharic Tokenization},
  year         = {2026},
  howpublished = {\url{https://github.com/Henok444/ethiopic-tokenization}}
}
```

## License

MIT. See `LICENSE`.
