# Consonantal Factorization Before Byte-Pair Encoding Improves Token Efficiency and Root Consistency in Amharic Tokenization

Standard BPE tokenizes Ethiopic (Amharic) text purely by surface frequency, with no awareness that Ethiopic's syllabic script encodes a separable consonant/root and vowel/order structure. This project builds a tokenizer that factorizes Ethiopic characters into those two streams, runs BPE on the consonant/root stream, and selectively merges that representation back with standard BPE (a "hybrid" tokenizer) word by word. 

Across a ~8.5M-character Amharic corpus, the hybrid tokenizer uses **~30% fewer tokens per word** than standard BPE while exhibiting higher root-token consistency. A small transformer language model trained on this tokenization achieves a **17–21% reduction in bits-per-character**, an advantage that persists under character- and FLOP-matched training budget regimes.

## Author

Henok Woldebirhan

## Repository Structure

```
config/         Experiment configuration (merge-count sweeps, LM hyperparameters, seeds)
data/           Training, validation, and testing corpus files
data_pipeline/  Data cleaning and pre-processing utilities
src/            Core library: tokenizer, BPE, hybrid selection, LM, metrics
scripts/        Pipeline stage drivers (00_data_audit.py through 09_ablation_extended.py)
notebooks/      Colab runner notebook for end-to-end execution
paper/          LaTeX manuscript source and figures
results/        Evaluation metrics, plots, and comprehensive RESULTS_SUMMARY.md
tests/          Unit test suite covering losslessness, edge cases, and selection logic
logs/           Trained-tokenizer disk cache and run configs
```

## Setup & Quickstart

```bash
pip install -r requirements.txt
```

Place `amharic.train.clean.text`, `amharic.dev.clean.text`, and `amharic.test.clean.text` in `data/`.

### Running Unit Tests

```bash
python -m pytest tests/ -q
```

### End-to-End Reproduction Workflow

Execute the pipeline scripts in order (or run `notebooks/colab_runner.ipynb`):

```bash
python scripts/00_data_audit.py --config config/experiment_config.yaml
python scripts/01_train_tokenizers.py --config config/experiment_config.yaml
python scripts/02_tokenization_metrics.py --config config/experiment_config.yaml
python scripts/03_root_consistency_eval.py --config config/experiment_config.yaml
python scripts/04_generalization_eval.py --config config/experiment_config.yaml
python scripts/05_train_lm.py --config config/experiment_config.yaml
python scripts/06_ablation_merge_count.py --config config/experiment_config.yaml
python scripts/07_make_plots.py
python scripts/08_lm_budget_regimes.py --config config/experiment_config.yaml
python scripts/09_ablation_extended.py --config config/experiment_config.yaml
python scripts/03_root_consistency_eval_v2.py --config config/experiment_config.yaml
```

## Summary of Results

At `merge_count=200` on the test split (see `results/RESULTS_SUMMARY.md` for full details):

| Variant | Tokens / Word | Strict Root-Consistency | Bits / Char (Fixed Steps) | Bits / Char (Fixed FLOPs) |
| :--- | :---: | :---: | :---: | :---: |
| `normal_bpe` | 3.550 | 0.705 | 4.119 | 4.072 |
| `proposed_bpe2` | 2.501 | 0.940 | 3.298 | 3.298 |
| **`hybrid_bpe2`** | **2.500** | **0.940** | **3.251** | **3.356** |

## License

MIT — see `LICENSE`.
