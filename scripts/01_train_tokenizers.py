"""
Trains Normal BPE, proposed BPE2/BPE3 pipelines, and Hybrid tokenizers
across the merge-count sweep in config, on the FULL original train
corpus. This script populates logs/tokenizer_cache/, which later scripts
read from instead of retraining.

Usage:
    python scripts/01_train_tokenizers.py --config config/experiment_config.yaml
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["seed"])

    train_path = root / cfg["data"]["dir"] / cfg["data"]["train"]
    sentences = load_lines(str(train_path))
    print(f"Loaded {len(sentences)} train lines from {train_path}")

    t_start = time.time()
    for n in cfg["tokenizer"]["merge_counts"]:
        t0 = time.time()
        get_or_train_all(
            sentences,
            merge_count=n,
            min_frequency=cfg["tokenizer"]["min_frequency"],
        )
        print(f"=== merge_count={n} done in {time.time() - t0:.1f}s (cumulative {time.time() - t_start:.1f}s) ===", flush=True)

    print(f"All merge counts {cfg['tokenizer']['merge_counts']} trained/cached in {time.time() - t_start:.1f}s total.")
    print("Cache directory: logs/tokenizer_cache/ (scripts 02-06 will reuse this).")


if __name__ == "__main__":
    main()
