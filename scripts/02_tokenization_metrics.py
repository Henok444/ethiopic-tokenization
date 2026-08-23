"""
Computes tokenization_stats.csv: for every (tokenizer variant x merge count),
tokens/word, tokens/character, vocabulary size, % proposed merges
(hybrid only), and evaluates trained merges on dev/test splits.

Uses src.tokenizer_cache to load pre-trained tokenizers from
logs/tokenizer_cache/.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import token_stats
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def evaluate_variant(name, tokenize_sentence_fn, sentences, split):
    all_tokens = []
    num_words = 0
    num_chars = 0
    proposed_words = 0
    total_words_for_hybrid_or_proposed = 0

    for sent in sentences:
        result = tokenize_sentence_fn(sent)
        all_tokens.extend(result["tokens"])
        num_words += len(sent.split(" "))
        num_chars += len(sent)
        if "proposed_word_count" in result:
            proposed_words += result["proposed_word_count"]
            total_words_for_hybrid_or_proposed += (
                result["proposed_word_count"] + result["normal_word_count"]
            )
        elif "merged_word_count" in result:
            proposed_words += result["merged_word_count"]
            total_words_for_hybrid_or_proposed += result["total_words"]

    stats = token_stats(all_tokens, num_words, num_chars)
    pct_proposed = (
        proposed_words / total_words_for_hybrid_or_proposed
        if total_words_for_hybrid_or_proposed
        else float("nan")
    )
    return {
        "variant": name,
        "split": split,
        "tokens_per_word": stats["tokens_per_word"],
        "tokens_per_character": stats["tokens_per_character"],
        "vocabulary_size": stats["vocabulary_size"],
        "total_tokens": stats["total_tokens"],
        "pct_words_with_proposed_merge": pct_proposed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    parser.add_argument("--out", default="results/tokenization_stats.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["seed"])

    splits = {
        "train": load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"])),
        "dev": load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["dev"])),
        "test": load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["test"])),
    }

    rows = []
    for n in cfg["tokenizer"]["merge_counts"]:
        t0 = time.time()
        tok = get_or_train_all(
            splits["train"], merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"]
        )
        normal_bpe = tok["normal_bpe"]
        proposed2 = tok["proposed_bpe2"]
        proposed3 = tok["proposed_bpe3"]
        hybrid2 = tok["hybrid_bpe2"]
        hybrid3 = tok["hybrid_bpe3"]

        variants = {
            "normal_bpe": lambda s: {
                "tokens": [tok for w in s.split(" ") for tok in normal_bpe.tokenize_word(w)]
            },
            "proposed_bpe2": proposed2.tokenize,
            "proposed_bpe3": proposed3.tokenize,
            "hybrid_bpe2": hybrid2.tokenize,
            "hybrid_bpe3": hybrid3.tokenize,
        }

        for split_name, sentences in splits.items():
            for variant_name, fn in variants.items():
                row = evaluate_variant(variant_name, fn, sentences, split_name)
                row["merge_count"] = n
                rows.append(row)
        print(f"merge_count={n}: evaluated all variants x splits in {time.time()-t0:.1f}s", flush=True)

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "merge_count", "variant", "split", "tokens_per_word",
                "tokens_per_character", "vocabulary_size", "total_tokens",
                "pct_words_with_proposed_merge",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
