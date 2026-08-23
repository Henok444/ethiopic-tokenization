"""
Ablation over merge count: links merge_count -> token overhead ->
root-consistency. Writes ablation_merge_count.csv.

Uses src.tokenizer_cache -- since config's ablation.merge_counts is set
identical to tokenizer.merge_counts, this will load everything from
logs/tokenizer_cache/ (populated by script 01) instead of retraining.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.metrics import token_stats, root_token_consistency, build_candidate_root_families
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["seed"])

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    tokenizer = EthiopicTokenizer()
    families = build_candidate_root_families(train_sentences, tokenizer)

    rows = []
    for n in cfg["ablation"]["merge_counts"]:
        tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
        normal_bpe = tok["normal_bpe"]
        proposed2 = tok["proposed_bpe2"]
        hybrid2 = tok["hybrid_bpe2"]

        proposed_tokens = []
        hybrid_tokens = []
        num_words = 0
        num_chars = 0
        for s in train_sentences:
            proposed_tokens.extend(proposed2.tokenize(s)["tokens"])
            hybrid_tokens.extend(hybrid2.tokenize(s)["tokens"])
            num_words += len(s.split(" "))
            num_chars += len(s)

        proposed_stats = token_stats(proposed_tokens, num_words, num_chars)
        hybrid_stats = token_stats(hybrid_tokens, num_words, num_chars)

        consistency = root_token_consistency(
            families, lambda w: hybrid2.tokenize_word(w)[0]
        )

        rows.append({
            "merge_count": n,
            "proposed_tokens_per_word": proposed_stats["tokens_per_word"],
            "hybrid_tokens_per_word": hybrid_stats["tokens_per_word"],
            "proposed_vocab_size": proposed_stats["vocabulary_size"],
            "hybrid_vocab_size": hybrid_stats["vocabulary_size"],
            "hybrid_root_consistency_any_shared": consistency["any_shared_token_consistency"],
            "hybrid_root_consistency_strict": consistency["strict_all_pairs_consistency"],
        })
        print(f"merge_count={n}: {rows[-1]}")

    out_path = root / "results" / "ablation_merge_count.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
