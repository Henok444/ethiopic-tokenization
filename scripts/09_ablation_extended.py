"""
Extended merge-count ablation sweep.
[0, 10, 50, 200] to [0, 10, 50, 200, 500, 1000] for hybrid_bpe2
(required -- showed the strongest effect) and proposed_bpe2 (stretch
goal, included since it shares cached training with hybrid_bpe2's
underlying normal_bpe/proposed_bpe2 objects).

Tests whether the Pareto-improving trend from the original
ablation_merge_count.csv (tokens/word down, strict root-consistency up,
simultaneously, as merge count increases 0->200) continues, plateaus,
or reverses at 500 and 1000 merges.

Writes results/ablation_merge_count_extended.csv (full sweep for both
variants, self-contained -- does not require the original
ablation_merge_count.csv to be read). Does NOT overwrite the original.

Uses src.tokenizer_cache, so merge counts already trained (0,10,50,200)
are loaded instantly; only 500 and 1000 involve real new training time.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.metrics import token_stats, root_token_consistency, build_candidate_root_families
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed

MERGE_COUNTS = [0, 10, 50, 200, 500, 1000]
VARIANTS_TO_EXTEND = ["hybrid_bpe2", "proposed_bpe2"]  # proposed_bpe2 is a stretch goal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    parser.add_argument("--skip-proposed-bpe2", action="store_true",
                         help="Drop proposed_bpe2 if short on time (hybrid_bpe2 is the required one).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["seed"])

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    tokenizer = EthiopicTokenizer()
    families = build_candidate_root_families(train_sentences, tokenizer)

    variants_to_run = ["hybrid_bpe2"] if args.skip_proposed_bpe2 else VARIANTS_TO_EXTEND

    rows = []
    t_all = time.time()
    for n in MERGE_COUNTS:
        t0 = time.time()
        tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
        normal_bpe = tok["normal_bpe"]
        proposed2 = tok["proposed_bpe2"]
        hybrid2 = tok["hybrid_bpe2"]
        print(f"merge_count={n}: tokenizers ready in {time.time()-t0:.1f}s (cumulative {time.time()-t_all:.1f}s)", flush=True)

        variant_objs = {"hybrid_bpe2": hybrid2, "proposed_bpe2": proposed2}
        for variant_name in variants_to_run:
            obj = variant_objs[variant_name]
            all_tokens = []
            num_words = 0
            num_chars = 0
            for s in train_sentences:
                if variant_name == "hybrid_bpe2":
                    all_tokens.extend(obj.tokenize(s)["tokens"])
                else:  # proposed_bpe2 (EthiopicBPEPipeline)
                    all_tokens.extend(obj.tokenize(s)["tokens"])
                num_words += len(s.split(" "))
                num_chars += len(s)

            stats = token_stats(all_tokens, num_words, num_chars)

            if variant_name == "hybrid_bpe2":
                tok_fn = lambda w: hybrid2.tokenize_word(w)[0]
            else:
                tok_fn = lambda w: proposed2.tokenize_word(w)["surface_tokens"]
            consistency = root_token_consistency(families, tok_fn)

            rows.append({
                "variant": variant_name,
                "merge_count": n,
                "tokens_per_word": stats["tokens_per_word"],
                "vocab_size": stats["vocabulary_size"],
                "root_consistency_any_shared": consistency["any_shared_token_consistency"],
                "root_consistency_strict": consistency["strict_all_pairs_consistency"],
            })
            print(f"  [{variant_name}] tokens/word={stats['tokens_per_word']:.4f} "
                  f"vocab={stats['vocabulary_size']} strict_consistency={consistency['strict_all_pairs_consistency']:.4f}", flush=True)

        # Checkpoint after every merge count.
        out_path = root / "results" / "ablation_merge_count_extended.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[checkpoint] wrote {out_path} ({len(rows)} rows so far)", flush=True)

    print(f"\nDone in {time.time()-t_all:.1f}s total.")
    print("Check specifically: does tokens_per_word keep decreasing and root_consistency_strict")
    print("keep increasing past merge_count=200, or does one or both plateau/reverse at 500/1000?")


if __name__ == "__main__":
    main()
