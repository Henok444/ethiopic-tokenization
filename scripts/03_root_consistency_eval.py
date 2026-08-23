"""
Root-consistency evaluation.

Builds corpus-derived candidate root families (words whose factorized
consonant/root streams are identical or within 1 edit, but whose
vowel/order streams differ), writes a random spot-check sample for
manual verification, and computes root_token_consistency for
Normal BPE, proposed BPE2/BPE3, and Hybrid.

Uses src.tokenizer_cache -- loads from logs/tokenizer_cache/ if scripts
01/02 already populated it for this merge count, otherwise trains and
caches it itself.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.metrics import root_token_consistency, build_candidate_root_families
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    tokenizer = EthiopicTokenizer()

    families = build_candidate_root_families(train_sentences, tokenizer)
    print(f"Built {len(families)} corpus-derived candidate root families.")

    spotcheck_n = cfg["root_consistency"]["num_manual_spotcheck"]
    spotcheck = rng.sample(families, min(spotcheck_n, len(families)))
    spotcheck_path = root / "results" / "root_family_spotcheck.txt"
    spotcheck_path.parent.mkdir(parents=True, exist_ok=True)
    with spotcheck_path.open("w", encoding="utf-8") as f:
        f.write(
            "# Manual spot-check sample of corpus-derived candidate root families\n"
            "# REQUIRES HUMAN LINGUISTIC REVIEW before treating as gold data.\n"
            "# Mark each family VALID or FALSE_POSITIVE after review.\n\n"
        )
        for fam in spotcheck:
            f.write(" | ".join(fam) + "\n")
    print(f"Wrote spot-check sample to {spotcheck_path} (requires manual review).")

    n = cfg["tokenizer"]["merge_counts"][-1]  # use largest merge count for this eval
    tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
    normal_bpe = tok["normal_bpe"]
    proposed2 = tok["proposed_bpe2"]
    proposed3 = tok["proposed_bpe3"]
    hybrid2 = tok["hybrid_bpe2"]
    hybrid3 = tok["hybrid_bpe3"]

    def tok_normal(w):
        return normal_bpe.tokenize_word(w)

    def tok_proposed2(w):
        return proposed2.tokenize_word(w)["surface_tokens"]

    def tok_proposed3(w):
        return proposed3.tokenize_word(w)["surface_tokens"]

    def tok_hybrid2(w):
        return hybrid2.tokenize_word(w)[0]

    def tok_hybrid3(w):
        return hybrid3.tokenize_word(w)[0]

    results = {}
    for name, fn in [
        ("normal_bpe", tok_normal),
        ("proposed_bpe2", tok_proposed2),
        ("proposed_bpe3", tok_proposed3),
        ("hybrid_bpe2", tok_hybrid2),
        ("hybrid_bpe3", tok_hybrid3),
    ]:
        results[name] = root_token_consistency(families, fn)

    out_path = root / "results" / "root_consistency_results.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "num_families", "strict_all_pairs_consistency", "any_shared_token_consistency"])
        for name, r in results.items():
            writer.writerow([name, r["num_families"], r["strict_all_pairs_consistency"], r["any_shared_token_consistency"]])
    print(f"Wrote {out_path}")
    print(
        "NOTE: these numbers are computed on CORPUS-DERIVED candidate families "
        "(automated, not linguistically verified). They must be reported alongside "
        "the manual spot-check outcome in RESULTS_SUMMARY.md, "
        "and flagged as heuristic unless/until a verified gold set exists."
    )


if __name__ == "__main__":
    main()
