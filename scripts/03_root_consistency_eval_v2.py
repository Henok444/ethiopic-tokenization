"""
Tightened root-family evaluation (v2).

Builds v2 candidate families (src.metrics.build_candidate_root_families_v2
-- v1 grouping + a surface-form contiguous-substring filter, see that
function's docstring for the full rationale and the two documented false
positives it targets), recomputes root-consistency and generalization
metrics on the tightened set, and writes a fresh spot-check sample.

Does NOT modify or overwrite the original results/root_family_spotcheck.txt
-- writes a separate v2 file, and BOTH files get a `needs_human_review: true`
marker at the top. No stage of this pipeline claims to be
linguist-verified; that step still requires an actual human review pass
by a native/fluent Amharic speaker.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.metrics import (
    root_token_consistency,
    morphological_generalization,
    build_candidate_root_families,
    build_candidate_root_families_v2,
)
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed

SPOTCHECK_HEADER = (
    "# needs_human_review: true\n"
    "# Manual spot-check sample of corpus-derived candidate root families.\n"
    "# This file has NOT been linguist-verified. A native/fluent Amharic\n"
    "# speaker needs to mark each family VALID or FALSE_POSITIVE by hand\n"
    "# before these numbers can be treated as gold data.\n\n"
)


def write_spotcheck(path: Path, families, rng, n):
    sample = rng.sample(families, min(n, len(families)))
    with path.open("w", encoding="utf-8") as f:
        f.write(SPOTCHECK_HEADER)
        for fam in sample:
            f.write(" | ".join(fam) + "\n")
    return sample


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

    min_sub = cfg.get("root_consistency", {}).get("min_surface_substring", 2)

    v1_families = build_candidate_root_families(train_sentences, tokenizer)
    v2_families = build_candidate_root_families_v2(
        train_sentences, tokenizer, min_surface_substring=min_sub
    )
    print(f"v1 candidate families: {len(v1_families)}")
    print(f"v2 (tightened) candidate families: {len(v2_families)} (min_surface_substring={min_sub})")

    # Mark the ORIGINAL v1 spotcheck file with the human-review flag too,
    # without regenerating its sample (leave it exactly as Henok would
    # find it, just clearly labeled -- do not silently rewrite content).
    v1_spotcheck_path = root / "results" / "root_family_spotcheck.txt"
    if v1_spotcheck_path.exists():
        content = v1_spotcheck_path.read_text(encoding="utf-8")
        if "needs_human_review" not in content:
            v1_spotcheck_path.write_text(
                "# needs_human_review: true\n" + content, encoding="utf-8"
            )
            print(f"Added needs_human_review marker to {v1_spotcheck_path}")

    spotcheck_n = cfg["root_consistency"]["num_manual_spotcheck"]
    v2_spotcheck_path = root / "results" / "root_family_spotcheck_v2.txt"
    write_spotcheck(v2_spotcheck_path, v2_families, rng, spotcheck_n)
    print(f"Wrote {v2_spotcheck_path} (needs_human_review: true, not yet annotated)")

    n = cfg["tokenizer"]["merge_counts"][-1]
    tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
    normal_bpe = tok["normal_bpe"]
    proposed2 = tok["proposed_bpe2"]
    proposed3 = tok["proposed_bpe3"]
    hybrid2 = tok["hybrid_bpe2"]
    hybrid3 = tok["hybrid_bpe3"]

    variants = {
        "normal_bpe": normal_bpe.tokenize_word,
        "proposed_bpe2": lambda w: proposed2.tokenize_word(w)["surface_tokens"],
        "proposed_bpe3": lambda w: proposed3.tokenize_word(w)["surface_tokens"],
        "hybrid_bpe2": lambda w: hybrid2.tokenize_word(w)[0],
        "hybrid_bpe3": lambda w: hybrid3.tokenize_word(w)[0],
    }

    # Root consistency, v2 families
    out_path = root / "results" / "root_consistency_results_v2.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "num_families", "strict_all_pairs_consistency", "any_shared_token_consistency"])
        for name, fn in variants.items():
            r = root_token_consistency(v2_families, fn)
            writer.writerow([name, r["num_families"], r["strict_all_pairs_consistency"], r["any_shared_token_consistency"]])
            print(f"[root-consistency v2] {name}: N={r['num_families']} strict={r['strict_all_pairs_consistency']} any_shared={r['any_shared_token_consistency']}")
    print(f"Wrote {out_path}")

    # Generalization, v2 families
    holdout_idx = [rng.randrange(len(fam)) for fam in v2_families]
    out_path2 = root / "results" / "generalization_results_v2.csv"
    with out_path2.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "num_families_evaluated", "generalization_rate"])
        for name, fn in variants.items():
            r = morphological_generalization(v2_families, fn, holdout_idx)
            writer.writerow([name, r["num_families_evaluated"], r["generalization_rate"]])
            print(f"[generalization v2] {name}: N={r['num_families_evaluated']} rate={r['generalization_rate']}")
    print(f"Wrote {out_path2}")

    print(
        f"\nSUMMARY: v1 had {len(v1_families)} candidate families; the tightened "
        f"surface-substring filter (min_surface_substring={min_sub}) reduced this to "
        f"{len(v2_families)} families ({len(v2_families)/len(v1_families):.1%} retained). "
        "This retention rate is NOT the same thing as a false-positive rate -- it just "
        "says how much the filter removed/split. An actual false-positive rate still "
        "requires manual spot-checking both spotcheck files (v1 and v2) by hand; "
        "neither is linguist-verified yet."
    )


if __name__ == "__main__":
    main()
