"""
Morphological generalization evaluation. Reuses the corpus-derived families builder
from src.metrics, holds out one inflected form per family, and reports
morphological_generalization() per tokenizer variant.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import EthiopicTokenizer
from src.metrics import morphological_generalization, build_candidate_root_families
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    set_seed(cfg["generalization"]["seed"])
    rng = random.Random(cfg["generalization"]["seed"])

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    tokenizer = EthiopicTokenizer()
    families = build_candidate_root_families(train_sentences, tokenizer)
    holdout_idx = [rng.randrange(len(fam)) for fam in families]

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

    out_path = root / "results" / "generalization_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "num_families_evaluated", "generalization_rate"])
        for name, fn in variants.items():
            r = morphological_generalization(families, fn, holdout_idx)
            writer.writerow([name, r["num_families_evaluated"], r["generalization_rate"]])
            print(f"{name}: N={r['num_families_evaluated']}, generalization_rate={r['generalization_rate']}")
    print(f"Wrote {out_path}. SAMPLE SIZE N={len(families)} families -- report this explicitly, small-N.")


if __name__ == "__main__":
    main()
