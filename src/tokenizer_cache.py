"""
Disk-based cache for trained tokenizer variants.

Each of scripts 01-06 is a SEPARATE Python process (`!python script.py`
in Colab), so nothing trained in-memory by script 01 is visible to
script 02 unless it's persisted to disk. Without this cache, scripts
01, 02, 03, 04, and 06 would each independently retrain Normal BPE,
proposed BPE2, and proposed BPE3 from scratch for every merge count --
5x redundant work on top of an already the most expensive step in the
whole pipeline.

This module pickles the FULL trained objects (not just merge lists) to
logs/tokenizer_cache/, keyed by (variant_name, merge_count). The first
script that needs a given merge_count trains and caches it; every
later script just loads the pickle (near-instant).

IMPORTANT: the cache key does NOT include a hash of the corpus. If you
change data/amharic.train.clean.text between runs, delete
logs/tokenizer_cache/ first, or the cache will silently serve
tokenizers trained on the OLD corpus.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, List

DEFAULT_CACHE_DIR = "logs/tokenizer_cache"


def _cache_path(cache_dir: str, name: str, merge_count: int) -> Path:
    return Path(cache_dir) / f"{name}_n{merge_count}.pkl"


def _load(cache_dir: str, name: str, merge_count: int):
    path = _cache_path(cache_dir, name, merge_count)
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def _save(cache_dir: str, name: str, merge_count: int, obj) -> None:
    path = _cache_path(cache_dir, name, merge_count)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def get_or_train_all(
    train_sentences: List[str],
    merge_count: int,
    min_frequency: int,
    cache_dir: str = DEFAULT_CACHE_DIR,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Returns a dict with keys "normal_bpe", "proposed_bpe2",
    "proposed_bpe3", "hybrid_bpe2", "hybrid_bpe3" for the given
    merge_count, loading each trained object from disk cache if
    present, otherwise training it and caching it.
    """
    # Local imports to avoid any import-order issues when this module is
    # imported before src/__init__ fully resolves.
    from src.bpe import NormalBPE
    from src.pipeline import EthiopicBPEPipeline
    from src.hybrid import HybridTokenizer

    normal_bpe = _load(cache_dir, "normal_bpe", merge_count)
    if normal_bpe is None:
        if verbose:
            print(f"[tokenizer_cache] training normal_bpe (merge_count={merge_count}) ...", flush=True)
        t0 = time.time()
        normal_bpe = NormalBPE(num_merges=merge_count, min_frequency=min_frequency)
        normal_bpe.train_on_corpus(train_sentences)
        _save(cache_dir, "normal_bpe", merge_count, normal_bpe)
        if verbose:
            print(f"[tokenizer_cache] normal_bpe (n={merge_count}) trained in {time.time() - t0:.1f}s", flush=True)
    elif verbose:
        print(f"[tokenizer_cache] loaded normal_bpe (n={merge_count}) from cache", flush=True)

    proposed2 = _load(cache_dir, "proposed_bpe2", merge_count)
    if proposed2 is None:
        if verbose:
            print(f"[tokenizer_cache] training proposed_bpe2 (merge_count={merge_count}) ...", flush=True)
        t0 = time.time()
        proposed2 = EthiopicBPEPipeline(variant="bpe2", num_merges=merge_count, min_frequency=min_frequency)
        proposed2.train(train_sentences)
        _save(cache_dir, "proposed_bpe2", merge_count, proposed2)
        if verbose:
            print(f"[tokenizer_cache] proposed_bpe2 (n={merge_count}) trained in {time.time() - t0:.1f}s", flush=True)
    elif verbose:
        print(f"[tokenizer_cache] loaded proposed_bpe2 (n={merge_count}) from cache", flush=True)

    proposed3 = _load(cache_dir, "proposed_bpe3", merge_count)
    if proposed3 is None:
        if verbose:
            print(f"[tokenizer_cache] training proposed_bpe3 (merge_count={merge_count}) ...", flush=True)
        t0 = time.time()
        proposed3 = EthiopicBPEPipeline(variant="bpe3", num_merges=merge_count, min_frequency=min_frequency)
        proposed3.train(train_sentences)
        _save(cache_dir, "proposed_bpe3", merge_count, proposed3)
        if verbose:
            print(f"[tokenizer_cache] proposed_bpe3 (n={merge_count}) trained in {time.time() - t0:.1f}s", flush=True)
    elif verbose:
        print(f"[tokenizer_cache] loaded proposed_bpe3 (n={merge_count}) from cache", flush=True)

    hybrid2 = HybridTokenizer(proposed2.bpe, normal_bpe, proposed2.tokenizer)
    hybrid3 = HybridTokenizer(proposed3.bpe, normal_bpe, proposed3.tokenizer)

    return {
        "normal_bpe": normal_bpe,
        "proposed_bpe2": proposed2,
        "proposed_bpe3": proposed3,
        "hybrid_bpe2": hybrid2,
        "hybrid_bpe3": hybrid3,
    }
