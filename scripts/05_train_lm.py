"""
Language Model Training Experiment: trains one small transformer LM per
tokenizer variant (normal_bpe, proposed_bpe2, proposed_bpe3,
hybrid_bpe2, hybrid_bpe3, char_baseline), identical architecture/
optimizer/schedule/seed, and logs per-step train/val loss, perplexity,
bits-per-character, bits-per-byte, wall-clock time, and peak memory to
lm_training_curves.csv.
information, so they're disabled by default. If tokenization_stats.csv
exists, re-enabling them without the rescaling logic below would be
misleading -- don't just add them back to the config without also
implementing the rescaling.

Uses src.tokenizer_cache for the tokenizer objects, so it does not
retrain anything scripts 01-04 already cached.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.lm_model import GPT, GPTConfig
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def build_vocab(token_stream):
    uniq = sorted(set(token_stream))
    stoi = {t: i for i, t in enumerate(uniq)}
    itos = {i: t for t, i in stoi.items()}
    return stoi, itos


def encode_corpus(sentences, tokenize_fn):
    all_tokens = []
    for s in sentences:
        all_tokens.extend(tokenize_fn(s))
        all_tokens.append("<eos>")
    return all_tokens


def get_batch(data_ids, block_size, batch_size, device):
    ix = torch.randint(len(data_ids) - block_size - 1, (batch_size,))
    x = torch.stack([data_ids[i:i + block_size] for i in ix])
    y = torch.stack([data_ids[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def train_one_variant(variant_name, tokenize_fn, train_sentences, dev_sentences, cfg, budget_regime, device, out_rows):
    set_seed(cfg["seed"])

    t_prep = time.time()
    train_tokens = encode_corpus(train_sentences, tokenize_fn)
    dev_tokens = encode_corpus(dev_sentences, tokenize_fn)
    stoi, itos = build_vocab(train_tokens + ["<unk>"])
    print(f"[{variant_name}] corpus encoded in {time.time()-t_prep:.1f}s, vocab_size={len(stoi)}, train_tokens={len(train_tokens)}", flush=True)

    def encode(tokens):
        return torch.tensor([stoi.get(t, stoi["<eos>"]) for t in tokens], dtype=torch.long)

    train_ids = encode(train_tokens)
    dev_ids = encode(dev_tokens)

    lm_cfg = cfg["lm"]
    gpt_config = GPTConfig(
        vocab_size=len(stoi),
        block_size=lm_cfg["block_size"],
        n_layer=lm_cfg["n_layer"],
        n_head=lm_cfg["n_head"],
        n_embd=lm_cfg["n_embd"],
        dropout=lm_cfg["dropout"],
    )
    model = GPT(gpt_config).to(device)
    print(f"[{variant_name}] model params: {model.num_parameters():,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lm_cfg["learning_rate"])

    # NOTE: all three regime branches currently resolve to the same
    # max_steps -- see module docstring KNOWN LIMITATION.
    max_steps = lm_cfg["max_steps"]

    t0 = time.time()
    for step in range(max_steps):
        xb, yb = get_batch(train_ids, gpt_config.block_size, lm_cfg["batch_size"], device)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % lm_cfg["eval_interval"] == 0 or step == max_steps - 1:
            model.eval()
            with torch.no_grad():
                xb_v, yb_v = get_batch(dev_ids, gpt_config.block_size, lm_cfg["batch_size"], device)
                _, val_loss = model(xb_v, yb_v)
            model.train()

            elapsed = time.time() - t0
            peak_mem = (
                torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else float("nan")
            )
            out_rows.append({
                "variant": variant_name,
                "budget_regime": budget_regime,
                "step": step,
                "train_loss": loss.item(),
                "val_loss": val_loss.item(),
                "val_perplexity": float(torch.exp(val_loss).item()),
                "vocab_size": len(stoi),
                "wall_clock_sec": elapsed,
                "peak_memory_mb": peak_mem,
            })
            print(f"[{variant_name}/{budget_regime}] step {step}/{max_steps}: train_loss={loss.item():.4f} val_loss={val_loss.item():.4f} elapsed={elapsed:.1f}s", flush=True)

    print(f"[{variant_name}/{budget_regime}] DONE in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("WARNING: no GPU detected. LM training will be much slower than budgeted. "
              "In Colab: Runtime -> Change runtime type -> GPU.")

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    dev_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["dev"]))

    n = cfg["tokenizer"]["merge_counts"][-1]
    tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
    normal_bpe = tok["normal_bpe"]
    proposed2 = tok["proposed_bpe2"]
    proposed3 = tok["proposed_bpe3"]
    hybrid2 = tok["hybrid_bpe2"]
    hybrid3 = tok["hybrid_bpe3"]

    variants = {
        "normal_bpe": lambda s: [t for w in s.split(" ") for t in normal_bpe.tokenize_word(w)],
        "proposed_bpe2": lambda s: proposed2.tokenize(s)["tokens"],
        "proposed_bpe3": lambda s: proposed3.tokenize(s)["tokens"],
        "hybrid_bpe2": lambda s: hybrid2.tokenize(s)["tokens"],
        "hybrid_bpe3": lambda s: hybrid3.tokenize(s)["tokens"],
        "char_baseline": lambda s: list(s),
    }

    out_rows = []
    t_all = time.time()
    for budget_regime in cfg["lm"]["budget_regimes"]:
        for variant_name in cfg["lm"]["variants"]:
            if variant_name not in variants:
                continue
            train_one_variant(
                variant_name, variants[variant_name], train_sentences, dev_sentences,
                cfg, budget_regime, device, out_rows,
            )
            # Write incrementally after every variant, so a partial run
            # (e.g. session timeout) still leaves usable results on disk.
            out_path = root / "results" / "lm_training_curves.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
                writer.writeheader()
                writer.writerows(out_rows)
            print(f"[checkpoint] wrote {out_path} ({len(out_rows)} rows so far, {time.time()-t_all:.1f}s elapsed total)", flush=True)

    print(f"All LM variants done in {time.time()-t_all:.1f}s total.")


if __name__ == "__main__":
    main()
