"""
Evaluates fixed_chars and fixed_flops budget regimes.

Uses the budget arithmetic from src/budget_regimes.py to compute a per-variant step count,
then trains each variant for that many steps using the GPT model and cached tokenizers.

Writes results/lm_training_curves_fixed_chars.csv and
results/lm_training_curves_fixed_flops.csv.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.budget_regimes import VariantProfile, compute_fixed_chars_steps, compute_fixed_flops_steps
from src.lm_model import GPT, GPTConfig
from src.tokenizer_cache import get_or_train_all
from src.utils import load_config, load_lines, set_seed


def build_vocab(token_stream):
    uniq = sorted(set(token_stream))
    stoi = {t: i for i, t in enumerate(uniq)}
    return stoi


def encode_corpus_tokens(sentences, tokenize_fn):
    """Token stream WITHOUT <eos> markers, for a clean tokens_per_char measurement."""
    all_tokens = []
    for s in sentences:
        all_tokens.extend(tokenize_fn(s))
    return all_tokens


def get_batch(data_ids, block_size, batch_size, device):
    ix = torch.randint(len(data_ids) - block_size - 1, (batch_size,))
    x = torch.stack([data_ids[i:i + block_size] for i in ix])
    y = torch.stack([data_ids[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("WARNING: no GPU detected -- this will be much slower than budgeted.")

    train_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["train"]))
    dev_sentences = load_lines(str(root / cfg["data"]["dir"] / cfg["data"]["dev"]))

    lm_cfg = cfg["lm"]
    batch_size = lm_cfg["batch_size"]
    block_size = lm_cfg["block_size"]
    reference_variant = "normal_bpe"
    reference_steps = lm_cfg["max_steps"]  # the original fixed_steps run's step count (800)

    n = cfg["tokenizer"]["merge_counts"][-1]
    tok = get_or_train_all(train_sentences, merge_count=n, min_frequency=cfg["tokenizer"]["min_frequency"])
    normal_bpe, proposed2, proposed3 = tok["normal_bpe"], tok["proposed_bpe2"], tok["proposed_bpe3"]
    hybrid2, hybrid3 = tok["hybrid_bpe2"], tok["hybrid_bpe3"]

    tokenize_fns = {
        "normal_bpe": lambda s: [t for w in s.split(" ") for t in normal_bpe.tokenize_word(w)],
        "proposed_bpe2": lambda s: proposed2.tokenize(s)["tokens"],
        "proposed_bpe3": lambda s: proposed3.tokenize(s)["tokens"],
        "hybrid_bpe2": lambda s: hybrid2.tokenize(s)["tokens"],
        "hybrid_bpe3": lambda s: hybrid3.tokenize(s)["tokens"],
        "char_baseline": lambda s: list(s),
    }

    # Exact bytes/char for this corpus (measured, not approximated).
    total_chars = sum(len(s) for s in train_sentences)
    total_bytes = sum(len(s.encode("utf-8")) for s in train_sentences)
    bytes_per_char = total_bytes / total_chars
    print(f"Measured bytes/char over train corpus: {bytes_per_char:.4f}")

    # --- Build VariantProfiles from a FRESH pass over the real train split ---
    print("Measuring tokens_per_char per variant on train split (fresh, not from CSV)...")
    profiles = {}
    train_token_cache = {}   # keep encoded train tokens around, reused for training below
    dev_token_cache = {}
    for name, fn in tokenize_fns.items():
        t0 = time.time()
        train_tokens = encode_corpus_tokens(train_sentences, fn)
        dev_tokens = encode_corpus_tokens(dev_sentences, fn)
        tpc = len(train_tokens) / total_chars
        train_token_cache[name] = train_tokens
        dev_token_cache[name] = dev_tokens
        vocab_size = len(set(train_tokens)) + 2  # + <eos>, <unk>
        profiles[name] = VariantProfile(name=name, tokens_per_char=tpc, vocab_size=vocab_size, n_params=0)
        print(f"  {name:15} tokens_per_char={tpc:.6f} vocab~{vocab_size} ({time.time()-t0:.1f}s)")

    # n_params needs an actual model instance per variant (depends on vocab_size);
    # build each once now (cheap, no training) purely to get an exact param count.
    for name, profile in profiles.items():
        gpt_config = GPTConfig(
            vocab_size=profile.vocab_size, block_size=block_size,
            n_layer=lm_cfg["n_layer"], n_head=lm_cfg["n_head"], n_embd=lm_cfg["n_embd"],
            dropout=lm_cfg["dropout"],
        )
        m = GPT(gpt_config)
        profile.n_params = m.num_parameters()
        del m
    print("Parameter counts:", {k: v.n_params for k, v in profiles.items()})

    fixed_chars_steps = compute_fixed_chars_steps(profiles, reference_variant, reference_steps, batch_size, block_size)
    fixed_flops_steps = compute_fixed_flops_steps(profiles, reference_variant, reference_steps, batch_size, block_size)
    print("fixed_chars steps per variant:", fixed_chars_steps)
    print("fixed_flops steps per variant:", fixed_flops_steps)

    def run_regime(regime_name, steps_per_variant, out_csv):
        rows = []
        for variant_name, max_steps in steps_per_variant.items():
            set_seed(cfg["seed"])
            profile = profiles[variant_name]
            train_tokens = train_token_cache[variant_name]
            dev_tokens = dev_token_cache[variant_name]
            stoi = build_vocab(train_tokens + ["<eos>", "<unk>"])

            def encode(tokens):
                return torch.tensor([stoi.get(t, stoi["<unk>"]) for t in tokens], dtype=torch.long)

            train_ids = encode(train_tokens)
            dev_ids = encode(dev_tokens)

            gpt_config = GPTConfig(
                vocab_size=len(stoi), block_size=block_size,
                n_layer=lm_cfg["n_layer"], n_head=lm_cfg["n_head"], n_embd=lm_cfg["n_embd"],
                dropout=lm_cfg["dropout"],
            )
            model = GPT(gpt_config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lm_cfg["learning_rate"])

            t0 = time.time()
            for step in range(max_steps):
                xb, yb = get_batch(train_ids, block_size, batch_size, device)
                logits, loss = model(xb, yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if step % lm_cfg["eval_interval"] == 0 or step == max_steps - 1:
                    model.eval()
                    with torch.no_grad():
                        xb_v, yb_v = get_batch(dev_ids, block_size, batch_size, device)
                        _, val_loss = model(xb_v, yb_v)
                    model.train()

                    val_loss_f = val_loss.item()
                    bits_per_token = val_loss_f / math.log(2)
                    bits_per_char = bits_per_token * profile.tokens_per_char
                    bits_per_byte = bits_per_char / bytes_per_char
                    elapsed = time.time() - t0
                    peak_mem = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else float("nan")

                    rows.append({
                        "regime": regime_name,
                        "variant": variant_name,
                        "steps_run_total": max_steps,
                        "step": step,
                        "train_loss": loss.item(),
                        "val_loss": val_loss_f,
                        "val_perplexity": float(torch.exp(val_loss).item()),
                        "bits_per_character": bits_per_char,
                        "bits_per_byte": bits_per_byte,
                        "tokens_per_char_used": profile.tokens_per_char,
                        "vocab_size": len(stoi),
                        "n_params": profile.n_params,
                        "wall_clock_sec": elapsed,
                        "peak_memory_mb": peak_mem,
                    })
                    print(f"[{regime_name}/{variant_name}] step {step}/{max_steps}: "
                          f"val_loss={val_loss_f:.4f} bits/char={bits_per_char:.4f} elapsed={elapsed:.1f}s", flush=True)

            print(f"[{regime_name}/{variant_name}] DONE ({max_steps} steps, {time.time()-t0:.1f}s)", flush=True)

            # Checkpoint after every variant so a partial run is still usable.
            out_path = root / "results" / out_csv
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"[checkpoint] wrote {out_path} ({len(rows)} rows so far)", flush=True)

    run_regime("fixed_chars", fixed_chars_steps, "lm_training_curves_fixed_chars.csv")
    run_regime("fixed_flops", fixed_flops_steps, "lm_training_curves_fixed_flops.csv")

    print("Done. results/lm_training_curves.csv (original fixed_steps run) was NOT modified.")


if __name__ == "__main__":
    main()
