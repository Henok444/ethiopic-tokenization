"""
Produces figures for results/figures/:
  - token-count comparison bar chart (tokenization_stats.csv)
  - Pareto plot: token/compute cost (X) vs. linguistic/LM performance (Y)
  - training curves per tokenizer variant (lm_training_curves.csv)
  - root-consistency comparison (root_consistency_results.csv)

Each plot is skipped with a clear message (not a crash) if its input CSV
does not exist yet.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def maybe_plot(csv_path: Path, plot_fn, label: str):
    if not csv_path.exists():
        print(f"[skip] {label}: {csv_path} not found yet.")
        return
    df = pd.read_csv(csv_path)
    plot_fn(df)
    print(f"[ok] {label}")


def plot_token_comparison(out_dir):
    def _fn(df):
        largest_n = df["merge_count"].max()
        sub = df[(df["merge_count"] == largest_n) & (df["split"] == "test")]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(sub["variant"], sub["tokens_per_word"])
        ax.set_ylabel("Tokens per word (test split)")
        ax.set_title(f"Token overhead by tokenizer variant (merge_count={largest_n})")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(out_dir / "token_count_comparison.png", dpi=150)
        plt.close(fig)
    return _fn


def plot_sequence_length_note(out_dir):
    # Placeholder note file: sequence-length distributions require raw
    # per-sentence token counts, saved separately once scripts/02 is
    # extended to dump per-sentence lengths (not just aggregate stats).
    (out_dir / "sequence_length_distributions_TODO.txt").write_text(
        "Sequence-length distribution plot requires per-sentence token "
        "counts (not just aggregate tokens_per_word). Extend "
        "scripts/02_tokenization_metrics.py to also dump a "
        "per-sentence-length CSV, then plot histograms per variant here.",
        encoding="utf-8",
    )


def plot_training_curves(out_dir):
    def _fn(df):
        fig, ax = plt.subplots(figsize=(9, 6))
        for (variant, regime), sub in df.groupby(["variant", "budget_regime"]):
            ax.plot(sub["step"], sub["val_loss"], label=f"{variant} ({regime})")
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation loss")
        ax.set_title("LM validation loss by tokenizer variant and budget regime")
        ax.legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(out_dir / "lm_training_curves.png", dpi=150)
        plt.close(fig)
    return _fn


def plot_root_consistency(out_dir):
    def _fn(df):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(df["variant"], df["any_shared_token_consistency"], label="any-shared-token")
        ax.set_ylabel("Root-token consistency")
        ax.set_title("Root-token consistency by tokenizer variant")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(out_dir / "root_consistency_comparison.png", dpi=150)
        plt.close(fig)
    return _fn


def plot_pareto(tok_df_path, root_df_path, out_dir):
    if not (tok_df_path.exists() and root_df_path.exists()):
        print("[skip] Pareto plot: needs both tokenization_stats.csv and root_consistency_results.csv")
        return
    tok_df = pd.read_csv(tok_df_path)
    root_df = pd.read_csv(root_df_path)
    largest_n = tok_df["merge_count"].max()
    tok_sub = tok_df[(tok_df["merge_count"] == largest_n) & (tok_df["split"] == "test")]
    merged = tok_sub.merge(root_df, on="variant", how="inner")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(merged["tokens_per_word"], merged["any_shared_token_consistency"])
    for _, row in merged.iterrows():
        ax.annotate(row["variant"], (row["tokens_per_word"], row["any_shared_token_consistency"]))
    ax.set_xlabel("Tokens per word (token/compute cost proxy)")
    ax.set_ylabel("Root-token consistency (linguistic performance proxy)")
    ax.set_title("Pareto: token overhead vs. root-consistency")
    plt.tight_layout()
    fig.savefig(out_dir / "pareto_token_cost_vs_performance.png", dpi=150)
    plt.close(fig)
    print("[ok] Pareto plot")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None,
                         help="Accepted for consistency with other scripts' CLI; "
                              "this script only reads/writes under --results-dir "
                              "(config's results location is always ./results).")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    results_dir = root / args.results_dir
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    maybe_plot(results_dir / "tokenization_stats.csv", plot_token_comparison(fig_dir), "token count comparison")
    maybe_plot(results_dir / "lm_training_curves.csv", plot_training_curves(fig_dir), "LM training curves")
    maybe_plot(results_dir / "root_consistency_results.csv", plot_root_consistency(fig_dir), "root consistency comparison")
    plot_pareto(results_dir / "tokenization_stats.csv", results_dir / "root_consistency_results.csv", fig_dir)
    plot_sequence_length_note(fig_dir)


if __name__ == "__main__":
    main()
