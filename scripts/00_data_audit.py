"""
Data + codepoint audit script.

Two parts:
  1. Codepoint audit of the full Ethiopic Unicode block (U+1200-U+137F).
     Runs unconditionally -- does not require the corpus.
  2. Corpus profiling (line/word/char counts, encoding check, sample
     lines, Ethiopic-character coverage, punctuation/digit/Latin
     pass-through confirmation). Requires data/amharic.{train,dev,test}.clean.text.
     If those files are not present yet, this part is skipped with a
     clear message rather than failing silently or fabricating numbers.

Usage:
    python scripts/00_data_audit.py --config config/experiment_config.yaml
"""

import argparse
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ethiopic_tokenizer import (
    EthiopicTokenizer,
    ETHIOPIC_START,
    ETHIOPIC_END,
    _ROW_TABLE,
    _CODEPOINT_TO_ROW_OFFSET,
    _is_passthrough,
)


def audit_codepoints():
    lines = []
    lines.append("## Codepoint audit (Ethiopic block U+1200-U+137F)\n")

    total = ETHIOPIC_END - ETHIOPIC_START + 1
    assigned_syllables = len(_CODEPOINT_TO_ROW_OFFSET)
    passthrough = sum(1 for cp in range(ETHIOPIC_START, ETHIOPIC_END + 1) if _is_passthrough(cp))

    unassigned_or_other = 0
    unassigned_list = []
    for cp in range(ETHIOPIC_START, ETHIOPIC_END + 1):
        if cp in _CODEPOINT_TO_ROW_OFFSET or _is_passthrough(cp):
            continue
        unassigned_or_other += 1
        try:
            name = unicodedata.name(chr(cp))
        except ValueError:
            name = "UNASSIGNED"
        unassigned_list.append((cp, name))

    lines.append(f"- Total codepoints in range: {total}")
    lines.append(f"- Assigned ETHIOPIC SYLLABLE characters (factorizable): {assigned_syllables}")
    lines.append(f"- Non-syllabic pass-through characters (punctuation/numerals/marks): {passthrough}")
    lines.append(f"- Remaining unassigned/other codepoints: {unassigned_or_other}")

    row_widths = Counter(len(offsets) for offsets in _ROW_TABLE.values())
    lines.append(f"\n- Row width distribution (num rows with N assigned syllables):")
    for width in sorted(row_widths):
        lines.append(f"  - width {width}: {row_widths[width]} rows")

    irregular_rows = {b: o for b, o in _ROW_TABLE.items() if len(o) != 8}
    lines.append(f"\n- Irregular (non-8-wide) rows: {len(irregular_rows)}")
    for base, offsets in sorted(irregular_rows.items()):
        lines.append(f"  - 0x{base:04X}: assigned offsets {offsets} (missing {[o for o in range(8) if o not in offsets]})")

    lines.append(
        "\n**Conclusion:** the naive `(codepoint - 0x1200) % 8` scheme is INCORRECT for "
        f"{len(irregular_rows)} irregular rows (labialized sub-series) and for all "
        f"{passthrough} non-syllabic codepoints (punctuation, wordspace, numerals, "
        "combining marks). The fixed `EthiopicTokenizer` in src/ethiopic_tokenizer.py "
        "uses an audit-derived per-row table instead, refuses to fabricate unassigned "
        "codepoints during defactorization, and passes non-syllabic codepoints through "
        "unchanged. See that module's docstring for full detail."
    )
    return "\n".join(lines)


def audit_corpus(data_dir: Path, sample_size: int = 20, roundtrip_sample: int = 5000, seed: int = 0):
    splits = {
        "train": data_dir / "amharic.train.clean.text",
        "dev": data_dir / "amharic.dev.clean.text",
        "test": data_dir / "amharic.test.clean.text",
    }
    missing = [str(p) for p in splits.values() if not p.exists()]
    if missing:
        return (
            "## Corpus profiling\n\n"
            "**SKIPPED — data files not present yet.** Expected:\n"
            + "\n".join(f"- {m}" for m in missing)
            + "\n\nRe-run this script once the data/ files are in place."
        )

    lines_out = ["## Corpus profiling\n"]
    tokenizer = EthiopicTokenizer()
    rng = random.Random(seed)
    all_train_lines = None

    for split_name, path in splits.items():
        with path.open("r", encoding="utf-8", errors="strict") as f:
            raw_lines = [l.rstrip("\n") for l in f]
        lines = [l for l in raw_lines if l.strip()]
        num_lines = len(lines)
        num_words = sum(len(l.split(" ")) for l in lines)
        num_chars = sum(len(l) for l in lines)

        eth_chars = 0
        for l in lines:
            for ch in l:
                cp = ord(ch)
                if ETHIOPIC_START <= cp <= ETHIOPIC_END:
                    eth_chars += 1
        eth_fraction = eth_chars / num_chars if num_chars else float("nan")

        lines_out.append(f"### {split_name}")
        lines_out.append(f"- Path: `{path}`")
        lines_out.append(f"- Lines: {num_lines}")
        lines_out.append(f"- Words (whitespace-split): {num_words}")
        lines_out.append(f"- Characters: {num_chars}")
        lines_out.append(f"- Ethiopic-block character fraction: {eth_fraction:.4f}")
        lines_out.append("- Encoding: confirmed UTF-8 (strict decode succeeded)\n")

        if split_name == "train":
            all_train_lines = lines

    sample = rng.sample(all_train_lines, min(sample_size, len(all_train_lines)))
    lines_out.append(f"### Sample of {len(sample)} random train lines")
    for s in sample:
        lines_out.append(f"- {s}")

    # Roundtrip losslessness on a large real-corpus sample (required by
    # Roundtrip check on real corpus lines.
    rt_sample = rng.sample(all_train_lines, min(roundtrip_sample, len(all_train_lines)))
    failures = []
    for s in rt_sample:
        try:
            factorized = tokenizer.factorize(s)
            reconstructed = tokenizer.defactorize(factorized)
            if reconstructed != s:
                failures.append(s)
        except Exception as e:
            failures.append(f"{s}  [EXCEPTION: {e}]")

    pass_rate = 1 - (len(failures) / len(rt_sample)) if rt_sample else float("nan")
    lines_out.append(f"\n### Roundtrip losslessness on {len(rt_sample)} random train lines")
    lines_out.append(f"- Pass rate: {pass_rate:.6f}")
    if failures:
        lines_out.append(f"- First 10 failures:")
        for f in failures[:10]:
            lines_out.append(f"  - {f}")

    return "\n".join(lines_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment_config.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="results/00_data_audit.md")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data_dir
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sections = []
    sections.append("# Data and Codepoint Audit\n")
    sections.append(audit_codepoints())
    sections.append("\n\n" + audit_corpus(data_dir))

    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n" + "=" * 70)
    print(sections[1])


if __name__ == "__main__":
    main()
