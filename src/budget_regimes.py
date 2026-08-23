"""
budget_regimes.py

Standalone, framework-agnostic helper functions for the fixed_chars and
fixed_flops training-budget regimes.
"""

This module has NO dependency on the actual tokenizer/model code — it only
does the budget arithmetic. Drop it into src/ and import the two public
functions from your training script. Each function is pure (no I/O, no
randomness) so it can be unit-tested and trusted without needing the real
corpus or GPU.

Design note on why this exists as a separate module:
Under fixed_steps, every variant runs the same number of optimizer steps and
therefore sees the same number of TOKENS per step (batch_size * block_size),
but tokenizers with fewer tokens/character cover MORE raw text per step.
That is the exact confound flagged in the paper and in RESULTS_SUMMARY.md.
fixed_chars and fixed_flops instead pick a per-variant step count so that
each variant sees an equal amount of "real" text or "real" compute,
respectively.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass
class VariantProfile:
    """Everything needed about one tokenizer variant to compute matched budgets."""
    name: str
    tokens_per_char: float      # from tokenization_stats.csv at the merge_count used for the LM run
    vocab_size: int             # used to estimate parameter count if params not given directly
    n_params: int                # exact parameter count if already known (preferred over estimating)


def compute_fixed_chars_steps(
    variants: Dict[str, VariantProfile],
    reference_variant: str,
    reference_steps: int,
    batch_size: int,
    block_size: int,
) -> Dict[str, int]:
    """
    Compute, for every variant, the number of optimizer steps needed so that
    every variant sees the SAME total number of raw characters of training
    text as `reference_variant` saw over `reference_steps` steps.

    tokens_seen(variant, steps) = steps * batch_size * block_size
    chars_seen(variant, steps)  = tokens_seen / tokens_per_char[variant]

    We hold chars_seen constant across variants and solve for steps:

        steps[v] = reference_chars_target / (batch_size * block_size / tokens_per_char[v])
                 = reference_chars_target * tokens_per_char[v] / (batch_size * block_size)

    where reference_chars_target is chars_seen(reference_variant, reference_steps).

    Returns a dict {variant_name: steps}, rounded up to the nearest integer
    step so every variant sees AT LEAST the reference character budget (never
    less, since undershooting is worse for a fair comparison than a small
    overshoot of a few tokens).
    """
    if reference_variant not in variants:
        raise ValueError(f"reference_variant '{reference_variant}' not in variants")

    tokens_per_step = batch_size * block_size
    ref_profile = variants[reference_variant]
    ref_tokens_seen = reference_steps * tokens_per_step
    ref_chars_target = ref_tokens_seen / ref_profile.tokens_per_char

    steps_per_variant = {}
    for name, profile in variants.items():
        tokens_needed = ref_chars_target * profile.tokens_per_char
        steps_needed = tokens_needed / tokens_per_step
        steps_per_variant[name] = max(1, _round_up(steps_needed))

    return steps_per_variant


def compute_fixed_flops_steps(
    variants: Dict[str, VariantProfile],
    reference_variant: str,
    reference_steps: int,
    batch_size: int,
    block_size: int,
) -> Dict[str, int]:
    """
    Compute, for every variant, the number of optimizer steps needed so that
    every variant uses the SAME approximate total training FLOPs as
    `reference_variant` used over `reference_steps` steps.

    Uses the standard transformer FLOPs-per-token approximation:
        flops_per_token ~= 6 * n_params   (forward + backward, standard approximation
                                            for a dense transformer, ignoring embedding-
                                            table lookup cost, which is negligible here)

    flops(variant, steps) = steps * batch_size * block_size * 6 * n_params[variant]

    We hold total FLOPs constant across variants and solve for steps:

        steps[v] = reference_flops_target / (batch_size * block_size * 6 * n_params[v])

    Because n_params only varies by about 7% across variants here (per the
    paper's Table on vocabulary/parameter counts), this regime will look
    very close to fixed_steps -- that's expected and worth stating explicitly
    in the results writeup, not a bug. fixed_chars is the regime most likely
    to actually move the numbers, since tokens_per_char varies far more
    (roughly 0.51 to 0.72) than n_params does.
    """
    if reference_variant not in variants:
        raise ValueError(f"reference_variant '{reference_variant}' not in variants")

    tokens_per_step = batch_size * block_size
    ref_profile = variants[reference_variant]
    ref_flops_per_step = tokens_per_step * 6 * ref_profile.n_params
    ref_flops_target = reference_steps * ref_flops_per_step

    steps_per_variant = {}
    for name, profile in variants.items():
        flops_per_step = tokens_per_step * 6 * profile.n_params
        steps_needed = ref_flops_target / flops_per_step
        steps_per_variant[name] = max(1, _round_up(steps_needed))

    return steps_per_variant


def _round_up(x: float) -> int:
    import math
    return int(math.ceil(x))
