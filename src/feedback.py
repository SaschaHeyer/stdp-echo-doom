"""Feedback protocols and experimental controls for closed-loop cortical learning.

Every protocol receives ONLY:
- sensory_idx: which sensory pad was just stimulated
- motor_idx: which motor pad won the frozen 0-parameter argmax readout
- reward_sign: scalar RL outcome in {+1, -1} (never the optimal action index!)

Conditions:
1. sfpe              : Sign-Flipped Paired Echoes (causal S->M on r=+1, anti-causal M->S on r=-1)
2. sfpe_causal_only  : Ablation — causal echo on r=+1, silence on r=-1 (tests necessity of timing reversal)
3. dishbrain_fep     : Baseline — DishBrain predictable (r=+1) vs unpredictable (r=-1) stimulation
4. shuffled_feedback : Control 1 — SFPE pulses with randomized 50/50 reward sign
5. no_feedback       : Control 2 — Unsupervised STDP only (zero feedback stimulation)
6. no_cells_random   : Control 3 — Replace biological spikes with rate-matched Poisson noise
"""

from __future__ import annotations

import numpy as np

from .culture import CorticalCulture

ALL_CONDITIONS: tuple[str, ...] = (
    "sfpe",
    "sfpe_causal_only",
    "dishbrain_fep",
    "shuffled_feedback",
    "no_feedback",
    "no_cells_random",
)


def decode_motor_argmax(motor_counts: np.ndarray, rng: np.random.Generator) -> int:
    """Zero-parameter, zero-bias symmetric winner-take-all decoder.

    Cannot act as a policy head: no weights, no bias, no running normalization.
    Ties (including all-zero silence) are broken uniformly at random.
    """
    max_val = float(np.max(motor_counts))
    winners = np.flatnonzero(motor_counts == max_val)
    if len(winners) == 1:
        return int(winners[0])
    return int(rng.choice(winners))


def apply_feedback(
    culture: CorticalCulture,
    condition: str,
    sensory_idx: int,
    motor_idx: int,
    reward_sign: int,
    rng: np.random.Generator,
    n_echoes: int = 3,
) -> None:
    """Apply condition-specific feedback stimulation to the culture."""
    if condition == "sfpe":
        culture.deliver_paired_echo(
            sensory_idx=sensory_idx,
            motor_idx=motor_idx,
            causal=(reward_sign > 0),
            n_repeats=n_echoes,
            enable_stdp=True,
        )
    elif condition == "sfpe_causal_only":
        if reward_sign > 0:
            culture.deliver_paired_echo(
                sensory_idx=sensory_idx,
                motor_idx=motor_idx,
                causal=True,
                n_repeats=n_echoes,
                enable_stdp=True,
            )
        else:
            # Same elapsed duration (150 ms) with silence
            culture.run_quiet_ms(50 * n_echoes, enable_stdp=True)
    elif condition == "dishbrain_fep":
        culture.deliver_dishbrain_fep(
            predictable=(reward_sign > 0),
            n_repeats=n_echoes,
            enable_stdp=True,
        )
    elif condition == "shuffled_feedback":
        fake_causal = bool(rng.integers(0, 2) == 1)
        culture.deliver_paired_echo(
            sensory_idx=sensory_idx,
            motor_idx=motor_idx,
            causal=fake_causal,
            n_repeats=n_echoes,
            enable_stdp=True,
        )
    elif condition == "no_feedback":
        culture.run_quiet_ms(50 * n_echoes, enable_stdp=True)
    elif condition == "no_cells_random":
        # No biological culture to stimulate
        pass
    else:
        raise ValueError(f"Unknown condition: {condition!r}")
