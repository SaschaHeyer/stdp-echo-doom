"""Main experimental suite for Sign-Flipped Paired Echoes (SFPE) in BL-1 + ViZDoom.

Runs:
1. Full multi-seed benchmark across 5 independent cultures x 6 conditions:
   - sfpe (ours)
   - sfpe_causal_only (ablation without anti-causal timing reversal)
   - dishbrain_fep (DishBrain predictable vs unpredictable baseline)
   - shuffled_feedback (control: identical pulses, randomized reward sign)
   - no_feedback (control: unsupervised STDP only)
   - no_cells_random (control: rate-matched Poisson spikes, no biological cells)
2. Stress Test A: Reversal learning (Mapping A -> Mapping B without resetting culture)
3. Stress Test B: Hard opposite-side polysynaptic mapping & axonal conduction delays

Every biological run evaluates:
- Pre/post 2.0-second silent washout spontaneous firing rate (Hz)
- Pre/post offline frozen-decoder probe accuracy (STDP OFF, no game, no feedback)
- Pre/post frozen ViZDoom basic.cfg evaluation (correct-action %, kill %, steps, reward)
- Online ViZDoom learning curve (correct-action % over training)
- Direct synaptic weight specificity (target vs off-target W_exc)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .culture import CorticalCulture, CultureConfig
from .doom_env import VizDoomBasicTask
from .feedback import ALL_CONDITIONS, apply_feedback, decode_motor_argmax

# Action mappings: motor_to_action[motor_pad_idx] = doom_action_idx
# Since optimal doom_action == sensory_state (0=LEFT, 1=ATTACK, 2=RIGHT),
# target_motor[s] is the motor pad m such that motor_to_action[m] == s.
MAPPING_A = (0, 1, 2)  # Clockwise adjacent: S0->M0, S1->M1, S2->M2 (~400-447 um)
MAPPING_B = (1, 2, 0)  # Counter-clockwise adjacent: S0->M2, S1->M0, S2->M1 (~400-447 um)
MAPPING_OPP = (2, 0, 1)  # Opposite across array: S0->M1, S1->M2, S2->M0 (~800-894 um)


def target_motor_map(motor_to_action: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return tuple where target[s] is the motor pad that produces optimal action s."""
    inv = [0, 0, 0]
    for m_idx, act_idx in enumerate(motor_to_action):
        inv[act_idx] = m_idx
    return (inv[0], inv[1], inv[2])


def offline_probe(
    culture: CorticalCulture | None,
    motor_to_action: tuple[int, int, int],
    rng: np.random.Generator,
    n_per_class: int = 20,
    washout_ms: int = 2000,
    iti_ms: int = 200,
    random_rate: float = 2.0,
) -> dict[str, Any]:
    """Silicon-free offline frozen-decoder probe (no game, no feedback, STDP OFF).

    A 2.0 s silent washout before probing guarantees that short-term synaptic
    depression (tau_rec = 800 ms) and NMDA currents (tau = 100 ms) have relaxed
    back to baseline, isolating durable STDP weight changes.
    """
    spont_hz = 0.0
    if culture is not None:
        spont_hz = culture.run_quiet_ms(washout_ms, enable_stdp=False)

    target = target_motor_map(motor_to_action)
    conf = np.zeros((3, 3), dtype=int)
    correct = 0
    total = 0

    for _ in range(n_per_class):
        order = rng.permutation(3)
        for s in order:
            s_i = int(s)
            if culture is not None:
                mc = culture.sense_and_read(s_i, enable_stdp=False)
                culture.run_quiet_ms(iti_ms, enable_stdp=False)
            else:
                mc = rng.poisson(random_rate, size=3).astype(np.float32)
            m = decode_motor_argmax(mc, rng)
            act = motor_to_action[m]
            conf[s_i, act] += 1
            if m == target[s_i]:
                correct += 1
            total += 1

    return {
        "accuracy": correct / max(1, total),
        "spont_rate_hz": spont_hz,
        "confusion": conf.tolist(),
    }


def eval_vizdoom_frozen(
    culture: CorticalCulture | None,
    motor_to_action: tuple[int, int, int],
    rng: np.random.Generator,
    seed: int,
    n_episodes: int = 15,
    max_steps_per_ep: int = 25,
    iti_ms: int = 120,
    random_rate: float = 2.0,
) -> dict[str, float]:
    """Evaluate frozen culture (STDP OFF, feedback OFF) on real ViZDoom basic.cfg."""
    env = VizDoomBasicTask(max_steps_per_ep=max_steps_per_ep, seed=10_000 + seed)
    kills = 0
    total_correct = 0
    total_steps = 0
    ep_steps_list = []
    ep_rewards = []

    try:
        for _ in range(n_episodes):
            s = env.reset()
            steps = 0
            ep_killed = False
            while steps < max_steps_per_ep:
                if culture is not None:
                    mc = culture.sense_and_read(s, enable_stdp=False)
                    culture.run_quiet_ms(iti_ms, enable_stdp=False)
                else:
                    mc = rng.poisson(random_rate, size=3).astype(np.float32)
                m = decode_motor_argmax(mc, rng)
                act = motor_to_action[m]
                out = env.step(act)
                total_correct += int(out.is_correct)
                total_steps += 1
                steps += 1
                if out.killed:
                    ep_killed = True
                if out.done:
                    break
                s = env.get_sensory_state()
            kills += int(ep_killed)
            ep_steps_list.append(steps)
            ep_rewards.append(env.get_total_reward())
    finally:
        env.close()

    return {
        "correct_action_frac": total_correct / max(1, total_steps),
        "kill_rate": kills / max(1, n_episodes),
        "mean_steps": float(np.mean(ep_steps_list)),
        "mean_reward": float(np.mean(ep_rewards)),
    }


def train_vizdoom_closed_loop(
    culture: CorticalCulture | None,
    condition: str,
    motor_to_action: tuple[int, int, int],
    rng: np.random.Generator,
    seed: int,
    n_steps: int = 240,
    n_echoes: int = 3,
    iti_ms: int = 200,
    random_rate: float = 2.0,
) -> dict[str, Any]:
    """Run closed-loop ViZDoom training with STDP ON and condition-specific feedback."""
    env = VizDoomBasicTask(max_steps_per_ep=30, seed=20_000 + seed)
    s = env.reset()

    step_correct: list[int] = []
    step_reward_sign: list[int] = []
    episodes_done = 0
    episodes_killed = 0

    try:
        for _ in range(n_steps):
            if culture is not None:
                mc = culture.sense_and_read(s, enable_stdp=True)
            else:
                mc = rng.poisson(random_rate, size=3).astype(np.float32)

            m = decode_motor_argmax(mc, rng)
            act = motor_to_action[m]
            out = env.step(act)
            step_correct.append(int(out.is_correct))
            step_reward_sign.append(int(out.reward_sign))

            if culture is not None:
                # 20 ms pre-feedback pause (mirrors CL1 round-trip + trace decay)
                culture.run_quiet_ms(20, enable_stdp=True)
                apply_feedback(
                    culture=culture,
                    condition=condition,
                    sensory_idx=s,
                    motor_idx=m,
                    reward_sign=out.reward_sign,
                    rng=rng,
                    n_echoes=n_echoes,
                )
                # Inter-trial recovery so STP partially recovers
                culture.run_quiet_ms(iti_ms, enable_stdp=True)

            if out.done:
                episodes_done += 1
                if out.killed:
                    episodes_killed += 1
                s = env.reset()
            else:
                s = env.get_sensory_state()
    finally:
        env.close()

    q = max(1, n_steps // 4)
    # Bin accuracy in 20-step windows for plotting
    bin_size = 20
    curve = [
        float(np.mean(step_correct[i : i + bin_size]))
        for i in range(0, len(step_correct), bin_size)
    ]

    return {
        "n_steps": n_steps,
        "online_acc_all": float(np.mean(step_correct)),
        "online_acc_first_q": float(np.mean(step_correct[:q])),
        "online_acc_last_q": float(np.mean(step_correct[-q:])),
        "online_pos_reward_frac": float(np.mean([1 if r > 0 else 0 for r in step_reward_sign])),
        "episodes_done": episodes_done,
        "episodes_killed": episodes_killed,
        "online_curve_20step": curve,
    }


def run_single_condition(
    seed: int,
    condition: str,
    motor_to_action: tuple[int, int, int] = MAPPING_A,
    n_train_steps: int = 300,
    n_probe_per_class: int = 20,
    n_eval_episodes: int = 15,
    use_axonal_delays: bool = False,
) -> dict[str, Any]:
    """Run one complete (seed, condition) experiment from fresh culture to post-eval."""
    t0 = time.perf_counter()
    # Deterministic cross-process seed (immune to PYTHONHASHSEED randomization)
    cond_offset = zlib.crc32(condition.encode("utf-8")) % 997
    rng = np.random.default_rng(1000 * seed + cond_offset)

    if condition == "no_cells_random":
        culture = None
    else:
        cfg = CultureConfig(use_axonal_delays=use_axonal_delays)
        culture = CorticalCulture(seed=seed, config=cfg)

    target = target_motor_map(motor_to_action)

    # Pre-training offline probe (includes 2s settle/washout)
    pre_probe = offline_probe(culture, motor_to_action, rng, n_per_class=n_probe_per_class)
    pre_doom = eval_vizdoom_frozen(
        culture, motor_to_action, rng, seed=seed, n_episodes=n_eval_episodes
    )
    pre_weights = culture.weight_specificity(target) if culture is not None else {}

    # Closed-loop ViZDoom training
    train_stats = train_vizdoom_closed_loop(
        culture=culture,
        condition=condition,
        motor_to_action=motor_to_action,
        rng=rng,
        seed=seed,
        n_steps=n_train_steps,
    )

    # Post-training offline probe (includes 2s washout, STDP OFF)
    post_probe = offline_probe(culture, motor_to_action, rng, n_per_class=n_probe_per_class)
    post_doom = eval_vizdoom_frozen(
        culture, motor_to_action, rng, seed=seed + 500, n_episodes=n_eval_episodes
    )
    post_weights = culture.weight_specificity(target) if culture is not None else {}

    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "condition": condition,
        "motor_to_action": list(motor_to_action),
        "use_axonal_delays": use_axonal_delays,
        "elapsed_s": round(elapsed, 2),
        "pre_probe": pre_probe,
        "post_probe": post_probe,
        "delta_probe_acc": post_probe["accuracy"] - pre_probe["accuracy"],
        "pre_doom": pre_doom,
        "post_doom": post_doom,
        "delta_doom_acc": post_doom["correct_action_frac"] - pre_doom["correct_action_frac"],
        "train": train_stats,
        "pre_weights": pre_weights,
        "post_weights": post_weights,
    }


def run_reversal_test(
    seed: int,
    n_train_steps: int = 300,
    n_probe_per_class: int = 20,
    n_eval_episodes: int = 15,
) -> dict[str, Any]:
    """Stress Test A: Learn Mapping A, then flip rules to Mapping B WITHOUT resetting culture."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(7000 + seed)
    culture = CorticalCulture(seed=seed, config=CultureConfig())

    # Phase 1: Mapping A (clockwise neighbors)
    tA = target_motor_map(MAPPING_A)
    pre_A = offline_probe(culture, MAPPING_A, rng, n_per_class=n_probe_per_class)
    train_A = train_vizdoom_closed_loop(
        culture, "sfpe", MAPPING_A, rng, seed=seed, n_steps=n_train_steps
    )
    post_A = offline_probe(culture, MAPPING_A, rng, n_per_class=n_probe_per_class)
    doom_A = eval_vizdoom_frozen(culture, MAPPING_A, rng, seed=seed + 100, n_episodes=n_eval_episodes)
    w_A = culture.weight_specificity(tA)

    # Phase 2: Flip game wiring to Mapping B (counter-clockwise neighbors) — NO weight reset!
    tB = target_motor_map(MAPPING_B)
    pre_B = offline_probe(culture, MAPPING_B, rng, n_per_class=n_probe_per_class)
    train_B = train_vizdoom_closed_loop(
        culture, "sfpe", MAPPING_B, rng, seed=seed + 200, n_steps=n_train_steps
    )
    post_B = offline_probe(culture, MAPPING_B, rng, n_per_class=n_probe_per_class)
    doom_B = eval_vizdoom_frozen(culture, MAPPING_B, rng, seed=seed + 300, n_episodes=n_eval_episodes)
    w_B = culture.weight_specificity(tB)

    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phase1_mapping_A": {
            "pre_probe_acc": pre_A["accuracy"],
            "post_probe_acc": post_A["accuracy"],
            "post_spont_hz": post_A["spont_rate_hz"],
            "post_doom": doom_A,
            "train_curve": train_A["online_curve_20step"],
            "weights": w_A,
        },
        "phase2_mapping_B_reversal": {
            "pre_probe_acc": pre_B["accuracy"],
            "post_probe_acc": post_B["accuracy"],
            "post_spont_hz": post_B["spont_rate_hz"],
            "post_doom": doom_B,
            "train_curve": train_B["online_curve_20step"],
            "weights": w_B,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFPE BL-1 + ViZDoom experiments.")
    parser.add_argument(
        "--mode",
        choices=["benchmark", "reversal", "stress", "single"],
        default="benchmark",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--conditions", type=str, nargs="+", default=list(ALL_CONDITIONS))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--probe-per-class", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    if args.mode in ("benchmark", "single"):
        results = []
        for seed in args.seeds:
            for cond in args.conditions:
                print(f"[benchmark] seed={seed} cond={cond} ...", flush=True)
                res = run_single_condition(
                    seed=seed,
                    condition=cond,
                    motor_to_action=MAPPING_A,
                    n_train_steps=args.steps,
                    n_probe_per_class=args.probe_per_class,
                    n_eval_episodes=args.eval_episodes,
                )
                print(
                    f"  -> probe {res['pre_probe']['accuracy']*100:4.1f}% -> "
                    f"{res['post_probe']['accuracy']*100:4.1f}% "
                    f"(Δ={res['delta_probe_acc']*100:+5.1f}%) | "
                    f"doom_acc {res['pre_doom']['correct_action_frac']*100:4.1f}% -> "
                    f"{res['post_doom']['correct_action_frac']*100:4.1f}% | "
                    f"kills {res['post_doom']['kill_rate']*100:4.0f}% | "
                    f"spont {res['post_probe']['spont_rate_hz']:.2f} Hz | "
                    f"{res['elapsed_s']:.1f}s",
                    flush=True,
                )
                results.append(res)
        out_path = out_dir / f"benchmark{suffix}.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_path}", flush=True)

    elif args.mode == "reversal":
        results = []
        for seed in args.seeds:
            print(f"[reversal] seed={seed} ...", flush=True)
            res = run_reversal_test(
                seed=seed,
                n_train_steps=args.steps,
                n_probe_per_class=args.probe_per_class,
                n_eval_episodes=args.eval_episodes,
            )
            p1 = res["phase1_mapping_A"]
            p2 = res["phase2_mapping_B_reversal"]
            print(
                f"  -> MapA: {p1['pre_probe_acc']*100:4.1f}% -> {p1['post_probe_acc']*100:4.1f}% | "
                f"Flip->MapB: {p2['pre_probe_acc']*100:4.1f}% -> {p2['post_probe_acc']*100:4.1f}% "
                f"(doom_acc={p2['post_doom']['correct_action_frac']*100:4.1f}%) | {res['elapsed_s']:.1f}s",
                flush=True,
            )
            results.append(res)
        out_path = out_dir / f"reversal{suffix}.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_path}", flush=True)

    elif args.mode == "stress":
        # Stress Test B1: Hard opposite-side polysynaptic mapping (800-894 um)
        # Stress Test B2: Realistic axonal conduction delays (v_axon = 300 um/ms) on Mapping A
        results = {"opposite_mapping": [], "axonal_delays": []}
        for seed in args.seeds:
            print(f"[stress: opposite_mapping] seed={seed} ...", flush=True)
            r_opp = run_single_condition(
                seed=seed,
                condition="sfpe",
                motor_to_action=MAPPING_OPP,
                n_train_steps=args.steps,
                n_probe_per_class=args.probe_per_class,
                n_eval_episodes=args.eval_episodes,
                use_axonal_delays=False,
            )
            print(
                f"  -> opp probe {r_opp['pre_probe']['accuracy']*100:4.1f}% -> "
                f"{r_opp['post_probe']['accuracy']*100:4.1f}% | "
                f"doom_acc {r_opp['post_doom']['correct_action_frac']*100:4.1f}% | {r_opp['elapsed_s']:.1f}s",
                flush=True,
            )
            results["opposite_mapping"].append(r_opp)

            print(f"[stress: axonal_delays] seed={seed} ...", flush=True)
            r_del = run_single_condition(
                seed=seed,
                condition="sfpe",
                motor_to_action=MAPPING_A,
                n_train_steps=args.steps,
                n_probe_per_class=args.probe_per_class,
                n_eval_episodes=args.eval_episodes,
                use_axonal_delays=True,
            )
            print(
                f"  -> del probe {r_del['pre_probe']['accuracy']*100:4.1f}% -> "
                f"{r_del['post_probe']['accuracy']*100:4.1f}% | "
                f"doom_acc {r_del['post_doom']['correct_action_frac']*100:4.1f}% | {r_del['elapsed_s']:.1f}s",
                flush=True,
            )
            results["axonal_delays"].append(r_del)

        out_path = out_dir / f"stress{suffix}.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
