"""Reference Cortical Cloud / CL1 (`cl-sdk`) deployment sketch for SFPE.

Demonstrates how to port Sign-Flipped Paired Echoes (SFPE) directly onto a real
Cortical Labs CL1 chip via `cl-sdk` (https://github.com/Cortical-Labs/cl-sdk) with
sub-millisecond hardware timing for the +-8..10 ms causal vs. anti-causal echoes.

NOTE: This file is a clean hardware deployment template — it requires `cl-sdk`
and either a live CL1 device or Cortical Cloud allocation to execute on real cells.
"""

from __future__ import annotations

import numpy as np

# 6 non-overlapping 2x2 electrode pads on the CL1 64-channel MEA (matching culture.py)
SENSORY_PADS = (
    [10, 11, 18, 19],  # S0 (enemy LEFT)
    [29, 30, 37, 38],  # S1 (enemy CENTER)
    [42, 43, 50, 51],  # S2 (enemy RIGHT)
)
MOTOR_PADS = (
    [12, 13, 20, 21],  # M0 -> MOVE_LEFT
    [44, 45, 52, 53],  # M1 -> ATTACK
    [25, 26, 33, 34],  # M2 -> MOVE_RIGHT
)


def run_sfpe_on_cl1(
    n_trials: int = 300,
    echo_delay_ms: float = 10.0,
    n_echoes: int = 3,
    stim_amplitude_ua: float = 1.5,
    pulse_width_us: float = 200.0,
    readout_window_ms: float = 45.0,
    blanking_ms: float = 5.0,
    iti_ms: float = 250.0,
) -> None:
    """Closed-loop SFPE trial loop using Cortical Labs' official `cl-sdk` API."""
    import cl  # Official Cortical Labs SDK (pip install cl-sdk)
    from .doom_env import VizDoomBasicTask
    from .feedback import decode_motor_argmax

    rng = np.random.default_rng(0)
    env = VizDoomBasicTask()

    # Biphasic charge-balanced stimulation pulse (safe for living human neurons)
    stim_design = cl.StimDesign(
        pulse_width_us,
        -stim_amplitude_ua,
        pulse_width_us,
        stim_amplitude_ua,
    )
    single_burst = cl.BurstDesign(1, 100)  # 1 pulse

    sensory_sets = [cl.ChannelSet(*pad) for pad in SENSORY_PADS]
    motor_sets = [cl.ChannelSet(*pad) for pad in MOTOR_PADS]
    motor_lookup = {ch: idx for idx, pad in enumerate(MOTOR_PADS) for ch in pad}

    with cl.open() as neurons:
        # 1. Pre-training offline frozen-decoder probe (no game, no feedback)
        #    Run 30 repeats x 3 sensory pads here and log baseline accuracy.

        # 2. Closed-loop ViZDoom + SFPE training (tick rate = 1000 Hz -> 1 ms resolution)
        ticks_per_ms = 1
        tick_hz = 1000 * ticks_per_ms
        trial = 0
        phase = "SENSORY"
        phase_ticks_left = 0
        s_curr = env.get_sensory_state()
        m_curr = 0
        r_curr = 1
        echo_idx = 0
        motor_counts = np.zeros(3, dtype=np.int32)

        for tick in neurons.loop(ticks_per_second=tick_hz):
            if trial >= n_trials:
                break

            if phase == "SENSORY":
                neurons.stim(sensory_sets[s_curr], stim_design, single_burst)
                motor_counts[:] = 0
                phase = "BLANKING"
                phase_ticks_left = int(blanking_ms * ticks_per_ms)

            elif phase == "BLANKING":
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    phase = "READOUT"
                    phase_ticks_left = int(readout_window_ms * ticks_per_ms)

            elif phase == "READOUT":
                for spike in tick.analysis.spikes:
                    m_id = motor_lookup.get(spike.channel)
                    if m_id is not None:
                        motor_counts[m_id] += 1
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    m_curr = decode_motor_argmax(motor_counts, rng)
                    outcome = env.step(m_curr)
                    r_curr = outcome.reward_sign
                    if outcome.done:
                        env.reset()
                    echo_idx = 0
                    phase = "PRE_ECHO_PAUSE"
                    phase_ticks_left = int(20 * ticks_per_ms)

            elif phase == "PRE_ECHO_PAUSE":
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    # Causal (r > 0): S first, then M after +echo_delay_ms
                    # Anti-causal (r < 0): M first, then S after +echo_delay_ms
                    first_set = sensory_sets[s_curr] if r_curr > 0 else motor_sets[m_curr]
                    neurons.stim(first_set, stim_design, single_burst)
                    phase = "ECHO_GAP"
                    phase_ticks_left = int(echo_delay_ms * ticks_per_ms)

            elif phase == "ECHO_GAP":
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    second_set = motor_sets[m_curr] if r_curr > 0 else sensory_sets[s_curr]
                    neurons.stim(second_set, stim_design, single_burst)
                    echo_idx += 1
                    if echo_idx < n_echoes:
                        phase = "ECHO_SPACING"
                        phase_ticks_left = int(40 * ticks_per_ms)
                    else:
                        phase = "ITI"
                        phase_ticks_left = int(iti_ms * ticks_per_ms)

            elif phase == "ECHO_SPACING":
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    first_set = sensory_sets[s_curr] if r_curr > 0 else motor_sets[m_curr]
                    neurons.stim(first_set, stim_design, single_burst)
                    phase = "ECHO_GAP"
                    phase_ticks_left = int(echo_delay_ms * ticks_per_ms)

            elif phase == "ITI":
                phase_ticks_left -= 1
                if phase_ticks_left <= 0:
                    trial += 1
                    s_curr = env.get_sensory_state()
                    phase = "SENSORY"

        # 3. 2.0-second washout + Post-training offline frozen-decoder probe

    env.close()
