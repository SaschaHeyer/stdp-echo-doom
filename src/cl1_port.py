"""Runnable Cortical Cloud / CL1 (`cl-sdk`) deployment script for SFPE.

Implements the complete Sign-Flipped Paired Echoes (SFPE) protocol for real
Cortical Labs CL1 hardware via `cl-sdk` (https://github.com/Cortical-Labs/cl-sdk):

- Zero trainable silicon parameters (fixed 2x2 electrode pads, raw argmax decoder).
- Strict 1,000 Hz (1 ms) biOS real-time loop safety: ViZDoom stepping and episode
  resets run asynchronously on a dedicated background worker thread so the biOS
  tick loop never stalls past its 1.0 ms deadline.
- Supports all hardware validation protocols:
    * Pre- and post-training offline frozen-decoder probes (5 s silent washout,
      no game, no feedback, 60 interleaved trials).
    * --condition sfpe | shuffled | causal_only | no_feedback
    * --reversal (Phase 1 Mapping A -> washout/probe -> Phase 2 Mapping B flip
      without resetting or recalibrating, -> washout/probe).
    * Native `neurons.record(...)` H5 recording and event datastream logging.
- Electrophysiology notes for live human iPSC cortical cultures:
    * Single 200 us charge-balanced biphasic pulse (`BurstDesign(1, 100)`) uses
      5-10 ms artifact blanking (unlike `doom-neuron`'s 50 ms wait for multi-pulse
      frequency bursts).
    * Default anti-causal delay (16 ms) is intentionally slightly wider than causal
      delay (10 ms) to clear ~3-5 ms antidromic collision / somatic refractory
      effects at S_k while remaining well inside biological tau_minus (~25-35 ms).
    * Default trial budget is 1,200 steps/phase (~10-12 min) to match biological
      cortical STDP step sizes (~0.5-1% per spike pair, Bi & Poo 1998).

Example usage on CL1 / Cortical Cloud:
    python -m src.cl1_port --condition sfpe --trials 1200 --reversal --recording-path /data/recordings/sfpe

Local dry-run without CL1 hardware (verifies full state machine & timing):
    python -m src.cl1_port --mock-cl --env-mode synthetic --trials 30 --probe-per-class 5 --reversal
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .feedback import decode_motor_argmax

# CL1 hardware forbidden channels (4 corners + reference)
FORBIDDEN_CL1_CHANNELS = frozenset({0, 4, 7, 56, 63})

# 6 non-overlapping 2x2 electrode pads in a 3-fold symmetric ring on the 8x8 CL1 array.
# Every sensory pad sits ~400-447 um from two adjacent motor pads (Mapping A & Mapping B).
SENSORY_PADS: tuple[tuple[int, ...], ...] = (
    (10, 11, 18, 19),  # S0 (enemy LEFT)
    (29, 30, 37, 38),  # S1 (enemy CENTER)
    (42, 43, 50, 51),  # S2 (enemy RIGHT)
)
MOTOR_PADS: tuple[tuple[int, ...], ...] = (
    (12, 13, 20, 21),  # M0
    (44, 45, 52, 53),  # M1
    (25, 26, 33, 34),  # M2
)

MAPPING_A: tuple[int, int, int] = (0, 1, 2)  # Clockwise: S0->M0, S1->M1, S2->M2
MAPPING_B: tuple[int, int, int] = (1, 2, 0)  # Counter-clockwise reversal: S0->M2, S1->M0, S2->M1


def _validate_cl1_channels() -> list[int]:
    used = sorted({ch for pad in (*SENSORY_PADS, *MOTOR_PADS) for ch in pad})
    bad = FORBIDDEN_CL1_CHANNELS.intersection(used)
    if bad:
        raise ValueError(f"Pad configuration overlaps forbidden CL1 channels: {sorted(bad)}")
    if len(used) != 24:
        raise ValueError(f"Expected 24 non-overlapping electrodes (6 pads x 4), got {len(used)}")
    return used


def _target_motor_map(motor_to_action: tuple[int, int, int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for m_idx, act_idx in enumerate(motor_to_action):
        inv[act_idx] = m_idx
    return (inv[0], inv[1], inv[2])


class _SyntheticClosedLoopEnv:
    """Zero-dependency 3-state task for dry-runs when ViZDoom isn't installed on the CL1 box."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = int(self.rng.integers(0, 3))

    def get_sensory_state(self) -> int:
        return self.state

    def step_action(self, action: int) -> tuple[int, bool, int]:
        is_correct = action == self.state
        reward_sign = 1 if is_correct else -1
        self.state = int(self.rng.integers(0, 3))
        return reward_sign, is_correct, self.state

    def close(self) -> None:
        pass


class _AsyncEnvWorker:
    """Runs ViZDoom (or synthetic task) off the 1,000 Hz biOS tick thread.

    Prevents ViZDoom frame rendering / episode resets from ever stalling a 1 ms CL1 tick.
    """

    def __init__(self, env_mode: str = "vizdoom", seed: int = 0) -> None:
        self.env_mode = env_mode
        self.seed = seed
        self._req_q: queue.Queue[int | None] = queue.Queue()
        self._res_q: queue.Queue[tuple[int, bool, int]] = queue.Queue()
        self._ready = threading.Event()
        self._init_error: Exception | None = None
        self.initial_state: int = 0
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _worker_loop(self) -> None:
        env: Any = None
        try:
            if self.env_mode == "vizdoom":
                from .doom_env import VizDoomBasicTask

                env = VizDoomBasicTask(max_steps_per_ep=30, seed=self.seed)
                self.initial_state = env.get_sensory_state()
            elif self.env_mode == "synthetic":
                env = _SyntheticClosedLoopEnv(seed=self.seed)
                self.initial_state = env.get_sensory_state()
            else:
                raise ValueError(f"Unknown env_mode: {self.env_mode!r}")
        except Exception as exc:
            self._init_error = exc
            self._ready.set()
            return

        self._ready.set()
        try:
            while True:
                action = self._req_q.get()
                if action is None:
                    break
                if self.env_mode == "vizdoom":
                    out = env.step(action)
                    if out.done:
                        next_s = env.reset()
                    else:
                        next_s = env.get_sensory_state()
                    self._res_q.put((int(out.reward_sign), bool(out.is_correct), int(next_s)))
                else:
                    self._res_q.put(env.step_action(action))
        finally:
            if env is not None:
                env.close()

    def submit_action(self, action: int) -> None:
        self._req_q.put(int(action))

    def poll_result(self) -> tuple[int, bool, int] | None:
        try:
            return self._res_q.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._req_q.put(None)
        self._thread.join(timeout=2.0)


@dataclass
class CL1SFPEConfig:
    """Configuration for live CL1 / Cortical Cloud SFPE experiment."""

    condition: str = "sfpe"  # sfpe | shuffled | causal_only | no_feedback
    n_trials: int = 1200  # ~10-12 min per phase to match biological cortical STDP rates
    probe_per_class: int = 20  # 60 total interleaved trials per offline probe
    washout_s: float = 5.0  # >=5 s silence before every offline probe (STP/NMDA washout)
    tick_hz: int = 1000  # 1 ms deterministic resolution for causal/anti-causal echo timing
    causal_delay_ms: int = 10  # S_k -> M_a (+10 ms pre-before-post LTP)
    anticausal_delay_ms: int = 16  # M_a -> S_k (+16 ms post-before-pre LTD; clears antidromic window)
    n_echoes: int = 3
    echo_spacing_ms: int = 40
    pre_echo_pause_ms: int = 20
    # 5-10 ms blanking suffices for a single 200 us biphasic pulse (unlike multi-pulse burst trains)
    blanking_ms: int = 8
    readout_window_ms: int = 45
    iti_ms: int = 250
    stim_amplitude_ua: float = 1.5
    pulse_width_us: int = 200  # int microseconds (required by cl.StimDesign)
    reversal: bool = False
    env_mode: str = "vizdoom"  # vizdoom | synthetic
    recording_path: str = "/data/recordings/sfpe"
    seed: int = 0
    mock_cl: bool = False


class _MockSpike:
    def __init__(self, channel: int) -> None:
        self.channel = channel


class _MockAnalysis:
    def __init__(self, spikes: list[_MockSpike]) -> None:
        self.spikes = spikes


class _MockTick:
    def __init__(self, ts: int, spikes: list[_MockSpike]) -> None:
        self.timestamp = ts
        self.analysis = _MockAnalysis(spikes)


class _MockRecording:
    def stop(self) -> None:
        pass


class _MockStream:
    def append(self, timestamp: int, data: dict[str, Any]) -> None:
        pass


class _MockNeurons:
    """Minimal cl-sdk stand-in for local state-machine verification without CL1 hardware."""

    def __init__(self, used_channels: list[int], seed: int = 0) -> None:
        self.used_channels = used_channels
        self.rng = np.random.default_rng(seed)
        self.stim_count = 0

    def __enter__(self) -> "_MockNeurons":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        pass

    def interrupt(self, channel_set: Any) -> None:
        pass

    def stim(self, channel_set: Any, stim_design: Any, burst_design: Any) -> None:
        self.stim_count += 1

    def create_data_stream(self, name: str, attributes: dict[str, Any]) -> _MockStream:
        return _MockStream()

    def record(self, file_suffix: str, file_location: str, attributes: dict[str, Any]) -> _MockRecording:
        return _MockRecording()

    def loop(self, ticks_per_second: int = 1000):
        ts = 0
        while True:
            # Sparse Poisson background (~2 Hz per channel)
            spikes = [
                _MockSpike(ch)
                for ch in self.used_channels
                if self.rng.random() < 2.0 / ticks_per_second
            ]
            yield _MockTick(ts, spikes)
            ts += 1


class _MockCL:
    @staticmethod
    def ChannelSet(*channels: int) -> tuple[int, ...]:
        return tuple(channels)

    @staticmethod
    def StimDesign(p1_us: int, a1: float, p2_us: int, a2: float) -> tuple[int, float, int, float]:
        if not isinstance(p1_us, int) or not isinstance(p2_us, int):
            raise TypeError("StimDesign pulse durations must be int microseconds")
        return (p1_us, float(a1), p2_us, float(a2))

    @staticmethod
    def BurstDesign(pulses: int, freq_hz: int) -> tuple[int, int]:
        return (int(pulses), int(freq_hz))

    @staticmethod
    def open() -> _MockNeurons:
        return _MockNeurons(_validate_cl1_channels())


def _safe_stim(neurons: Any, all_used_set: Any, target_set: Any, stim_design: Any, burst_design: Any) -> None:
    """Interrupt any residual scheduled waveform before applying a single biphasic pulse."""
    neurons.interrupt(all_used_set)
    neurons.stim(target_set, stim_design, burst_design)


def _run_offline_probe_on_loop(
    tick_iter: Any,
    neurons: Any,
    all_used_set: Any,
    sensory_sets: list[Any],
    motor_lookup: dict[int, int],
    stim_design: Any,
    single_burst: Any,
    motor_to_action: tuple[int, int, int],
    cfg: CL1SFPEConfig,
    rng: np.random.Generator,
    event_stream: Any,
    phase_label: str,
) -> dict[str, Any]:
    """Run silent washout followed by an offline frozen-decoder probe (no game, no feedback)."""
    ticks_per_ms = cfg.tick_hz / 1000.0
    washout_ticks = int(round(cfg.washout_s * cfg.tick_hz))
    blank_ticks = max(1, int(round(cfg.blanking_ms * ticks_per_ms)))
    readout_ticks = max(1, int(round(cfg.readout_window_ms * ticks_per_ms)))
    iti_ticks = max(1, int(round(cfg.iti_ms * ticks_per_ms)))

    # 1. Silent washout (also measures spontaneous firing rate on motor pads)
    spont_spikes = 0
    for _ in range(washout_ticks):
        tick = next(tick_iter)
        for sp in tick.analysis.spikes:
            if sp.channel in motor_lookup:
                spont_spikes += 1
    spont_hz_per_ch = spont_spikes / (12.0 * max(cfg.washout_s, 1e-6))

    # 2. Interleaved offline sensory probes
    schedule: list[int] = []
    for _ in range(cfg.probe_per_class):
        schedule.extend(int(x) for x in rng.permutation(3))

    target = _target_motor_map(motor_to_action)
    conf = np.zeros((3, 3), dtype=int)
    correct = 0

    for s_idx in schedule:
        tick = next(tick_iter)
        _safe_stim(neurons, all_used_set, sensory_sets[s_idx], stim_design, single_burst)
        event_stream.append(tick.timestamp, {"phase": phase_label, "event": "probe_stim", "s": s_idx})

        for _ in range(blank_ticks):
            next(tick_iter)

        motor_counts = np.zeros(3, dtype=np.float32)
        for _ in range(readout_ticks):
            tick = next(tick_iter)
            for sp in tick.analysis.spikes:
                m_id = motor_lookup.get(sp.channel)
                if m_id is not None:
                    motor_counts[m_id] += 1.0

        m_pred = decode_motor_argmax(motor_counts, rng)
        act = motor_to_action[m_pred]
        conf[s_idx, act] += 1
        if m_pred == target[s_idx]:
            correct += 1

        for _ in range(iti_ticks):
            next(tick_iter)

    return {
        "phase": phase_label,
        "accuracy": correct / max(1, len(schedule)),
        "spont_hz_per_motor_ch": spont_hz_per_ch,
        "confusion": conf.tolist(),
    }


def _run_training_phase_on_loop(
    tick_iter: Any,
    neurons: Any,
    all_used_set: Any,
    sensory_sets: list[Any],
    motor_sets: list[Any],
    motor_lookup: dict[int, int],
    stim_design: Any,
    single_burst: Any,
    env_worker: _AsyncEnvWorker,
    motor_to_action: tuple[int, int, int],
    cfg: CL1SFPEConfig,
    rng: np.random.Generator,
    event_stream: Any,
    phase_label: str,
) -> dict[str, Any]:
    """Run non-blocking closed-loop SFPE (or control) training phase at 1,000 Hz."""
    ticks_per_ms = cfg.tick_hz / 1000.0
    blank_ticks = max(1, int(round(cfg.blanking_ms * ticks_per_ms)))
    readout_ticks = max(1, int(round(cfg.readout_window_ms * ticks_per_ms)))
    pre_echo_ticks = max(1, int(round(cfg.pre_echo_pause_ms * ticks_per_ms)))
    causal_gap_ticks = max(1, int(round(cfg.causal_delay_ms * ticks_per_ms)))
    anticausal_gap_ticks = max(1, int(round(cfg.anticausal_delay_ms * ticks_per_ms)))
    echo_space_ticks = max(1, int(round(cfg.echo_spacing_ms * ticks_per_ms)))
    iti_ticks = max(1, int(round(cfg.iti_ms * ticks_per_ms)))

    s_curr = env_worker.initial_state
    online_correct: list[int] = []
    max_env_wait_ticks = 0

    for trial_idx in range(cfg.n_trials):
        # Phase A: Sensory pulse + artifact blanking + motor spike readout
        tick = next(tick_iter)
        _safe_stim(neurons, all_used_set, sensory_sets[s_curr], stim_design, single_burst)
        event_stream.append(
            tick.timestamp,
            {"phase": phase_label, "event": "sensory_stim", "trial": trial_idx, "s": s_curr},
        )

        for _ in range(blank_ticks):
            next(tick_iter)

        motor_counts = np.zeros(3, dtype=np.float32)
        for _ in range(readout_ticks):
            tick = next(tick_iter)
            for sp in tick.analysis.spikes:
                m_id = motor_lookup.get(sp.channel)
                if m_id is not None:
                    motor_counts[m_id] += 1.0

        m_curr = decode_motor_argmax(motor_counts, rng)
        action = motor_to_action[m_curr]

        # Phase B: Submit action asynchronously to background env worker (NEVER blocks biOS tick)
        env_worker.submit_action(action)
        env_result: tuple[int, bool, int] | None = None
        waited = 0
        while waited < pre_echo_ticks or env_result is None:
            next(tick_iter)
            waited += 1
            if env_result is None:
                env_result = env_worker.poll_result()
        max_env_wait_ticks = max(max_env_wait_ticks, waited)
        r_curr, is_correct, next_s = env_result
        online_correct.append(int(is_correct))

        # Phase C: Condition-specific paired-pulse echo feedback
        deliver_echo = True
        if cfg.condition == "sfpe":
            is_causal = r_curr > 0
        elif cfg.condition == "shuffled":
            is_causal = bool(rng.integers(0, 2) == 1)
        elif cfg.condition == "causal_only":
            is_causal = True
            deliver_echo = r_curr > 0
        elif cfg.condition == "no_feedback":
            is_causal = True
            deliver_echo = False
        else:
            raise ValueError(f"Unknown condition: {cfg.condition!r}")

        if deliver_echo:
            first_set = sensory_sets[s_curr] if is_causal else motor_sets[m_curr]
            second_set = motor_sets[m_curr] if is_causal else sensory_sets[s_curr]
            gap_ticks = causal_gap_ticks if is_causal else anticausal_gap_ticks

            for e_i in range(cfg.n_echoes):
                tick = next(tick_iter)
                _safe_stim(neurons, all_used_set, first_set, stim_design, single_burst)
                event_stream.append(
                    tick.timestamp,
                    {
                        "phase": phase_label,
                        "event": "echo_pulse_1",
                        "trial": trial_idx,
                        "causal": is_causal,
                        "s": s_curr,
                        "m": m_curr,
                        "r": r_curr,
                    },
                )
                for _ in range(gap_ticks):
                    next(tick_iter)

                tick = next(tick_iter)
                _safe_stim(neurons, all_used_set, second_set, stim_design, single_burst)
                if e_i + 1 < cfg.n_echoes:
                    for _ in range(echo_space_ticks):
                        next(tick_iter)
        else:
            # Time-matched silence when feedback is withheld
            silent_ticks = cfg.n_echoes * (causal_gap_ticks + echo_space_ticks)
            for _ in range(silent_ticks):
                next(tick_iter)

        # Phase D: Inter-trial recovery (STP recovery)
        for _ in range(iti_ticks):
            next(tick_iter)

        s_curr = next_s

    q = max(1, len(online_correct) // 4)
    return {
        "phase": phase_label,
        "n_trials": cfg.n_trials,
        "online_acc_first_q": float(np.mean(online_correct[:q])),
        "online_acc_last_q": float(np.mean(online_correct[-q:])),
        "online_acc_all": float(np.mean(online_correct)),
        "max_env_wait_ticks": max_env_wait_ticks,
    }


def run_sfpe_on_cl1(cfg: CL1SFPEConfig) -> dict[str, Any]:
    """Execute full SFPE protocol (pre-probe -> train -> post-probe [+ optional reversal]) on CL1."""
    used_channels = _validate_cl1_channels()
    rng = np.random.default_rng(cfg.seed)

    if cfg.mock_cl:
        cl: Any = _MockCL
    else:
        import cl  # Official Cortical Labs SDK (pip install cl-sdk)

    # Biphasic charge-balanced stimulation pulse (int microseconds, float uA)
    stim_design = cl.StimDesign(
        int(cfg.pulse_width_us),
        -float(cfg.stim_amplitude_ua),
        int(cfg.pulse_width_us),
        float(cfg.stim_amplitude_ua),
    )
    single_burst = cl.BurstDesign(1, 100)  # 1 pulse per stimulation command

    all_used_set = cl.ChannelSet(*used_channels)
    sensory_sets = [cl.ChannelSet(*pad) for pad in SENSORY_PADS]
    motor_sets = [cl.ChannelSet(*pad) for pad in MOTOR_PADS]
    motor_lookup = {ch: idx for idx, pad in enumerate(MOTOR_PADS) for ch in pad}

    env_worker = _AsyncEnvWorker(env_mode=cfg.env_mode, seed=cfg.seed)
    results: dict[str, Any] = {
        "condition": cfg.condition,
        "n_trials": cfg.n_trials,
        "reversal": cfg.reversal,
        "causal_delay_ms": cfg.causal_delay_ms,
        "anticausal_delay_ms": cfg.anticausal_delay_ms,
    }

    try:
        if not cfg.mock_cl:
            os.makedirs(cfg.recording_path, exist_ok=True)

        with cl.open() as neurons:
            event_stream = neurons.create_data_stream(
                name="sfpe_protocol",
                attributes={
                    "condition": cfg.condition,
                    "used_channels": used_channels,
                    "causal_delay_ms": cfg.causal_delay_ms,
                    "anticausal_delay_ms": cfg.anticausal_delay_ms,
                },
            )
            recording = neurons.record(
                file_suffix=f"sfpe_{cfg.condition}_{cfg.tick_hz}hz",
                file_location=cfg.recording_path,
                attributes={"condition": cfg.condition, "tick_hz": cfg.tick_hz},
            )
            try:
                tick_iter = iter(neurons.loop(ticks_per_second=cfg.tick_hz))

                # Phase 1: Mapping A (Pre-probe -> Closed-loop train -> Washout + Post-probe)
                results["map_a_pre_probe"] = _run_offline_probe_on_loop(
                    tick_iter, neurons, all_used_set, sensory_sets, motor_lookup,
                    stim_design, single_burst, MAPPING_A, cfg, rng, event_stream, "map_a_pre_probe",
                )
                results["map_a_train"] = _run_training_phase_on_loop(
                    tick_iter, neurons, all_used_set, sensory_sets, motor_sets, motor_lookup,
                    stim_design, single_burst, env_worker, MAPPING_A, cfg, rng, event_stream, "map_a_train",
                )
                results["map_a_post_probe"] = _run_offline_probe_on_loop(
                    tick_iter, neurons, all_used_set, sensory_sets, motor_lookup,
                    stim_design, single_burst, MAPPING_A, cfg, rng, event_stream, "map_a_post_probe",
                )

                # Optional Phase 2: Within-dish Reversal Learning (Mapping B, no reset)
                if cfg.reversal:
                    results["map_b_pre_probe"] = _run_offline_probe_on_loop(
                        tick_iter, neurons, all_used_set, sensory_sets, motor_lookup,
                        stim_design, single_burst, MAPPING_B, cfg, rng, event_stream, "map_b_pre_probe",
                    )
                    results["map_b_train"] = _run_training_phase_on_loop(
                        tick_iter, neurons, all_used_set, sensory_sets, motor_sets, motor_lookup,
                        stim_design, single_burst, env_worker, MAPPING_B, cfg, rng, event_stream, "map_b_train",
                    )
                    results["map_b_post_probe"] = _run_offline_probe_on_loop(
                        tick_iter, neurons, all_used_set, sensory_sets, motor_lookup,
                        stim_design, single_burst, MAPPING_B, cfg, rng, event_stream, "map_b_post_probe",
                    )
            finally:
                recording.stop()
    finally:
        env_worker.close()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFPE closed-loop protocol on CL1 via cl-sdk.")
    parser.add_argument(
        "--condition",
        choices=["sfpe", "shuffled", "causal_only", "no_feedback"],
        default="sfpe",
    )
    parser.add_argument("--trials", type=int, default=1200, help="Trials per training phase (~10-12 min at 1200)")
    parser.add_argument("--probe-per-class", type=int, default=20)
    parser.add_argument("--washout-s", type=float, default=5.0)
    parser.add_argument("--causal-delay-ms", type=int, default=10)
    parser.add_argument("--anticausal-delay-ms", type=int, default=16)
    parser.add_argument("--blanking-ms", type=int, default=8)
    parser.add_argument("--stim-ua", type=float, default=1.5)
    parser.add_argument("--pulse-width-us", type=int, default=200)
    parser.add_argument("--reversal", action="store_true", help="Run Mapping A -> Mapping B reversal without reset")
    parser.add_argument("--env-mode", choices=["vizdoom", "synthetic"], default="vizdoom")
    parser.add_argument("--recording-path", type=str, default="/data/recordings/sfpe")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mock-cl", action="store_true", help="Dry-run without CL1 hardware")
    args = parser.parse_args()

    cfg = CL1SFPEConfig(
        condition=args.condition,
        n_trials=args.trials,
        probe_per_class=args.probe_per_class,
        washout_s=args.washout_s,
        causal_delay_ms=args.causal_delay_ms,
        anticausal_delay_ms=args.anticausal_delay_ms,
        blanking_ms=args.blanking_ms,
        stim_amplitude_ua=args.stim_ua,
        pulse_width_us=args.pulse_width_us,
        reversal=args.reversal,
        env_mode=args.env_mode,
        recording_path=args.recording_path,
        seed=args.seed,
        mock_cl=args.mock_cl,
    )
    t0 = time.perf_counter()
    res = run_sfpe_on_cl1(cfg)
    res["wall_elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
