"""Fast BL-1 cortical culture engine with Wagenaar-calibrated STP and chunked STDP.

Builds directly on BL-1's core modules (bl1.core, bl1.plasticity, bl1.network, bl1.mea)
instead of bl1.compat.cl_sdk (which has no plasticity).

Key biophysical & performance details:
- 1,000 Izhikevich neurons (80% exc RS/IB/CH, 20% inh FS/LTS) on a 3000x3000 um 2D
  substrate with distance-dependent connectivity (lambda=350 um, p_max=0.21).
- Fixes BL-1's dense connectivity transpose bug (N < 10_000 in _build_connectivity_dense
  stores pre on axis 0 instead of axis 1; we transpose to W[post, pre] so W @ spikes
  and stdp.py's is_excitatory[None, :] are consistent).
- Wagenaar-calibrated Tsodyks-Markram STP (exc: U=0.30, tau_rec=800 ms; inh: U=0.04,
  tau_rec=100 ms, tau_fac=1000 ms) prevents bistable silence / epileptic runaway.
- Dual AMPA (63%) + NMDA with Mg2+ block (37%) excitatory synapses + GABA_A inhibitory
  synapses, reusing W_exc @ scale for both AMPA and NMDA.
- 10 ms chunked STDP (dW = S.T @ P - Q.T @ S) with w_max scaled to baseline g_exc.
- Real CL1 64-channel 8x8 MEA geometry with 6 non-overlapping 2x2 electrode pads
  arranged in a 3-fold symmetric ring (3 sensory pads, 3 motor pads).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from bl1.core.izhikevich import IzhikevichParams, NeuronState, create_population, izhikevich_step
from bl1.core.synapses import (
    E_AMPA,
    E_GABA_A,
    E_NMDA,
    TAU_AMPA,
    TAU_GABA_A,
    TAU_NMDA_DECAY,
    TAU_NMDA_RISE,
    SynapseState,
    _NMDA_NORM,
    create_synapse_state,
    nmda_mg_block,
)
from bl1.mea.electrode import MEA, build_neuron_electrode_map
from bl1.network.topology import build_connectivity, place_neurons
from bl1.plasticity.stdp import STDPParams, STDPState, init_stdp_state
from bl1.plasticity.stp import STPParams, STPState, init_stp_state, stp_step


class CultureState(NamedTuple):
    """Mutable dynamic state of a simulated cortical culture."""

    neuron: NeuronState
    synapse: SynapseState
    stp: STPState
    stdp: STDPState
    W_exc: Array  # (N, N) dense excitatory weight matrix W[post, pre]


@dataclass(frozen=True)
class CultureConfig:
    """Biophysical configuration for a 1,000-neuron Wagenaar-calibrated 2D culture."""

    n_neurons: int = 1000
    ei_ratio: float = 0.8
    substrate_um: tuple[float, float] = (3000.0, 3000.0)
    lambda_um: float = 350.0
    p_max: float = 0.21
    g_exc: float = 0.12
    g_inh: float = 0.36
    nmda_ratio: float = 0.37
    dt_ms: float = 0.5
    chunk_steps: int = 20  # 20 * 0.5 ms = 10 ms STDP chunk

    # Tonic background drive (Wagenaar calibrated)
    bg_mean: float = 1.0
    bg_std: float = 3.0

    # Tsodyks-Markram STP (from BL-1 configs/wagenaar_calibrated.yaml)
    stp_exc_U: float = 0.30
    stp_exc_tau_rec_ms: float = 800.0
    stp_exc_tau_fac_ms: float = 0.001
    stp_inh_U: float = 0.04
    stp_inh_tau_rec_ms: float = 100.0
    stp_inh_tau_fac_ms: float = 1000.0

    # Pairwise STDP (w_max scaled to 3.5x baseline g_exc, NOT clipped at default 0.1!)
    stdp_A_plus: float = 0.008
    stdp_A_minus: float = 0.0084
    stdp_tau_plus_ms: float = 20.0
    stdp_tau_minus_ms: float = 25.0
    stdp_w_max_scale: float = 3.5
    stdp_w_min: float = 0.0

    # Virtual CL1 64-channel MEA radii and stimulation amplitude
    detection_radius_um: float = 140.0
    activation_radius_um: float = 130.0
    stim_amplitude: float = 50.0
    pulse_steps: int = 5  # 2.5 ms pulse duration
    echo_delay_steps: int = 16  # 8.0 ms inter-pulse delay for paired STDP echo

    # Optional axonal conduction delay (v_axon = 300 um/ms)
    use_axonal_delays: bool = False
    v_axon_um_per_ms: float = 300.0


def _pad_2x2(r0: int, c0: int) -> list[int]:
    """Return 4 electrode indices for a 2x2 pad on the 8x8 CL1 array."""
    return [r * 8 + c for r in (r0, r0 + 1) for c in (c0, c0 + 1)]


# Six non-overlapping 2x2 electrode pads in a 3-fold symmetric hexagonal ring
# on the 8x8 CL1 array (200 um pitch). Every sensory pad S_k sits ~400-447 um
# from TWO adjacent motor pads (clockwise M_k and counter-clockwise M_{(k-1)%3})
# and ~800-894 um from the opposite motor pad M_{(k+1)%3}.
DEFAULT_SENSORY_PADS: tuple[list[int], list[int], list[int]] = (
    _pad_2x2(1, 2),  # S0 (top-left)
    _pad_2x2(3, 5),  # S1 (mid-right)
    _pad_2x2(5, 2),  # S2 (bottom-left)
)
DEFAULT_MOTOR_PADS: tuple[list[int], list[int], list[int]] = (
    _pad_2x2(1, 4),  # M0 (top-right, CW from S0, CCW from S1)
    _pad_2x2(5, 4),  # M1 (bottom-right, CW from S1, CCW from S2)
    _pad_2x2(3, 1),  # M2 (mid-left, CW from S2, CCW from S0)
)


class CorticalCulture:
    """Simulated BL-1 cortical culture coupled to a virtual CL1 64-channel MEA."""

    def __init__(self, seed: int, config: CultureConfig | None = None) -> None:
        self.seed = seed
        self.cfg = config or CultureConfig()
        cfg = self.cfg

        key = jax.random.PRNGKey(seed)
        k_pop, k_pos, k_conn, self.rng_key = jax.random.split(key, 4)

        self.params, init_neuron, self.is_exc = create_population(
            k_pop, cfg.n_neurons, ei_ratio=cfg.ei_ratio
        )
        self.positions = place_neurons(k_pos, cfg.n_neurons, substrate_um=cfg.substrate_um)

        W_exc_sp, W_inh_sp, delays_sp = build_connectivity(
            k_conn,
            self.positions,
            self.is_exc,
            lambda_um=cfg.lambda_um,
            p_max=cfg.p_max,
            g_exc=cfg.g_exc,
            g_inh=cfg.g_inh,
            v_axon_um_per_ms=cfg.v_axon_um_per_ms,
            dt=cfg.dt_ms,
        )
        # Fix BL-1 _build_connectivity_dense transpose bug (N < 10_000 has pre on axis 0).
        # Verify orientation dynamically so this remains safe across BL-1 versions.
        W_exc_raw = W_exc_sp.todense()
        W_inh_raw = W_inh_sp.todense()
        if int((W_exc_raw[:, ~self.is_exc] > 0).sum()) > 0 and int((W_exc_raw[~self.is_exc, :] > 0).sum()) == 0:
            W_exc_init = W_exc_raw.T
            W_inh_init = W_inh_raw.T
            delays_dense = delays_sp.todense().T
        else:
            W_exc_init = W_exc_raw
            W_inh_init = W_inh_raw
            delays_dense = delays_sp.todense()

        self.W_exc_init = W_exc_init
        self.W_inh = W_inh_init
        self.conn_mask = (W_exc_init > 0.0) & self.is_exc[None, :]
        self.delays_steps = delays_dense.astype(jnp.int32)
        # Quantize physical axonal conduction delays into 4 bins (1, 3, 5, 7 steps = 0.5..3.5 ms)
        # covering 0..1050 um at 300 um/ms so delayed transmission runs cleanly on CPU.
        self._delay_bins = (1, 3, 5, 7)
        self.max_delay = max(self._delay_bins) if cfg.use_axonal_delays else 1

        self.stp_params = STPParams(
            U=jnp.where(self.is_exc, cfg.stp_exc_U, cfg.stp_inh_U),
            tau_rec=jnp.where(self.is_exc, cfg.stp_exc_tau_rec_ms, cfg.stp_inh_tau_rec_ms),
            tau_fac=jnp.where(self.is_exc, cfg.stp_exc_tau_fac_ms, cfg.stp_inh_tau_fac_ms),
        )
        self.stdp_params = STDPParams(
            A_plus=cfg.stdp_A_plus,
            A_minus=cfg.stdp_A_minus,
            tau_plus=cfg.stdp_tau_plus_ms,
            tau_minus=cfg.stdp_tau_minus_ms,
            w_max=cfg.stdp_w_max_scale * cfg.g_exc,
            w_min=cfg.stdp_w_min,
        )

        # Virtual CL1 64-channel MEA mapping
        self.mea = MEA("cl1_64ch")
        self.det_map = build_neuron_electrode_map(
            self.positions, self.mea.positions, radius_um=cfg.detection_radius_um
        )
        self.act_map = build_neuron_electrode_map(
            self.positions, self.mea.positions, radius_um=cfg.activation_radius_um
        )

        self.sensory_pads = DEFAULT_SENSORY_PADS
        self.motor_pads = DEFAULT_MOTOR_PADS
        self.S_masks = jnp.stack([jnp.any(self.act_map[jnp.array(p)], axis=0) for p in self.sensory_pads])
        self.M_det_masks = jnp.stack([jnp.any(self.det_map[jnp.array(p)], axis=0) for p in self.motor_pads])
        self.M_stim_masks = jnp.stack([jnp.any(self.act_map[jnp.array(p)], axis=0) for p in self.motor_pads])
        self.all_sensory_mask = jnp.any(self.S_masks, axis=0)

        # Precompute 10 ms stimulus templates
        self.zero_chunk = jnp.zeros((cfg.chunk_steps, cfg.n_neurons), dtype=jnp.float32)
        self.S_stim_chunks = [self._make_pulse_chunk(self.S_masks[i]) for i in range(3)]

        # Precompute causal (S_i -> M_j) and anti-causal (M_j -> S_i) paired-echo 20 ms templates
        self.causal_echo_chunks: dict[tuple[int, int], tuple[Array, Array]] = {}
        self.anticausal_echo_chunks: dict[tuple[int, int], tuple[Array, Array]] = {}
        for s in range(3):
            for m in range(3):
                self.causal_echo_chunks[(s, m)] = self._make_paired_echo_chunks(
                    self.S_masks[s], self.M_stim_masks[m]
                )
                self.anticausal_echo_chunks[(s, m)] = self._make_paired_echo_chunks(
                    self.M_stim_masks[m], self.S_masks[s]
                )

        # Precompute DishBrain predictable feedback chunk (synchronous on all sensory channels)
        self.fep_predictable_chunk = self._make_pulse_chunk(self.all_sensory_mask)
        # Per-electrode activation masks for all 12 sensory electrodes (for unpredictable FEP)
        all_s_elec = [e for pad in self.sensory_pads for e in pad]
        self.sensory_elec_masks = self.act_map[jnp.array(all_s_elec)].astype(jnp.float32)  # (12, N)

        # Build JIT-compiled kernels bound to this culture's static topology
        self._build_kernels()

        # Initial mutable state
        self.state = CultureState(
            neuron=init_neuron,
            synapse=create_synapse_state(cfg.n_neurons),
            stp=init_stp_state(cfg.n_neurons, self.stp_params),
            stdp=init_stdp_state(cfg.n_neurons),
            W_exc=W_exc_init,
        )
        # Optional spike ring buffer for axonal conduction delays
        self._delay_buf = jnp.zeros((self.max_delay + 1, cfg.n_neurons), dtype=jnp.float32)

    def _make_pulse_chunk(self, mask: Array, start_step: int = 0) -> Array:
        cfg = self.cfg
        arr = jnp.zeros((cfg.chunk_steps, cfg.n_neurons), dtype=jnp.float32)
        return arr.at[start_step : start_step + cfg.pulse_steps].set(
            mask.astype(jnp.float32) * cfg.stim_amplitude
        )

    def _make_paired_echo_chunks(self, first_mask: Array, second_mask: Array) -> tuple[Array, Array]:
        """Build two consecutive 10 ms chunks with a paired pulse separated by echo_delay_steps."""
        cfg = self.cfg
        total_steps = 2 * cfg.chunk_steps  # 20 ms
        arr = jnp.zeros((total_steps, cfg.n_neurons), dtype=jnp.float32)
        arr = arr.at[0 : cfg.pulse_steps].add(first_mask.astype(jnp.float32) * cfg.stim_amplitude)
        d = cfg.echo_delay_steps
        arr = arr.at[d : d + cfg.pulse_steps].add(second_mask.astype(jnp.float32) * cfg.stim_amplitude)
        return arr[: cfg.chunk_steps], arr[cfg.chunk_steps :]

    def _build_kernels(self) -> None:
        cfg = self.cfg
        dt = cfg.dt_ms
        N = cfg.n_neurons
        nmda_ratio = cfg.nmda_ratio
        params = self.params
        stp_params = self.stp_params
        stdp_params = self.stdp_params
        W_inh = self.W_inh
        conn_mask = self.conn_mask
        M_det_f = self.M_det_masks.astype(jnp.float32)
        zero_chunk = self.zero_chunk

        decay_ampa = float(np.exp(-dt / TAU_AMPA))
        decay_gaba = float(np.exp(-dt / TAU_GABA_A))
        decay_nr = float(np.exp(-dt / TAU_NMDA_RISE))
        decay_nd = float(np.exp(-dt / TAU_NMDA_DECAY))
        decay_pre = float(np.exp(-dt / stdp_params.tau_plus))
        decay_post = float(np.exp(-dt / stdp_params.tau_minus))

        use_delays = cfg.use_axonal_delays
        # Precompute per-delay-bin masks if axonal delays are enabled (4 bins: 0.5, 1.5, 2.5, 3.5 ms)
        if use_delays:
            d_raw = self.delays_steps
            # Map each synapse's raw step delay to nearest bin in (1, 3, 5, 7)
            d_q = jnp.where(d_raw <= 2, 1, jnp.where(d_raw <= 4, 3, jnp.where(d_raw <= 6, 5, 7)))
            delay_vals = self._delay_bins
            exc_delay_masks = tuple(
                ((d_q == d) & (self.W_exc_init > 0.0)).astype(jnp.float32) for d in delay_vals
            )
            inh_delay_mats = tuple(jnp.where(d_q == d, W_inh, 0.0) for d in delay_vals)
        else:
            delay_vals = ()
            exc_delay_masks = ()
            inh_delay_mats = ()

        @jax.jit
        def step_chunk_10ms(
            state: CultureState,
            delay_buf: Array,
            I_stim_chunk: Array,
            key: Array,
            enable_stdp: bool,
        ) -> tuple[CultureState, Array, Array]:
            noise = cfg.bg_mean + cfg.bg_std * jax.random.normal(key, (cfg.chunk_steps, N))
            I_ext_chunk = noise + I_stim_chunk
            W_e = state.W_exc

            def body(inner_carry, I_ext):
                ns, sy, sp, st, dbuf = inner_carry
                g_nmda = sy.g_nmda_decay - sy.g_nmda_rise
                I_syn = (
                    sy.g_ampa * (E_AMPA - ns.v)
                    + g_nmda * nmda_mg_block(ns.v) * (E_NMDA - ns.v)
                    + sy.g_gaba_a * (E_GABA_A - ns.v)
                )
                ns_next = izhikevich_step(ns, params, I_syn + I_ext, dt)
                sp_next, scale = stp_step(sp, stp_params, ns_next.spikes, dt)

                if use_delays:
                    # Shift ring buffer and store current STP-scaled spikes at index 0
                    dbuf_next = jnp.roll(dbuf, shift=1, axis=0).at[0].set(scale)
                    exc_in = jnp.zeros(N, dtype=jnp.float32)
                    inh_in = jnp.zeros(N, dtype=jnp.float32)
                    for d_step, emask, imat in zip(delay_vals, exc_delay_masks, inh_delay_mats):
                        s_del = dbuf_next[d_step - 1]
                        exc_in = exc_in + (W_e * emask) @ s_del
                        inh_in = inh_in + imat @ s_del
                else:
                    dbuf_next = dbuf
                    exc_in = W_e @ scale
                    inh_in = W_inh @ scale

                g_ampa = sy.g_ampa * decay_ampa + (1.0 - nmda_ratio) * exc_in
                g_gaba_a = sy.g_gaba_a * decay_gaba + inh_in
                nmda_inc = nmda_ratio * exc_in * _NMDA_NORM
                g_nr = sy.g_nmda_rise * decay_nr + nmda_inc
                g_nd = sy.g_nmda_decay * decay_nd + nmda_inc
                sy_next = SynapseState(
                    g_ampa, g_gaba_a, g_nr, g_nd, sy.g_gaba_b_rise, sy.g_gaba_b_decay
                )

                # Pre-increment trace update (avoids simultaneous self-spike artifact)
                p_dec = st.pre_trace * decay_pre
                q_dec = st.post_trace * decay_post
                s_f = ns_next.spikes
                st_next = STDPState(
                    pre_trace=p_dec + s_f * stdp_params.A_plus,
                    post_trace=q_dec + s_f * stdp_params.A_minus,
                )
                return (ns_next, sy_next, sp_next, st_next, dbuf_next), (s_f, p_dec, q_dec)

            (n_st, syn_st, stp_st, stdp_st, dbuf_out), (S, P, Q) = jax.lax.scan(
                body,
                (state.neuron, state.synapse, state.stp, state.stdp, delay_buf),
                I_ext_chunk,
            )
            # Chunked STDP weight update: dW = S.T @ P - Q.T @ S
            dW = (S.T @ P) - (Q.T @ S)
            W_updated = jnp.where(
                conn_mask, jnp.clip(W_e + dW, stdp_params.w_min, stdp_params.w_max), 0.0
            )
            W_e_next = jnp.where(enable_stdp, W_updated, W_e)
            return CultureState(n_st, syn_st, stp_st, stdp_st, W_e_next), dbuf_out, S

        @partial(jax.jit, static_argnums=(3, 4))
        def run_quiet(
            state: CultureState,
            delay_buf: Array,
            key: Array,
            n_chunks: int,
            enable_stdp: bool,
        ) -> tuple[CultureState, Array, Array]:
            def fn(carry, k):
                st, db = carry
                st_n, db_n, S = step_chunk_10ms(st, db, zero_chunk, k, enable_stdp)
                return (st_n, db_n), S.sum()

            (st_out, db_out), chunk_spike_totals = jax.lax.scan(
                fn, (state, delay_buf), jax.random.split(key, n_chunks)
            )
            return st_out, db_out, chunk_spike_totals

        @jax.jit
        def run_sensory_readout(
            state: CultureState,
            delay_buf: Array,
            stim_chunk: Array,
            key: Array,
            enable_stdp: bool,
        ) -> tuple[CultureState, Array, Array]:
            """Deliver sensory pulse (0..2.5 ms) and read motor spikes over [5, 50] ms."""
            keys = jax.random.split(key, 5)
            st, db, S0 = step_chunk_10ms(state, delay_buf, stim_chunk, keys[0], enable_stdp)
            st, db, S1 = step_chunk_10ms(st, db, zero_chunk, keys[1], enable_stdp)
            st, db, S2 = step_chunk_10ms(st, db, zero_chunk, keys[2], enable_stdp)
            st, db, S3 = step_chunk_10ms(st, db, zero_chunk, keys[3], enable_stdp)
            st, db, S4 = step_chunk_10ms(st, db, zero_chunk, keys[4], enable_stdp)
            # Exclude first 5 ms (steps 0..10 of chunk 0) for CL1 stimulation artifact blanking
            spikes_window = (
                S0[10:].sum(axis=0)
                + S1.sum(axis=0)
                + S2.sum(axis=0)
                + S3.sum(axis=0)
                + S4.sum(axis=0)
            )
            motor_counts = M_det_f @ spikes_window  # (3,) raw spike counts per motor pad
            return st, db, motor_counts

        @jax.jit
        def run_paired_echo_50ms(
            state: CultureState,
            delay_buf: Array,
            echo_c0: Array,
            echo_c1: Array,
            key: Array,
            enable_stdp: bool,
        ) -> tuple[CultureState, Array]:
            """Run one 20 ms paired-pulse echo followed by 30 ms settling."""
            keys = jax.random.split(key, 5)
            st, db, _ = step_chunk_10ms(state, delay_buf, echo_c0, keys[0], enable_stdp)
            st, db, _ = step_chunk_10ms(st, db, echo_c1, keys[1], enable_stdp)
            st, db, _ = step_chunk_10ms(st, db, zero_chunk, keys[2], enable_stdp)
            st, db, _ = step_chunk_10ms(st, db, zero_chunk, keys[3], enable_stdp)
            st, db, _ = step_chunk_10ms(st, db, zero_chunk, keys[4], enable_stdp)
            return st, db

        @jax.jit
        def run_single_stim_50ms(
            state: CultureState,
            delay_buf: Array,
            stim_c0: Array,
            stim_c1: Array,
            key: Array,
            enable_stdp: bool,
        ) -> tuple[CultureState, Array]:
            """Run arbitrary 20 ms feedback stimulus followed by 30 ms settling."""
            return run_paired_echo_50ms(state, delay_buf, stim_c0, stim_c1, key, enable_stdp)

        self._step_chunk_10ms = step_chunk_10ms
        self._run_quiet = run_quiet
        self._run_sensory_readout = run_sensory_readout
        self._run_paired_echo_50ms = run_paired_echo_50ms
        self._run_single_stim_50ms = run_single_stim_50ms

    def _next_key(self) -> Array:
        self.rng_key, subkey = jax.random.split(self.rng_key)
        return subkey

    def run_quiet_ms(self, duration_ms: int, enable_stdp: bool = False) -> float:
        """Advance culture without stimulation and return mean population firing rate (Hz)."""
        n_chunks = max(1, int(round(duration_ms / 10.0)))
        self.state, self._delay_buf, totals = self._run_quiet(
            self.state, self._delay_buf, self._next_key(), n_chunks, enable_stdp
        )
        total_spikes = float(totals.sum())
        return total_spikes / (self.cfg.n_neurons * (n_chunks * 0.01))

    def sense_and_read(self, sensory_idx: int, enable_stdp: bool) -> np.ndarray:
        """Stimulate sensory pad sensory_idx and return raw motor pad spike counts (shape (3,))."""
        self.state, self._delay_buf, motor_counts = self._run_sensory_readout(
            self.state,
            self._delay_buf,
            self.S_stim_chunks[sensory_idx],
            self._next_key(),
            enable_stdp,
        )
        return np.asarray(motor_counts, dtype=np.float32)

    def deliver_paired_echo(
        self, sensory_idx: int, motor_idx: int, causal: bool, n_repeats: int = 3, enable_stdp: bool = True
    ) -> None:
        """Deliver causal (S -> M) or anti-causal (M -> S) paired-pulse echoes."""
        if causal:
            c0, c1 = self.causal_echo_chunks[(sensory_idx, motor_idx)]
        else:
            c0, c1 = self.anticausal_echo_chunks[(sensory_idx, motor_idx)]
        for _ in range(n_repeats):
            self.state, self._delay_buf = self._run_paired_echo_50ms(
                self.state, self._delay_buf, c0, c1, self._next_key(), enable_stdp
            )

    def deliver_dishbrain_fep(
        self, predictable: bool, n_repeats: int = 3, enable_stdp: bool = True
    ) -> None:
        """Deliver DishBrain-style predictable (synchronous) vs unpredictable (random) feedback."""
        cfg = self.cfg
        if predictable:
            for _ in range(n_repeats):
                self.state, self._delay_buf = self._run_single_stim_50ms(
                    self.state,
                    self._delay_buf,
                    self.fep_predictable_chunk,
                    self.zero_chunk,
                    self._next_key(),
                    enable_stdp,
                )
        else:
            # Random subset of sensory electrodes (p=0.5) with random jitter in [0, 10) ms
            for _ in range(n_repeats):
                k1, k2 = jax.random.split(self._next_key())
                include = jax.random.bernoulli(k1, p=0.5, shape=(12,))
                offsets = jax.random.randint(k2, shape=(12,), minval=0, maxval=20)
                arr = np.zeros((40, cfg.n_neurons), dtype=np.float32)
                inc_np = np.asarray(include)
                off_np = np.asarray(offsets)
                masks_np = np.asarray(self.sensory_elec_masks)
                for e_i in range(12):
                    if inc_np[e_i]:
                        s0 = int(off_np[e_i])
                        arr[s0 : s0 + cfg.pulse_steps] += masks_np[e_i] * cfg.stim_amplitude
                c0 = jnp.asarray(arr[:20])
                c1 = jnp.asarray(arr[20:])
                self.state, self._delay_buf = self._run_single_stim_50ms(
                    self.state, self._delay_buf, c0, c1, self._next_key(), enable_stdp
                )

    def pathway_weight_matrix(self) -> np.ndarray:
        """Return 3x3 matrix of mean direct excitatory weight from S_i -> M_j (and NaN if 0 synapses)."""
        W = np.asarray(self.state.W_exc)
        W0 = np.asarray(self.W_exc_init)
        S_np = np.asarray(self.S_masks)
        M_np = np.asarray(self.M_det_masks)
        mat = np.full((3, 3), np.nan, dtype=np.float64)
        for i in range(3):
            for j in range(3):
                mask = (W0 > 0.0) & M_np[j][:, None] & S_np[i][None, :]
                if mask.any():
                    mat[i, j] = float(W[mask].mean())
        return mat

    def weight_specificity(self, target_map: tuple[int, int, int]) -> dict[str, float]:
        """Compute mean weight on target S_i -> M_{target[i]} vs off-target S_i -> M_{j != target[i]}."""
        mat = self.pathway_weight_matrix()
        on_vals, off_vals = [], []
        for i in range(3):
            for j in range(3):
                if np.isnan(mat[i, j]):
                    continue
                if j == target_map[i]:
                    on_vals.append(mat[i, j])
                else:
                    off_vals.append(mat[i, j])
        on_mean = float(np.mean(on_vals)) if on_vals else float("nan")
        off_mean = float(np.mean(off_vals)) if off_vals else float("nan")
        return {
            "w_target_mean": on_mean,
            "w_offtarget_mean": off_mean,
            "w_ratio": on_mean / max(off_mean, 1e-6),
            "w_global_mean": float(np.asarray(self.state.W_exc)[np.asarray(self.conn_mask)].mean()),
        }
