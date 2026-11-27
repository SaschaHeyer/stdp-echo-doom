# Sign-Flipped Paired Echoes (SFPE): Electrically Emulated Three-Factor R-STDP for Cortical Cultures Playing Doom

A genuinely novel, zero-silicon-parameter closed-loop reinforcement learning protocol for living cortical cultures on a 64-channel MEA (Cortical Labs CL1), built and skeptically tested in [BL-1](https://github.com/m9h/bl1) + real [ViZDoom](https://github.com/Farama-Foundation/ViZDoom).

## Core Idea (In One Paragraph)

Living cortical cultures on a CL1 chip lack dopaminergic neuromodulation, so they only have **two-factor Hebbian STDP** rather than **three-factor reward-modulated STDP (R-STDP)**—which is why global DishBrain FEP noise struggles to assign credit to specific synapses under plain STDP, while `doom-neuron` relies on PPO-trained silicon encoder/decoder networks (drawing the `braindoom` "it's just weights" critique). **Sign-Flipped Paired Echoes (SFPE)** uses **zero trainable silicon parameters** (fixed sensory pads, fixed raw-`argmax` motor decoder) and **pure scalar RL reward sign** $r \in \{+1, -1\}$ (never revealing the optimal action). Immediately after each game decision where sensory pad $S_k$ evoked winning motor pad $M_a$, SFPE translates $\text{sgn}(r)$ into the millisecond ordering of 3 paired-pulse echoes:
- **$r = +1$ (good action):** **Causal echo** $S_k \xrightarrow{+8\text{ ms}} M_a$ (pre-before-post $\Rightarrow$ pathway-specific STDP **LTP** on $S_k \to M_a$).
- **$r = -1$ (bad action):** **Anti-causal echo** $M_a \xrightarrow{+8\text{ ms}} S_k$ (post-before-pre for the forward pathway $\Rightarrow$ pathway-specific STDP **LTD** that prunes the erroneous $S_k \to M_a$ connection without ever specifying which action was right).

---

## Repository Structure

```text
stdp-echo-doom/
├── README.md                  # Setup, usage, architecture, and Cortical Cloud guide
├── WRITEUP.md                 # Concise one-page scientific report (idea, prior art, results, limits, CL1 criteria)
├── IDEAS_AND_PRIOR_ART.md     # 5 brainstormed candidate ideas + literature/GitHub prior-art audit for top 2
├── requirements.txt           # Dependencies (bl1, jax, vizdoom, numpy, scipy, matplotlib)
├── src/
│   ├── culture.py             # Fast 10 ms-chunked BL-1 cortical culture (1,000 neurons, lambda=350 um, Wagenaar STP, scaled STDP)
│   ├── doom_env.py            # Headless ViZDoom basic.cfg wrapper with dense correct-action metric & physics reward sign
│   ├── feedback.py            # All 6 protocols: sfpe, sfpe_causal_only, dishbrain_fep, shuffled_feedback, no_feedback, no_cells_random
│   ├── experiment.py          # Multi-seed benchmark, reversal-learning test, and opposite-mapping / axonal-delay stress tests
│   ├── plot_results.py        # Table + 4-panel figure generator
│   └── cl1_port.py            # Reference Cortical Cloud / cl-sdk deployment loop for real CL1 hardware
└── results/
    ├── summary_table.md       # Full multi-seed results table across all controls & stress tests
    ├── learning_curves.png    # 4-panel figure (offline probe, online ViZDoom, weight specificity, reversal learning)
    ├── benchmark_results.json # Raw per-seed, per-condition metrics (5 seeds x 6 conditions)
    ├── reversal_results.json  # Raw 3-seed reversal learning metrics (Mapping A -> Mapping B, no reset)
    └── stress_results.json    # Raw 3-seed opposite-mapping (800-894 um) & axonal-delay metrics
```

---

## Quickstart (Reproduce Everything Locally)

### 1. Install Environment (Python 3.12+)
```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Run a Single-Seed Quick Check (~2–3 min on Apple Silicon CPU)
```bash
python -m src.experiment --mode single --seeds 0 --conditions sfpe dishbrain_fep shuffled_feedback --steps 300 --out-dir results_quick
```

### 3. Run the Full 5-Seed Benchmark + Stress Tests
```bash
# Main benchmark (5 independent cultures x 6 conditions)
python -m src.experiment --mode benchmark --seeds 0 1 2 3 4 --steps 300 --out-dir results_raw

# Stress Test A: Reversal learning (Mapping A -> Mapping B without resetting culture)
python -m src.experiment --mode reversal --seeds 0 1 2 --steps 300 --out-dir results_raw --tag rev

# Stress Test B: Hard opposite-side mapping (800-894 um) & axonal delays (300 um/ms)
python -m src.experiment --mode stress --seeds 0 1 2 --steps 300 --out-dir results_raw --tag stress

# Aggregate tables and 4-panel figure
python -m src.plot_results --in-dir results_raw --out-dir results
```

---

## Key Simulation Details & BL-1 Bug Fix

Built directly on BL-1's core modules (`bl1.core`, `bl1.plasticity`, `bl1.network`, `bl1.mea`)—not `bl1.compat.cl_sdk` (which lacks plasticity):
1. **Wagenaar-Calibrated Dynamics:** 1,000 Izhikevich neurons (80% RS/IB/CH excitatory, 20% FS/LTS inhibitory) on a $3000 \times 3000\text{ }\mu\text{m}$ 2D substrate with $\lambda = 350\text{ }\mu\text{m}$, $p_{\max} = 0.21$, $g_{\text{exc}} = 0.12$ (63% AMPA / 37% NMDA with $\text{Mg}^{2+}$ block), $g_{\text{inh}} = 0.36$, and Tsodyks-Markram STP ($U = 0.30, \tau_{\text{rec}} = 800\text{ ms}$ for excitatory). Spontaneous firing settles at ~0.8–1.0 Hz with endogenous bursts—no silence or epileptic runaway.
2. **STDP Scaling & Chunking:** `w_max = 3.5 * g_exc = 0.42` (avoiding BL-1's default `w_max = 0.1` clipping bug). STDP updates are accumulated in 10 ms chunks (`dW = S.T @ P - Q.T @ S`) and `W_exc @ scale` is reused for AMPA and NMDA, achieving **~3.3× real time** on Apple M4 Pro CPU.
3. **BL-1 Dense Connectivity Transpose Fix:** In `bl1.network.topology._build_connectivity_dense` (used for $N < 10{,}000$), `exc_mask = connected & is_excitatory[:, None]` places presynaptic neurons on axis 0 instead of axis 1—opposite to `synapses.py` (`W @ spikes`) and `stdp.py` (`is_excitatory[None, :]`). `src/culture.py` detects and transposes this automatically so `W[post, pre]` is strictly enforced.
4. **Symmetric CL1 64-Channel Pad Layout:** Six non-overlapping $2 \times 2$ electrode pads in a 3-fold symmetric ring on the $8 \times 8$ CL1 array ($200\text{ }\mu\text{m}$ pitch). Every sensory pad $S_k$ sits $\sim 400\text{–}447\text{ }\mu\text{m}$ from **two** adjacent motor pads (clockwise `Mapping A` and counter-clockwise `Mapping B`) and $\sim 800\text{–}894\text{ }\mu\text{m}$ from the opposite pad (`Mapping OPP`).

---

## Summary of Experimental Results

See [`results/summary_table.md`](results/summary_table.md) and [`WRITEUP.md`](WRITEUP.md) for the full analysis and [`results/learning_curves.png`](results/learning_curves.png) for plots.

| Condition ($n=5$ cultures) | Pre-Probe Acc | Post-Probe Acc (2s washout, STDP OFF) | Probe $\Delta$ | Post-ViZDoom Action Acc | Weight Ratio ($W_{\text{tgt}}/W_{\text{off}}$) | Post Spont Rate |
|---|---:|---:|---:|---:|---:|---:|
| **SFPE (Ours)** | 36.7 ± 9.4% | **87.3 ± 10.5%** (70.0–98.3) | **+50.7 ± 7.7%** | **74.5 ± 9.6%** | **3.55 ± 1.30×** | 1.01 ± 0.06 Hz |
| SFPE Causal-Only (no timing flip) | 43.0 ± 8.7% | 67.3 ± 19.0% (35.0–91.7) | +24.3 ± 18.9% | 54.0 ± 14.6% | 1.66 ± 0.21× | 1.14 ± 0.32 Hz |
| DishBrain FEP | 40.0 ± 12.5% | 39.7 ± 11.4% (23.3–53.3) | -0.3 ± 12.8% | 39.1 ± 14.3% | 1.02 ± 0.10× | 0.91 ± 0.07 Hz |
| Shuffled Feedback (same pulses, random sign) | 44.0 ± 7.8% | 48.0 ± 11.2% (30.0–63.3) | +4.0 ± 12.0% | 45.5 ± 12.6% | 1.04 ± 0.46× | 1.06 ± 0.13 Hz |
| No Feedback (unsupervised STDP) | 37.0 ± 9.2% | 40.7 ± 20.8% (15.0–65.0) | +3.7 ± 23.0% | 33.3 ± 9.8% | 1.14 ± 0.11× | 1.15 ± 0.24 Hz |
| No Cells (rate-matched random spikes) | 33.3 ± 5.1% | 32.7 ± 2.0% (30.0–35.0) | -0.7 ± 5.0% | 34.6 ± 3.4% | n/a | n/a |

Paired two-sided $t$-tests ($n=5$ matched cultures): SFPE outperforms every control on post-training offline probe accuracy (`p = 0.0155` vs. Causal-Only, `p = 0.0025` vs. DishBrain FEP, `p = 0.0060` vs. Shuffled Feedback, `p = 0.0016` vs. No Feedback, `p = 0.0004` vs. No Cells). In **Reversal Learning** ($n=3$, no culture reset), flipping from Mapping A (`42.2% -> 87.8%`) to Mapping B drops probe accuracy to `9.4%`, after which SFPE rewires the same cultures to **`67.2%`** (`56.7%–86.7%`).

---

## How to Run This on a Real CL1 via Cortical Cloud

A ready-to-adapt hardware loop is provided in [`src/cl1_port.py`](src/cl1_port.py). To deploy onto a real CL1 chip:
1. **Package & Dependencies:** Add `cl-sdk` and `vizdoom` to `requirements.txt` (on CL1 hardware, `cl-sdk` consolidates automatically with the device's `cl-api` wheel).
2. **Electrode Selection & Impedance Check:** Run a 60-second baseline recording on the CL1 via `cl.open()`, pick 6 healthy active $2 \times 2$ pads separated by $\sim 400\text{–}600\text{ }\mu\text{m}$ (avoiding dead/high-impedance channels), and log evoked propagation latencies $\tau_{\text{prop}}(S_k \to M_j)$ via single test pulses (`1.0–2.0 uA`, `200 us` charge-balanced biphasic).
3. **Sub-Millisecond Timing Loop:** Run `neurons.loop(ticks_per_second=1000)` (1 ms resolution) using `cl.StimDesign(200, -1.5, 200, 1.5)` so the causal ($S_k \xrightarrow{+\Delta t} M_a$) and anti-causal ($M_a \xrightarrow{+\Delta t} S_k$) inter-pulse delay $\Delta t \approx \tau_{\text{prop}} + 5\text{ ms}$ ($\sim 10\text{–}15\text{ ms}$) is executed deterministically on CL1 FPGA hardware with `5–10 ms` post-stimulus artifact blanking.
4. **Mandatory Hardware Controls:** Always run interleaved **Shuffled-Sign Echo** sessions and **Reversal Learning** (`Mapping A -> Mapping B`) on the same dish, with a **≥ 5 s silent washout** before every offline frozen-decoder probe.
