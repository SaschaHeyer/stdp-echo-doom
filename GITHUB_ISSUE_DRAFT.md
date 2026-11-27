### The Problem
Two open bottlenecks in getting living cortical cultures to play Doom convincingly:
1. **Silicon confound:** Trainable PPO encoders/decoders make it hard to separate tissue learning from silicon weights (the `braindoom` critique).
2. **No dopamine in a dish:** Dissociated cortical cultures only have two-factor Hebbian STDP, not three-factor reward-modulated STDP (R-STDP), so global DishBrain FEP noise struggles to assign credit to specific synapses.

### The Idea: Sign-Flipped Paired Echoes (SFPE)
Keep **zero trainable parameters in silicon** (3 fixed 2x2 sensory pads for enemy `LEFT` / `CENTER` / `RIGHT` in ViZDoom `basic.cfg`; raw unnormalized `argmax` over 3 fixed 2x2 motor pads on a 3-fold symmetric ring on the CL1 8x8 array).

After sensory pad $S_k$ evokes winning motor pad $M_a$, the game returns **only a scalar reward sign** $r \in \{+1, -1\}$ (never the optimal action). 20 ms later, we deliver 3 brief paired-pulse echoes:
- **$r = +1$ (good):** **Causal echo** $S_k \to M_a$ (`+8 ms` delay) to drive pathway-specific STDP **LTP**.
- **$r = -1$ (bad):** **Anti-causal echo** $M_a \to S_k$ (`+8 ms` delay, post-before-pre for the forward path) to drive pathway-specific STDP **LTD** and prune the erroneous connection.

In short, `sign(reward)` flips the millisecond pulse order on the culture's own chosen action, electrically emulating three-factor R-STDP on a two-factor STDP substrate.

### BL-1 + ViZDoom Results (5 Independent Cultures, Zero Silicon Weights)
Simulated on BL-1's core modules (`N = 1,000`, `lambda = 350 um`, AMPA+NMDA+GABA_A, Wagenaar-calibrated STP `U = 0.30, tau_rec = 800 ms`, scaled STDP `w_max = 0.42`, with a fix for BL-1's `_build_connectivity_dense` transpose bug at `N < 10k`).

Primary metric: **offline frozen-decoder probe** run after a **2.0 s silent washout** (STP/NMDA relaxed) with **STDP OFF, ViZDoom OFF, and feedback OFF** (chance = `33.3%`).

| Condition (n=5 cultures) | Pre-Probe | Post-Probe (2s washout) | Probe Delta | Frozen ViZDoom Action Acc | Target/Off $W_{\text{exc}}$ Ratio | Paired p vs SFPE | Post Spont Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SFPE (Ours)** | 36.7 +/- 9.4% | **87.3 +/- 10.5%** (70-98%) | **+50.7%** | **74.5 +/- 9.6%** | **3.55x** | - | 1.01 Hz |
| SFPE Causal-Only (no flip) | 43.0 +/- 8.7% | 67.3 +/- 19.0% (35-92%) | +24.3% | 54.0 +/- 14.6% | 1.66x | `0.0155` | 1.14 Hz |
| DishBrain FEP | 40.0 +/- 12.5% | 39.7 +/- 11.4% (23-53%) | -0.3% | 39.1 +/- 14.3% | 1.02x | `0.0025` | 0.91 Hz |
| Shuffled Feedback (same pulses, random sign) | 44.0 +/- 7.8% | 48.0 +/- 11.2% (30-63%) | +4.0% | 45.5 +/- 12.6% | 1.04x | `0.0060` | 1.06 Hz |
| No Feedback (unsupervised STDP) | 37.0 +/- 9.2% | 40.7 +/- 20.8% (15-65%) | +3.7% | 33.3 +/- 9.8% | 1.14x | `0.0016` | 1.15 Hz |
| No Cells (rate-matched random spikes) | 33.3 +/- 5.1% | 32.7 +/- 2.0% (30-35%) | -0.7% | 34.6 +/- 3.4% | n/a | `0.0004` | n/a |

**Additional stress tests:**
- **Reversal learning without resetting the culture (n=3):** Learned Mapping A (`42.2% -> 87.8%`), dropped to `9.4%` (`1.7%-15.0%`) when motor wiring flipped to counter-clockwise Mapping B, then rewired to **`67.2%`** (`56.7%-86.7%`) with zero silicon changes.
- **Physical axonal delays (300 um/ms, n=3):** Held full performance (`51.7% -> 87.8%` probe, `3.82x` weight ratio).
- **Honest limit (800-894 um opposite mapping, n=3):** With sparse direct synapses at ~2.5x `lambda`, probe still rose `13.3% -> 63.3%`, but frozen ViZDoom action accuracy plateaued at `48.4%`.

![SFPE BL-1 + ViZDoom Results](https://raw.githubusercontent.com/SaschaHeyer/stdp-echo-doom/main/results/learning_curves.png)

### Code & Ask: Real CL1 / Cortical Cloud Test Access
Full reproducible code, all controls, raw per-seed JSONs, one-page write-up, and a 1,000 Hz `cl-sdk` deployment script (`src/cl1_port.py`, biphasic charge-balanced pulses, 5 ms artifact blanking, interleaved shuffled-sign control + within-dish reversal protocol):
https://github.com/SaschaHeyer/stdp-echo-doom

Would Cortical Labs / `@SeanCole02` be open to granting a short **Cortical Cloud CL1 test slot** (or running the `cl-sdk` script on real human neurons) to test whether timing-reversed echoes beat interleaved shuffled-sign echoes and drive within-dish reversal learning on live tissue?
