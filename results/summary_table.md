# Experimental Results Across Independent Simulated Cultures

## 1. Main Benchmark (5 Independent Cultures × 6 Conditions)

All biological conditions use identical 1,000-neuron BL-1 cultures (`lambda=350 µm`, AMPA+NMDA+GABA_A, Wagenaar-calibrated STP `U=0.30, tau_rec=800 ms`, scaled STDP) and a **zero-parameter, zero-bias raw argmax decoder**. Offline probes follow a **2.0 s silent washout** with STDP OFF, ViZDoom OFF, and feedback OFF (chance = 33.3%).

| Condition | Pre-Probe Acc | Post-Probe Acc (2s washout) | Probe Δ | Post-ViZDoom Action Acc | Post-ViZDoom Kills | Post-ViZDoom Reward | Weight Ratio (Target/Off) | Post Spont Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SFPE (Ours)** | 36.7 ± 9.4% (26.7–51.7) | **87.3 ± 10.5% (70.0–98.3)** | 50.7 ± 7.7% (40.0–63.3) | 74.5 ± 9.6% (60.3–87.3) | 78.7 ± 21.7% (46.7–100.0) | 27.6 ± 41.3 (-31.1–72.0) | 3.55 ± 1.30× (2.22–5.47) | 1.01 ± 0.06 Hz (0.94–1.11) |
| **SFPE Causal-Only** | 43.0 ± 8.7% (33.3–58.3) | **67.3 ± 19.0% (35.0–91.7)** | 24.3 ± 18.9% (-1.7–50.0) | 54.0 ± 14.6% (28.2–70.1) | 62.7 ± 22.9% (33.3–93.3) | -2.2 ± 44.9 (-57.6–49.5) | 1.66 ± 0.21× (1.30–1.90) | 1.14 ± 0.32 Hz (0.93–1.78) |
| **DishBrain FEP (pairwise STDP)** | 40.0 ± 12.5% (25.0–61.7) | **39.7 ± 11.4% (23.3–53.3)** | -0.3 ± 12.8% (-20.0–15.0) | 39.1 ± 14.3% (13.6–56.1) | 36.0 ± 19.6% (6.7–66.7) | -54.6 ± 38.0 (-113.7–-0.8) | 1.02 ± 0.10× (0.91–1.19) | 0.91 ± 0.07 Hz (0.82–0.99) |
| **Shuffled Feedback** | 44.0 ± 7.8% (33.3–55.0) | **48.0 ± 11.2% (30.0–63.3)** | 4.0 ± 12.0% (-13.3–16.7) | 45.5 ± 12.6% (31.3–60.8) | 54.7 ± 22.9% (26.7–86.7) | -25.7 ± 41.8 (-79.6–29.2) | 1.04 ± 0.46× (0.38–1.56) | 1.06 ± 0.13 Hz (0.96–1.31) |
| **No Feedback** | 37.0 ± 9.2% (20.0–45.0) | **40.7 ± 20.8% (15.0–65.0)** | 3.7 ± 23.0% (-25.0–35.0) | 33.3 ± 9.8% (20.7–50.5) | 37.3 ± 20.5% (6.7–60.0) | -45.9 ± 37.5 (-97.9–1.3) | 1.14 ± 0.11× (1.01–1.29) | 1.15 ± 0.24 Hz (0.85–1.45) |
| **No Cells (Random)** | 33.3 ± 5.1% (26.7–41.7) | **32.7 ± 2.0% (30.0–35.0)** | -0.7 ± 5.0% (-6.7–8.3) | 34.6 ± 3.4% (29.9–37.6) | 41.3 ± 22.9% (20.0–80.0) | -49.2 ± 43.4 (-91.9–24.5) | n/a | n/a |

## 2. Statistical Tests vs. SFPE (Post-Probe & Frozen ViZDoom Action Accuracy)

Biological controls share identical initial cultures per seed and are tested via **paired two-sided $t$-tests** ($n=5$). `No Cells (Random)` has no biological substrate and is tested via **Welch's unpaired two-sided $t$-test**. All 5 post-probe comparisons survive **Holm–Bonferroni** multiple-comparison correction ($p_{\text{adj}} < 0.02$).

| Comparison | Test | Post-Probe Diff | $t$-stat | Raw $p$ (Post-Probe) | Holm–Bonferroni $p_{\text{adj}}$ | Cohen's $d$ | ViZDoom Action Diff | $p$ (ViZDoom) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SFPE vs. SFPE Causal-Only | Paired $t$ | +20.0% | 4.05 | `0.0155` | `0.0155` | 1.81 | +20.6% | `0.0021` |
| SFPE vs. DishBrain FEP (pairwise STDP) | Paired $t$ | +47.7% | 6.79 | `0.0025` | `0.0074` | 3.04 | +35.4% | `0.0005` |
| SFPE vs. Shuffled Feedback | Paired $t$ | +39.3% | 5.32 | `0.0060` | `0.0120` | 2.38 | +29.0% | `0.0297` |
| SFPE vs. No Feedback | Paired $t$ | +46.7% | 7.56 | `0.0016` | `0.0065` | 3.38 | +41.2% | `<0.0001` |
| SFPE vs. No Cells (Random) | Welch unpaired | +54.7% | 10.26 | `0.0004` | `0.0018` | 6.49 | +40.0% | `0.0005` |

## 3. Per-Seed Breakdown (Post-Probe Accuracy / Post-ViZDoom Action Accuracy)

| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|
| SFPE (Ours) | 27%→**90.0%** (72.5%) | 52%→**98.3%** (87.3%) | 32%→**81.7%** (69.8%) | 30%→**70.0%** (60.3%) | 43%→**96.7%** (82.8%) |
| SFPE Causal-Only | 33%→**75.0%** (55.3%) | 58%→**75.0%** (70.1%) | 45%→**60.0%** (50.7%) | 37%→**35.0%** (28.2%) | 42%→**91.7%** (65.7%) |
| DishBrain FEP (pairwise STDP) | 38%→**53.3%** (46.2%) | 62%→**51.7%** (56.1%) | 25%→**33.3%** (35.5%) | 32%→**36.7%** (13.6%) | 43%→**23.3%** (44.3%) |
| Shuffled Feedback | 33%→**48.3%** (31.3%) | 55%→**63.3%** (58.2%) | 38%→**55.0%** (45.8%) | 50%→**43.3%** (60.8%) | 43%→**30.0%** (31.5%) |
| No Feedback | 20%→**55.0%** (33.2%) | 45%→**65.0%** (50.5%) | 35%→**15.0%** (28.5%) | 42%→**16.7%** (20.7%) | 43%→**51.7%** (33.6%) |
| No Cells (Random) | 42%→**35.0%** (29.9%) | 27%→**35.0%** (37.6%) | 33%→**31.7%** (37.2%) | 35%→**31.7%** (30.8%) | 30%→**30.0%** (37.3%) |

## 4. Stress Test A: Reversal Learning (Mapping A → Mapping B, No Culture Reset)

Cultures first learn Mapping A (`S0→M0, S1→M1, S2→M2`), then the ViZDoom motor wiring is flipped to Mapping B (`S0→M2, S1→M0, S2→M1`, counter-clockwise neighbors) **without resetting synaptic weights or touching silicon**.

| Seed | Map A Pre-Probe | Map A Post-Probe | Flip → Map B Pre-Probe | Map B Post-Probe | Map B ViZDoom Action Acc | Map B Weight Ratio | Post Spont Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seed 0 | 36.7% | 98.3% | 1.7% | **86.7%** | 78.3% | 2.74× | 1.45 Hz |
| Seed 1 | 56.7% | 88.3% | 11.7% | **56.7%** | 49.3% | 4.92× | 1.57 Hz |
| Seed 2 | 33.3% | 76.7% | 15.0% | **58.3%** | 59.0% | 6.32× | 1.78 Hz |

## 5. Stress Test B: Spatial Range Limit (800–894 µm Opposite Mapping) & Axonal Delays

| Stress Test | Seeds | Pre-Probe Acc | Post-Probe Acc | Post-ViZDoom Action Acc | Post-ViZDoom Kills | Weight Ratio |
|---|---:|---:|---:|---:|---:|---:|
| SFPE + Axonal Delays (300 µm/ms, Mapping A) | 3 | 51.7 ± 7.2% (45.0–61.7) | **87.8 ± 11.6% (71.7–98.3)** | 71.7 ± 10.6% (62.0–86.5) | 77.8 ± 11.3% (66.7–93.3) | 3.82 ± 0.92× (2.86–5.06) |
| SFPE Hard Opposite Mapping (800–894 µm, sparse direct synapses) | 3 | 13.3 ± 5.9% (5.0–18.3) | **63.3 ± 11.8% (46.7–71.7)** | 48.4 ± 7.9% (40.5–59.1) | 44.4 ± 22.0% (20.0–73.3) | 10.34 ± 1.19× (9.46–12.03) |
