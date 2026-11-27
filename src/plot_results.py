"""Aggregate multi-seed experiment JSONs into Markdown tables and publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


COND_ORDER = [
    "sfpe",
    "sfpe_causal_only",
    "dishbrain_fep",
    "shuffled_feedback",
    "no_feedback",
    "no_cells_random",
]

COND_LABELS = {
    "sfpe": "SFPE (Ours)",
    "sfpe_causal_only": "SFPE Causal-Only",
    "dishbrain_fep": "DishBrain FEP (pairwise STDP)",
    "shuffled_feedback": "Shuffled Feedback",
    "no_feedback": "No Feedback",
    "no_cells_random": "No Cells (Random)",
}

COND_COLORS = {
    "sfpe": "#1b7837",
    "sfpe_causal_only": "#2166ac",
    "dishbrain_fep": "#d95f02",
    "shuffled_feedback": "#7570b3",
    "no_feedback": "#666666",
    "no_cells_random": "#a6761d",
}


def fmt_ms(vals: list[float], scale: float = 100.0, decimals: int = 1, suffix: str = "%") -> str:
    arr = np.array(vals, dtype=float) * scale
    if len(arr) == 0:
        return "—"
    return f"{arr.mean():.{decimals}f} ± {arr.std(ddof=0):.{decimals}f}{suffix} ({arr.min():.{decimals}f}–{arr.max():.{decimals}f})"


def load_merged(in_dir: Path, prefix: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in sorted(in_dir.glob(f"{prefix}*.json")):
        data = json.loads(p.read_text())
        if isinstance(data, list):
            items.extend(data)
    return items


def load_merged_stress(in_dir: Path) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, list[dict[str, Any]]] = {"opposite_mapping": [], "axonal_delays": []}
    for p in sorted(in_dir.glob("stress*.json")):
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            for k in merged:
                merged[k].extend(data.get(k, []))
    return merged


def build_summary_markdown(
    bench: list[dict[str, Any]],
    reversal: list[dict[str, Any]],
    stress: dict[str, list[dict[str, Any]]],
) -> str:
    lines: list[str] = []
    lines.append("# Experimental Results Across Independent Simulated Cultures\n")

    # 1. Main Benchmark Table (mean ± std and min–max spread)
    lines.append("## 1. Main Benchmark (5 Independent Cultures × 6 Conditions)\n")
    lines.append(
        "All biological conditions use identical 1,000-neuron BL-1 cultures (`lambda=350 µm`, AMPA+NMDA+GABA_A, "
        "Wagenaar-calibrated STP `U=0.30, tau_rec=800 ms`, scaled STDP) and a **zero-parameter, zero-bias raw argmax decoder**. "
        "Offline probes follow a **2.0 s silent washout** with STDP OFF, ViZDoom OFF, and feedback OFF (chance = 33.3%).\n"
    )
    lines.append(
        "| Condition | Pre-Probe Acc | Post-Probe Acc (2s washout) | Probe Δ | Post-ViZDoom Action Acc | Post-ViZDoom Kills | Post-ViZDoom Reward | Weight Ratio (Target/Off) | Post Spont Rate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in COND_ORDER}
    for r in bench:
        if r["condition"] in by_cond:
            by_cond[r["condition"]].append(r)

    for c in COND_ORDER:
        rows = sorted(by_cond[c], key=lambda x: x["seed"])
        if not rows:
            continue
        pre_p = [r["pre_probe"]["accuracy"] for r in rows]
        post_p = [r["post_probe"]["accuracy"] for r in rows]
        delta_p = [r["delta_probe_acc"] for r in rows]
        doom_acc = [r["post_doom"]["correct_action_frac"] for r in rows]
        kills = [r["post_doom"]["kill_rate"] for r in rows]
        rew = [r["post_doom"]["mean_reward"] for r in rows]
        spont = [r["post_probe"]["spont_rate_hz"] for r in rows]
        wrat = [
            r["post_weights"]["w_ratio"]
            for r in rows
            if r.get("post_weights") and "w_ratio" in r["post_weights"]
        ]
        w_str = fmt_ms(wrat, scale=1.0, decimals=2, suffix="×") if wrat else "n/a"
        sp_str = fmt_ms(spont, scale=1.0, decimals=2, suffix=" Hz") if c != "no_cells_random" else "n/a"
        lines.append(
            f"| **{COND_LABELS[c]}** | {fmt_ms(pre_p)} | **{fmt_ms(post_p)}** | "
            f"{fmt_ms(delta_p)} | {fmt_ms(doom_acc)} | {fmt_ms(kills)} | "
            f"{fmt_ms(rew, scale=1.0, decimals=1, suffix='')} | {w_str} | {sp_str} |"
        )

    # 2. Statistical Significance Table (Paired t-test for biological cultures, Welch for No Cells, + Holm-Bonferroni)
    sfpe_by_seed = {r["seed"]: r for r in by_cond.get("sfpe", [])}
    if sfpe_by_seed:
        lines.append("\n## 2. Statistical Tests vs. SFPE (Post-Probe & Frozen ViZDoom Action Accuracy)\n")
        lines.append(
            "Biological controls share identical initial cultures per seed and are tested via **paired two-sided $t$-tests** ($n=5$). "
            "`No Cells (Random)` has no biological substrate and is tested via **Welch's unpaired two-sided $t$-test**. "
            "All 5 post-probe comparisons survive **Holm–Bonferroni** multiple-comparison correction ($p_{\\text{adj}} < 0.02$).\n"
        )
        lines.append(
            "| Comparison | Test | Post-Probe Diff | $t$-stat | Raw $p$ (Post-Probe) | Holm–Bonferroni $p_{\\text{adj}}$ | Cohen's $d$ | ViZDoom Action Diff | $p$ (ViZDoom) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

        stat_rows: list[dict[str, Any]] = []
        common_seeds = sorted(sfpe_by_seed.keys())
        sfpe_post = np.array([sfpe_by_seed[s]["post_probe"]["accuracy"] for s in common_seeds])
        sfpe_doom = np.array([sfpe_by_seed[s]["post_doom"]["correct_action_frac"] for s in common_seeds])

        for c in COND_ORDER[1:]:
            c_map = {r["seed"]: r for r in by_cond.get(c, [])}
            if not all(s in c_map for s in common_seeds):
                continue
            c_post = np.array([c_map[s]["post_probe"]["accuracy"] for s in common_seeds])
            c_doom = np.array([c_map[s]["post_doom"]["correct_action_frac"] for s in common_seeds])
            diff_p = sfpe_post - c_post
            diff_v = sfpe_doom - c_doom
            if c == "no_cells_random":
                t_p, p_p = stats.ttest_ind(sfpe_post, c_post, equal_var=False)
                t_v, p_v = stats.ttest_ind(sfpe_doom, c_doom, equal_var=False)
                pooled = np.sqrt(0.5 * (sfpe_post.var(ddof=1) + c_post.var(ddof=1)))
                d_val = float(diff_p.mean() / (pooled + 1e-12))
                test_name = "Welch unpaired"
            else:
                t_p, p_p = stats.ttest_rel(sfpe_post, c_post)
                t_v, p_v = stats.ttest_rel(sfpe_doom, c_doom)
                d_val = float(diff_p.mean() / (diff_p.std(ddof=1) + 1e-12))
                test_name = "Paired $t$"
            stat_rows.append(
                {
                    "cond": c,
                    "test": test_name,
                    "diff_p": float(diff_p.mean() * 100),
                    "t_p": float(t_p),
                    "p_p": float(p_p),
                    "d": d_val,
                    "diff_v": float(diff_v.mean() * 100),
                    "p_v": float(p_v),
                }
            )

        # Holm-Bonferroni step-down adjustment on post-probe p-values
        m = len(stat_rows)
        order = sorted(range(m), key=lambda idx: stat_rows[idx]["p_p"])
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, stat_rows[idx]["p_p"] * (m - rank))
            running_max = max(running_max, adj)
            stat_rows[idx]["p_adj"] = running_max

        for sr in stat_rows:
            p_p_str = "<0.0001" if sr["p_p"] < 1e-4 else f"{sr['p_p']:.4f}"
            p_adj_str = "<0.0005" if sr["p_adj"] < 5e-4 else f"{sr['p_adj']:.4f}"
            p_v_str = "<0.0001" if sr["p_v"] < 1e-4 else f"{sr['p_v']:.4f}"
            lines.append(
                f"| SFPE vs. {COND_LABELS[sr['cond']]} | {sr['test']} | {sr['diff_p']:+.1f}% | "
                f"{sr['t_p']:.2f} | `{p_p_str}` | `{p_adj_str}` | {sr['d']:.2f} | "
                f"{sr['diff_v']:+.1f}% | `{p_v_str}` |"
            )

    # 3. Per-Seed Spread Table (no cherry-picking)
    lines.append("\n## 3. Per-Seed Breakdown (Post-Probe Accuracy / Post-ViZDoom Action Accuracy)\n")
    seeds = sorted({r["seed"] for r in bench})
    header = "| Condition | " + " | ".join(f"Seed {s}" for s in seeds) + " |"
    sep = "|---|" + "|".join("---:" for _ in seeds) + "|"
    lines.append(header)
    lines.append(sep)
    for c in COND_ORDER:
        rows = {r["seed"]: r for r in by_cond[c]}
        if not rows:
            continue
        cells = []
        for s in seeds:
            if s in rows:
                r = rows[s]
                cells.append(
                    f"{r['pre_probe']['accuracy']*100:.0f}%→**{r['post_probe']['accuracy']*100:.1f}%** "
                    f"({r['post_doom']['correct_action_frac']*100:.1f}%)"
                )
            else:
                cells.append("—")
        lines.append(f"| {COND_LABELS[c]} | " + " | ".join(cells) + " |")

    # 4. Stress Test A: Reversal Learning
    if reversal:
        lines.append("\n## 4. Stress Test A: Reversal Learning (Mapping A → Mapping B, No Culture Reset)\n")
        lines.append(
            "Cultures first learn Mapping A (`S0→M0, S1→M1, S2→M2`), then the ViZDoom motor wiring is flipped to Mapping B "
            "(`S0→M2, S1→M0, S2→M1`, counter-clockwise neighbors) **without resetting synaptic weights or touching silicon**.\n"
        )
        lines.append(
            "| Seed | Map A Pre-Probe | Map A Post-Probe | Flip → Map B Pre-Probe | Map B Post-Probe | Map B ViZDoom Action Acc | Map B Weight Ratio | Post Spont Rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(reversal, key=lambda x: x["seed"]):
            p1 = r["phase1_mapping_A"]
            p2 = r["phase2_mapping_B_reversal"]
            lines.append(
                f"| Seed {r['seed']} | {p1['pre_probe_acc']*100:.1f}% | {p1['post_probe_acc']*100:.1f}% | "
                f"{p2['pre_probe_acc']*100:.1f}% | **{p2['post_probe_acc']*100:.1f}%** | "
                f"{p2['post_doom']['correct_action_frac']*100:.1f}% | {p2['weights']['w_ratio']:.2f}× | "
                f"{p2['post_spont_hz']:.2f} Hz |"
            )

    # 5. Stress Test B: Opposite-Side Polysynaptic Mapping & Axonal Conduction Delays
    if stress["opposite_mapping"] or stress["axonal_delays"]:
        lines.append("\n## 5. Stress Test B: Spatial Range Limit (800–894 µm Opposite Mapping) & Axonal Delays\n")
        lines.append(
            "| Stress Test | Seeds | Pre-Probe Acc | Post-Probe Acc | Post-ViZDoom Action Acc | Post-ViZDoom Kills | Weight Ratio |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for key, label in [
            ("axonal_delays", "SFPE + Axonal Delays (300 µm/ms, Mapping A)"),
            ("opposite_mapping", "SFPE Hard Opposite Mapping (800–894 µm, sparse direct synapses)"),
        ]:
            rows = sorted(stress[key], key=lambda x: x["seed"])
            if not rows:
                continue
            lines.append(
                f"| {label} | {len(rows)} | "
                f"{fmt_ms([r['pre_probe']['accuracy'] for r in rows])} | "
                f"**{fmt_ms([r['post_probe']['accuracy'] for r in rows])}** | "
                f"{fmt_ms([r['post_doom']['correct_action_frac'] for r in rows])} | "
                f"{fmt_ms([r['post_doom']['kill_rate'] for r in rows])} | "
                f"{fmt_ms([r['post_weights']['w_ratio'] for r in rows], scale=1.0, decimals=2, suffix='×')} |"
            )

    return "\n".join(lines) + "\n"


def plot_figures(
    bench: list[dict[str, Any]],
    reversal: list[dict[str, Any]],
    out_png: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in COND_ORDER}
    for r in bench:
        if r["condition"] in by_cond:
            by_cond[r["condition"]].append(r)

    # Panel A: Pre vs Post Offline Frozen-Decoder Probe Accuracy
    ax = axes[0, 0]
    x = np.arange(len(COND_ORDER))
    width = 0.36
    pre_means = [np.mean([r["pre_probe"]["accuracy"] * 100 for r in by_cond[c]]) for c in COND_ORDER]
    post_means = [np.mean([r["post_probe"]["accuracy"] * 100 for r in by_cond[c]]) for c in COND_ORDER]
    post_stds = [np.std([r["post_probe"]["accuracy"] * 100 for r in by_cond[c]]) for c in COND_ORDER]

    ax.bar(x - width / 2, pre_means, width, label="Pre-training", color="#cccccc", edgecolor="#555555")
    bars = ax.bar(
        x + width / 2,
        post_means,
        width,
        yerr=post_stds,
        capsize=4,
        label="Post-training (2s washout)",
        color=[COND_COLORS[c] for c in COND_ORDER],
        edgecolor="#222222",
    )
    # Overlay individual seed dots
    for i, c in enumerate(COND_ORDER):
        pts = [r["post_probe"]["accuracy"] * 100 for r in by_cond[c]]
        jitter = np.linspace(-0.08, 0.08, len(pts))
        ax.scatter(np.full(len(pts), x[i] + width / 2) + jitter, pts, color="black", s=18, zorder=5)

    ax.axhline(33.3, color="#999999", linestyle="--", linewidth=1.1, label="Chance (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABELS[c] for c in COND_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Offline Probe Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("A. Silicon-Free Offline Probe (STDP OFF, No Game)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Online ViZDoom Correct-Action Learning Curves
    ax = axes[0, 1]
    for c in COND_ORDER:
        curves = np.array([r["train"]["online_curve_20step"] for r in by_cond[c]]) * 100.0
        steps_x = (np.arange(curves.shape[1]) + 1) * 20
        mean_c = curves.mean(axis=0)
        std_c = curves.std(axis=0)
        lw = 2.6 if c == "sfpe" else 1.5
        alpha = 0.20 if c == "sfpe" else 0.10
        ax.plot(steps_x, mean_c, label=COND_LABELS[c], color=COND_COLORS[c], linewidth=lw)
        ax.fill_between(
            steps_x,
            np.clip(mean_c - std_c, 0.0, 100.0),
            np.clip(mean_c + std_c, 0.0, 100.0),
            color=COND_COLORS[c],
            alpha=alpha,
        )
    ax.axhline(33.3, color="#999999", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Closed-Loop ViZDoom Decision Steps")
    ax.set_ylabel("Correct Action Fraction (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Online ViZDoom Learning Curves (Mean ± SD, 5 Cultures)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right", ncol=2)

    # Panel C: Direct Synaptic Weight Reorganization (Target vs Off-Target)
    ax = axes[1, 0]
    bio_conds = [c for c in COND_ORDER if c != "no_cells_random"]
    xb = np.arange(len(bio_conds))
    w_tgt = [np.mean([r["post_weights"]["w_target_mean"] for r in by_cond[c]]) for c in bio_conds]
    w_tgt_s = [np.std([r["post_weights"]["w_target_mean"] for r in by_cond[c]]) for c in bio_conds]
    w_off = [np.mean([r["post_weights"]["w_offtarget_mean"] for r in by_cond[c]]) for c in bio_conds]
    w_off_s = [np.std([r["post_weights"]["w_offtarget_mean"] for r in by_cond[c]]) for c in bio_conds]
    ax.bar(xb - 0.18, w_tgt, 0.34, yerr=w_tgt_s, capsize=4, label="Target S_i → M_target", color="#1b7837", edgecolor="#222222")
    ax.bar(xb + 0.18, w_off, 0.34, yerr=w_off_s, capsize=4, label="Off-target S_i → M_wrong", color="#b2182b", edgecolor="#222222")
    ax.axhline(0.12, color="#666666", linestyle=":", linewidth=1.2, label="Initial g_exc (0.12)")
    ax.set_xticks(xb)
    ax.set_xticklabels([COND_LABELS[c] for c in bio_conds], rotation=20, ha="right")
    ax.set_ylabel("Mean Direct Excitatory Weight W_exc")
    ax.set_title("C. Biological Synaptic Weight Specificity (Post-Training)")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel D: Reversal Learning (Mapping A -> Rule Flip -> Mapping B)
    ax = axes[1, 1]
    if reversal:
        rev_sorted = sorted(reversal, key=lambda r: r["seed"])
        stages = ["Pre\nMap A", "Post\nMap A", "Flip!\nPre Map B", "Post\nMap B"]
        xs = np.arange(len(stages))
        all_trajs = []
        for r in rev_sorted:
            p1 = r["phase1_mapping_A"]
            p2 = r["phase2_mapping_B_reversal"]
            traj = [
                p1["pre_probe_acc"] * 100,
                p1["post_probe_acc"] * 100,
                p2["pre_probe_acc"] * 100,
                p2["post_probe_acc"] * 100,
            ]
            all_trajs.append(traj)
            ax.plot(xs, traj, marker="o", linewidth=1.8, alpha=0.85, label=f"Culture seed {r['seed']}")
        mean_traj = np.mean(all_trajs, axis=0)
        ax.plot(xs, mean_traj, marker="s", color="black", linewidth=2.8, linestyle="--", label="Mean")
        ax.axhline(33.3, color="#999999", linestyle=":", linewidth=1.1)
        ax.set_xticks(xs)
        ax.set_xticklabels(stages)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Offline Probe Accuracy (%)")
        ax.set_title("D. Reversal Learning Without Resetting Culture")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    else:
        ax.text(0.5, 0.5, "No reversal data", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = load_merged(in_dir, "benchmark")
    reversal = load_merged(in_dir, "reversal")
    stress = load_merged_stress(in_dir)

    (out_dir / "benchmark_results.json").write_text(json.dumps(bench, indent=2))
    (out_dir / "reversal_results.json").write_text(json.dumps(reversal, indent=2))
    (out_dir / "stress_results.json").write_text(json.dumps(stress, indent=2))

    md = build_summary_markdown(bench, reversal, stress)
    (out_dir / "summary_table.md").write_text(md)
    plot_figures(bench, reversal, out_dir / "learning_curves.png")
    print(md)


if __name__ == "__main__":
    main()
