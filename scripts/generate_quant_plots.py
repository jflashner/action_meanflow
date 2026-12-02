#!/usr/bin/env python3
"""
Generate quantitative publication figures from ./results/final/metrics/results.json,
./runs/*/*/seed1/eval/test_ema_h300_100k.json, and ./results/final/logs/training_cost_summary.json:
  1. fig3_rollout_curves.{pdf,png}: Rollout PSNR & LPIPS curves (t = 1..300) for Boxing & Breakout
  2. fig3b_action_responsiveness.{pdf,png}: Delta PSNR (real - random actions) curves
  3. fig4_cost_vs_quality.{pdf,png}: Training Cost vs. Rollout Quality (Self Forcing, Ctx Noise, Hybrid & baselines)
  4. fig5_nfe_scaling.{pdf,png}: NFE scaling (NFE = 1, 2, 3, 4) for FVD-16 & Next-Frame PSNR
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "final" / "figures"

METHOD_CFG = {
    ("wm_edm", 3): ("EDM (3-step)", "#1d4ed8", "-", "o"),
    ("wm_edm", 1): ("EDM (1-step)", "#60a5fa", "--", "o"),
    ("wm_edm_distill", 1): ("Distilled EDM (1-step)", "#0284c7", "-.", "*"),
    ("wm_fm", 1): ("Flow Matching (1-step)", "#ea580c", ":", "s"),
    ("wm_shortcut", 1): ("Shortcut fixed (1-step)", "#10b981", "--", "^"),
    ("wm_meanflow", 1): ("MeanFlow (1-step)", "#d97706", "-", "D"),
    ("wm_meanflow_ctxnoise", 1): ("MeanFlow + Ctx Noise (1-step)", "#7c3aed", "-", "X"),
    ("wm_meanflow_selfforcing", 1): ("MeanFlow + Self Forcing (1-step)", "#059669", "-", "P"),
    ("wm_meanflow_sf_ctxnoise", 1): ("MeanFlow + Hybrid (SF + CtxNoise, 1-step)", "#c026d3", "-", "H"),
}

GAMES = ["Boxing", "Breakout"]


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.size": 9.0,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#64748b",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })


def load_eval_curves() -> Dict[Tuple[str, str, int], Dict[str, np.ndarray]]:
    curves = {}
    for (method, nfe) in METHOD_CFG:
        for game in GAMES:
            p = ROOT / "runs" / method / game / "seed1" / "eval" / "test_ema_h300_100k.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            c = data["nfe"][str(nfe)]["rollout"]["curves"]
            curves[(game, method, nfe)] = {k: np.asarray(v, dtype=np.float64) for k, v in c.items()}
    return curves


def plot_rollout_curves(curves: Dict) -> None:
    """fig3_rollout_curves.{pdf,png}: 2x2 grid (PSNR top, LPIPS bottom) for Boxing & Breakout."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), sharex=True)
    for col, game in enumerate(GAMES):
        ax_psnr = axes[0, col]
        ax_lpips = axes[1, col]
        for (method, nfe), (lbl, color, ls, _) in METHOD_CFG.items():
            c = curves[(game, method, nfe)]
            t = np.arange(1, len(c["psnr"]) + 1)
            lw = 2.2 if ("selfforcing" in method or "ctxnoise" in method or "distill" in method or method == "wm_meanflow") else 1.6
            ax_psnr.plot(t, c["psnr"], label=lbl, color=color, linestyle=ls, linewidth=lw)
            ax_lpips.plot(t, c["lpips"], label=lbl, color=color, linestyle=ls, linewidth=lw)

        ax_psnr.set_title(game, fontweight="bold", loc="left", pad=6)
        ax_lpips.set_xscale("log")
        ax_lpips.set_xlim(1, 300)
        ax_lpips.set_xticks([1, 5, 10, 25, 50, 100, 300])
        ax_lpips.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax_lpips.set_xlabel("Rollout step $t$ (frames)")

    axes[0, 0].set_ylabel("Rollout PSNR vs. GT (dB) $\\uparrow$")
    axes[1, 0].set_ylabel("Rollout LPIPS vs. GT $\\downarrow$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.01)
    )
    fig.suptitle("300-Step Autoregressive Rollout Quality (100k Matched Test Protocol)", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.145, 1, 0.95))
    fig.savefig(OUT_DIR / "fig3_rollout_curves.png", dpi=260)
    fig.savefig(OUT_DIR / "fig3_rollout_curves.pdf")
    plt.close(fig)

    # Also save fig3b_action_responsiveness
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=False)
    for col, game in enumerate(GAMES):
        ax = axes[col]
        for (method, nfe), (lbl, color, ls, _) in METHOD_CFG.items():
            c = curves[(game, method, nfe)]
            t = np.arange(1, len(c["delta_psnr"]) + 1)
            lw = 2.1 if ("selfforcing" in method or "ctxnoise" in method or "distill" in method or method == "wm_meanflow") else 1.5
            ax.plot(t, c["delta_psnr"], label=lbl, color=color, linestyle=ls, linewidth=lw)
        ax.axhline(0.0, color="#94a3b8", linewidth=0.8, linestyle="-")
        ax.set_title(game, fontweight="bold", loc="left", pad=6)
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
        ax.set_xticks([1, 5, 10, 25, 50, 100, 300])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Rollout step $t$ (frames)")
    axes[0].set_ylabel("$\\Delta$PSNR (real $-$ random actions, dB) $\\uparrow$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.01)
    )
    fig.suptitle("Action Responsiveness Across 300-Step Rollouts (100k Updates)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.23, 1, 0.93))
    fig.savefig(OUT_DIR / "fig3b_action_responsiveness.png", dpi=260)
    fig.savefig(OUT_DIR / "fig3b_action_responsiveness.pdf")
    plt.close(fig)


def plot_cost_vs_quality() -> None:
    """
    fig4_cost_vs_quality.{pdf,png}:
      Left panel: Training time per 1k updates (s/1k upd) & % overhead vs EDM / MeanFlow
      Middle & Right panels: Rollout Quality (L300 & FVD-16) vs Training Cost on Boxing & Breakout
    """
    results = json.loads((ROOT / "results" / "final" / "metrics" / "results.json").read_text(encoding="utf-8"))
    cost_rows = json.loads((ROOT / "results" / "final" / "logs" / "training_cost_summary.json").read_text(encoding="utf-8"))

    # Lookup helper
    res_map = {(r["game"], r["method"], r["nfe"]): r for r in results}
    cost_map = {(r["game"], r["experiment"]): r for r in cost_rows}

    fig = plt.figure(figsize=(14.4, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.0, 1.0], wspace=0.31)

    # Panel A: Training Cost Breakdown (averaged across Boxing & Breakout over 100k updates)
    ax_bar = fig.add_subplot(gs[0, 0])
    bar_specs = [
        ("wm_edm", "EDM\n(Base)", "#2563eb"),
        ("wm_fm", "Flow\nMatching", "#ea580c"),
        ("wm_shortcut", "Shortcut\n(Fixed)", "#10b981"),
        ("wm_meanflow", "MeanFlow\n(JVP)", "#d97706"),
        ("wm_meanflow_ctxnoise", "MF + Ctx\nNoise", "#7c3aed"),
        ("wm_edm_distill", "Distilled\nEDM (1-step)", "#0284c7"),
        ("wm_meanflow_sf_ctxnoise", "MF + Hybrid\n(SF+Ctx, avg)", "#c026d3"),
        ("wm_meanflow_selfforcing", "MF + Self\nForcing (avg)", "#059669"),
    ]
    y_pos = np.arange(len(bar_specs))
    edm_base = np.mean([cost_map[(g, "wm_edm")]["mean_sec_per_1k_updates"] for g in GAMES])
    mf_base = np.mean([cost_map[(g, "wm_meanflow")]["mean_sec_per_1k_updates"] for g in GAMES])

    sf_exps = {
        "wm_meanflow_sf_ctxnoise": ("#701a75", "#86198f"),
        "wm_meanflow_selfforcing": ("#064e3b", "#065f46"),
    }

    for idx, (exp, _, color) in enumerate(bar_specs):
        s_1k = float(np.mean([cost_map[(g, exp)]["mean_sec_per_1k_updates"] for g in GAMES]))
        ax_bar.barh(idx, s_1k, color=color, height=0.62, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)
        oh_edm = (s_1k / edm_base - 1.0) * 100.0
        oh_mf = (s_1k / mf_base - 1.0) * 100.0
        if exp in sf_exps:
            c_mark, c_txt = sf_exps[exp]
            ax_bar.text(
                s_1k - 6.0, idx, f"{s_1k:.1f}s ({oh_mf:+.1f}% vs MF)",
                va="center", ha="right", fontsize=7.2, color="#ffffff", fontweight="bold"
            )
            active_sf = float(np.mean([cost_map[(g, exp)]["active_sf_sec_per_1k"] for g in GAMES]))
            oh_active_mf = (active_sf / mf_base - 1.0) * 100.0
            ax_bar.plot(active_sf, idx, marker="D", markersize=5.8, color=c_mark, zorder=5)
            ax_bar.hlines(idx, s_1k, active_sf, colors=c_mark, linestyles="--", linewidth=1.5, zorder=4)
            ax_bar.text(
                active_sf + 10.0, idx,
                f"active SF: {active_sf:.1f}s ({oh_active_mf:+.1f}% vs MF)",
                ha="left", va="center", fontsize=7.0, color=c_txt, fontweight="bold"
            )
        else:
            if exp == "wm_edm":
                txt = f"{s_1k:.1f}s (1.00×)"
            elif exp == "wm_meanflow_ctxnoise":
                txt = f"{s_1k:.1f}s ({oh_mf:+.1f}% vs MF)"
            else:
                txt = f"{s_1k:.1f}s ({oh_edm:+.1f}% vs EDM)"
            ax_bar.text(s_1k + 5.0, idx, txt, va="center", ha="left", fontsize=7.4, color="#0f172a", fontweight="medium")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([b[1] for b in bar_specs], fontsize=7.9)
    ax_bar.set_ylim(-0.6, len(bar_specs) - 0.35)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 670)
    ax_bar.set_xlabel("Training Time per 1k Updates (s, 100k Avg)")
    ax_bar.set_title("(a) Training Cost & Overhead", fontweight="bold", loc="left", pad=6)

    # Panels B & C: Training Cost vs. Rollout Quality (L300, annotated with FVD-16)
    scatter_specs = [
        ("wm_edm", 3, "EDM (3-step)", "#1d4ed8", "o"),
        ("wm_edm", 1, "EDM (1-step)", "#60a5fa", "o"),
        ("wm_edm_distill", 1, "Distilled EDM (1-step)", "#0284c7", "*"),
        ("wm_fm", 1, "Flow Matching (1-step)", "#ea580c", "s"),
        ("wm_shortcut", 1, "Shortcut fixed (1-step)", "#10b981", "^"),
        ("wm_meanflow", 1, "MeanFlow (1-step)", "#d97706", "D"),
        ("wm_meanflow_ctxnoise", 1, "MF + Ctx Noise (1-step)", "#7c3aed", "X"),
        ("wm_meanflow_ctxnoise", 2, "MF + Ctx Noise (2-step)", "#a78bfa", "X"),
        ("wm_meanflow_selfforcing", 1, "MF + Self Forcing (1-step)", "#059669", "P"),
        ("wm_meanflow_sf_ctxnoise", 1, "MF + Hybrid (1-step)", "#c026d3", "H"),
        ("wm_meanflow_sf_ctxnoise", 2, "MF + Hybrid (2-step)", "#e879f9", "H"),
    ]

    # Exact coordinates (tx, ty, ha) in data coords — strictly collision-free for 100k metrics
    anchors_boxing = {
        ("wm_fm", 1): (155, 0.203, "left"),
        ("wm_edm", 1): (180, 0.184, "left"),
        ("wm_edm", 3): (136, 0.124, "left"),
        ("wm_shortcut", 1): (196, 0.110, "center"),
        ("wm_meanflow", 1): (254, 0.190, "center"),
        ("wm_meanflow_ctxnoise", 1): (296, 0.171, "left"),
        ("wm_edm_distill", 1): (296, 0.153, "left"),
        ("wm_meanflow_ctxnoise", 2): (296, 0.136, "left"),
        ("wm_meanflow_sf_ctxnoise", 2): (326, 0.118, "left"),
        ("wm_meanflow_selfforcing", 1): (326, 0.102, "left"),
        ("wm_meanflow_sf_ctxnoise", 1): (326, 0.087, "left"),
    }
    anchors_breakout = {
        ("wm_meanflow", 1): (269, 0.094, "center"),
        ("wm_fm", 1): (126, 0.072, "left"),
        ("wm_shortcut", 1): (196, 0.059, "center"),
        ("wm_edm", 3): (126, 0.032, "left"),
        ("wm_edm", 1): (126, 0.002, "left"),
        ("wm_meanflow_ctxnoise", 1): (326, 0.072, "left"),
        ("wm_edm_distill", 1): (326, 0.057, "left"),
        ("wm_meanflow_ctxnoise", 2): (326, 0.042, "left"),
        ("wm_meanflow_sf_ctxnoise", 2): (326, 0.027, "left"),
        ("wm_meanflow_selfforcing", 1): (326, 0.012, "left"),
        ("wm_meanflow_sf_ctxnoise", 1): (326, -0.003, "left"),
    }

    for panel_idx, game in enumerate(GAMES):
        ax = fig.add_subplot(gs[0, panel_idx + 1])
        anc = anchors_boxing if game == "Boxing" else anchors_breakout
        for exp, nfe, lbl, color, marker in scatter_specs:
            r = res_map[(game, exp, nfe)]
            x = r["train/sec_per_1k_updates_mean"]
            y = r["rollout/lpips_mean300_mean"]
            fvd = r["rollout/fvd_16_mean"]
            msize = 130 if marker == "*" else 76
            ax.scatter(
                x, y, s=msize, color=color, marker=marker,
                edgecolor="#0f172a", linewidth=0.8, zorder=5,
                label=lbl if panel_idx == 0 else None
            )
            tx, ty, ha = anc[(exp, nfe)]
            short = lbl.replace(" (1-step)", "").replace(" (3-step)", " 3s").replace(" (2-step)", " 2s")
            ax.annotate(
                f"{short} (FVD {fvd:.1f})",
                xy=(x, y), xytext=(tx, ty), textcoords="data",
                fontsize=6.7, color="#1e293b", ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=2, shrinkB=4),
                zorder=4
            )

        # Draw subtle arrows from Base MeanFlow -> Ctx Noise, Self Forcing, Hybrid
        x_mf = res_map[(game, "wm_meanflow", 1)]["train/sec_per_1k_updates_mean"]
        y_mf = res_map[(game, "wm_meanflow", 1)]["rollout/lpips_mean300_mean"]
        for target_exp, col in [
            ("wm_meanflow_ctxnoise", "#7c3aed"),
            ("wm_meanflow_selfforcing", "#059669"),
            ("wm_meanflow_sf_ctxnoise", "#c026d3"),
        ]:
            xt = res_map[(game, target_exp, 1)]["train/sec_per_1k_updates_mean"]
            yt = res_map[(game, target_exp, 1)]["rollout/lpips_mean300_mean"]
            ax.annotate(
                "", xy=(xt, yt), xytext=(x_mf, y_mf),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, ls="--", alpha=0.65, shrinkA=5, shrinkB=5),
                zorder=3
            )

        ax.set_xlabel("Training Time per 1k Updates (s)")
        ax.set_ylabel("300-Step Rollout LPIPS (L300) $\\downarrow$")
        ax.set_xlim(118, 505)
        if game == "Boxing":
            ax.set_ylim(0.080, 0.214)
            ax.set_title("(b) Boxing: Cost vs. Rollout L300", fontweight="bold", loc="left", pad=6)
        else:
            ax.set_ylim(-0.010, 0.102)
            ax.set_title("(c) Breakout: Cost vs. Rollout L300", fontweight="bold", loc="left", pad=6)

    fig.suptitle(
        "Training Cost vs. Long-Horizon Rollout Quality (100k Updates): Hybrid, Self Forcing & Context Noise",
        fontsize=11.8, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(left=0.085, right=0.988, top=0.87, bottom=0.12, wspace=0.28)
    fig.savefig(OUT_DIR / "fig4_cost_vs_quality.png", dpi=260)
    fig.savefig(OUT_DIR / "fig4_cost_vs_quality.pdf")
    plt.close(fig)


def plot_nfe_scaling() -> None:
    """fig5_nfe_scaling.{pdf,png}: NFE scaling (1..4) for FVD-16 & Next-frame PSNR."""
    results = json.loads((ROOT / "results" / "final" / "metrics" / "results.json").read_text(encoding="utf-8"))
    by_gm = {}
    for r in results:
        by_gm.setdefault((r["game"], r["method"]), []).append(r)

    styles = [
        ("wm_edm", "EDM (DIAMOND)", "#1d4ed8", "o"),
        ("wm_edm_distill", "Distilled EDM (1-step)", "#0284c7", "*"),
        ("wm_fm", "Flow Matching", "#ea580c", "s"),
        ("wm_shortcut", "Shortcut (fixed)", "#10b981", "^"),
        ("wm_meanflow", "MeanFlow", "#d97706", "D"),
        ("wm_meanflow_ctxnoise", "MeanFlow + Ctx Noise", "#7c3aed", "X"),
        ("wm_meanflow_selfforcing", "MeanFlow + Self Forcing", "#059669", "P"),
        ("wm_meanflow_sf_ctxnoise", "MeanFlow + Hybrid (SF + CtxNoise)", "#c026d3", "H"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4), sharex=True)
    for col, game in enumerate(GAMES):
        ax_fvd = axes[0, col]
        ax_psnr = axes[1, col]
        for method, lbl, color, marker in styles:
            rows = sorted(by_gm.get((game, method), []), key=lambda r: r["nfe"])
            if not rows:
                continue
            nfes = [r["nfe"] for r in rows]
            fvds = [r["rollout/fvd_16_mean"] for r in rows]
            psnrs = [r["next_frame/psnr_mean"] for r in rows]
            ms = 10 if marker == "*" else 6.5
            ax_fvd.plot(nfes, fvds, label=lbl, color=color, marker=marker, markersize=ms, linewidth=1.8)
            ax_psnr.plot(nfes, psnrs, label=lbl, color=color, marker=marker, markersize=ms, linewidth=1.8)

        ax_fvd.set_title(game, fontweight="bold", loc="left", pad=6)
        ax_psnr.set_xticks([1, 2, 3, 4])
        ax_psnr.set_xlabel("Sampling Steps (NFE)")

    axes[0, 0].set_ylabel("FVD-16 $\\downarrow$")
    axes[1, 0].set_ylabel("Next-Frame PSNR (dB) $\\uparrow$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.01)
    )
    fig.suptitle("Sampling-Step (NFE) Scaling Across Objectives & Hybrid Variants (100k Updates)", fontsize=11.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(OUT_DIR / "fig5_nfe_scaling.png", dpi=260)
    fig.savefig(OUT_DIR / "fig5_nfe_scaling.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_pub_style()
    curves = load_eval_curves()
    plot_rollout_curves(curves)
    plot_cost_vs_quality()
    plot_nfe_scaling()
    print(f"Saved quantitative figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
