#!/usr/bin/env python3
"""
Generate Figure 1: Pixel-Space Action-Conditioned MeanFlow Architecture Diagram.
Outputs ./results/final/figures/fig1_architecture.pdf and .png.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, x, y, w, h, title, subtitle="", fc="#ffffff", ec="#334155", lw=1.2,
            title_color="#0f172a", sub_color="#475569", title_fs=8.8, sub_fs=7.4,
            bold=True, radius=0.012, zorder=3, linestyle="-"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx, y + h * 0.65, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold" if bold else "normal",
            color=title_color, zorder=zorder + 1, family="DejaVu Sans"
        )
        ax.text(
            cx, y + h * 0.28, subtitle, ha="center", va="center",
            fontsize=sub_fs, color=sub_color, zorder=zorder + 1, family="DejaVu Sans"
        )
    else:
        ax.text(
            cx, y + h / 2.0, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold" if bold else "normal",
            color=title_color, zorder=zorder + 1, family="DejaVu Sans"
        )
    return patch


def add_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.3, style="-|>", ms=11,
              rad=0.0, ls="-", zorder=4):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=conn, zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def main():
    out_dir = Path("results/final/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.6, 6.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Palette
    c_panel_bg = "#f8fafc"
    c_panel_ec = "#cbd5e1"
    c_blue_fc = "#eff6ff"
    c_blue_ec = "#2563eb"
    c_amber_fc = "#fffbeb"
    c_amber_ec = "#d97706"
    c_green_fc = "#ecfdf5"
    c_green_ec = "#059669"
    c_purple_fc = "#f5f3ff"
    c_purple_ec = "#7c3aed"
    c_slate_fc = "#f1f5f9"
    c_slate_ec = "#475569"

    # =========================================================================
    # Top-level Panel Containers
    # =========================================================================
    p_left = FancyBboxPatch(
        (0.010, 0.035), 0.620, 0.910,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor=c_panel_bg, edgecolor=c_panel_ec, linewidth=1.2, zorder=1
    )
    ax.add_patch(p_left)
    ax.text(
        0.024, 0.918, "(a) Pixel-Space Action-Conditioned U-Net Backbone (No Encoder/Decoder, No Cross-Attention)",
        ha="left", va="center", fontsize=10.0, fontweight="bold", color="#0f172a", zorder=2
    )

    p_train = FancyBboxPatch(
        (0.644, 0.430), 0.346, 0.515,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#fffdf7", edgecolor="#fde68a", linewidth=1.3, zorder=1
    )
    ax.add_patch(p_train)
    ax.text(
        0.658, 0.918, "(b) MeanFlow Training Objective (JVP Identity)",
        ha="left", va="center", fontsize=9.8, fontweight="bold", color="#92400e", zorder=2
    )

    p_infer = FancyBboxPatch(
        (0.644, 0.035), 0.346, 0.368,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#f4fbf7", edgecolor="#a7f3d0", linewidth=1.3, zorder=1
    )
    ax.add_patch(p_infer)
    ax.text(
        0.658, 0.377, "(c) 1-Step Autoregressive Inference (NFE = 1)",
        ha="left", va="center", fontsize=9.8, fontweight="bold", color="#065f46", zorder=2
    )

    # =========================================================================
    # Panel (a) Left Column: Pixel-Space Frame History + Noisy State
    # =========================================================================
    add_box(
        ax, 0.034, 0.665, 0.172, 0.195,
        "Frame History (K = 4)",
        "$x_{i-4:i-1} \\in \\mathbb{R}^{4 \\times 3 \\times 64 \\times 64}$\nRescaled by $1/\\sigma_{\\mathrm{data}}$\n(Optional: Ctx Noise / Self-Forcing)",
        fc=c_blue_fc, ec=c_blue_ec, lw=1.2, title_fs=8.5, sub_fs=7.0
    )

    add_box(
        ax, 0.034, 0.525, 0.172, 0.110,
        "Noisy State $z_t$",
        "$z_t \\in \\mathbb{R}^{3 \\times 64 \\times 64}$\nPixel-space state",
        fc=c_blue_fc, ec=c_blue_ec, lw=1.2, title_fs=8.5, sub_fs=7.1
    )

    add_box(
        ax, 0.034, 0.390, 0.172, 0.105,
        "Channel Concat + Conv3×3",
        "Concat $[\\tilde{x}_{i-4:i-1}, z_t]$\n$15 \\rightarrow 64$ ch @ $64{\\times}64$",
        fc="#e0e7ff", ec="#4338ca", lw=1.2, title_fs=8.3, sub_fs=7.0
    )

    # Route Frame History cleanly down left gutter x=0.021 into Channel Concat
    add_arrow(ax, 0.034, 0.762, 0.021, 0.762, color=c_blue_ec, lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.021, 0.762, 0.021, 0.442, color=c_blue_ec, lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.021, 0.442, 0.034, 0.442, color=c_blue_ec, lw=1.2, ms=9)
    # Noisy State -> Channel Concat
    add_arrow(ax, 0.120, 0.525, 0.120, 0.495, color=c_blue_ec, lw=1.2, ms=9)

    # =========================================================================
    # Panel (a) Bottom Left: AdaGN Conditioning Vector
    # =========================================================================
    add_box(
        ax, 0.034, 0.255, 0.081, 0.095,
        "Fourier($t$)",
        "256-d",
        fc=c_purple_fc, ec=c_purple_ec, lw=1.1, title_fs=8.1, sub_fs=7.0
    )
    add_box(
        ax, 0.125, 0.255, 0.081, 0.095,
        "Fourier($h$)",
        "$h = t - r$, 256-d",
        fc=c_purple_fc, ec=c_purple_ec, lw=1.1, title_fs=8.1, sub_fs=7.0
    )
    add_box(
        ax, 0.034, 0.145, 0.172, 0.092,
        "Flattened Action Emb ($a_{i-4:i-1}$)",
        "Lookup($|\\mathcal{A}|, 64$) $\\times 4 \\rightarrow$ 256-d",
        fc=c_purple_fc, ec=c_purple_ec, lw=1.1, title_fs=8.0, sub_fs=7.0
    )
    add_box(
        ax, 0.034, 0.052, 0.172, 0.072,
        "Sum + MLP (cond_proj)",
        "$256 \\rightarrow \\mathrm{SiLU} \\rightarrow 256$ (cond $c$)",
        fc="#ede9fe", ec="#6d28d9", lw=1.2, title_fs=8.1, sub_fs=6.9
    )

    # Clean non-overlapping routes from Fourier(t), Fourier(h), Action Emb -> Sum + MLP
    add_arrow(ax, 0.034, 0.302, 0.021, 0.302, color=c_purple_ec, lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.021, 0.302, 0.021, 0.088, color=c_purple_ec, lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.021, 0.088, 0.034, 0.088, color=c_purple_ec, lw=1.1, ms=8)

    add_arrow(ax, 0.206, 0.302, 0.217, 0.302, color=c_purple_ec, lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.217, 0.302, 0.217, 0.088, color=c_purple_ec, lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.217, 0.088, 0.206, 0.088, color=c_purple_ec, lw=1.1, ms=8)

    add_arrow(ax, 0.120, 0.145, 0.120, 0.124, color=c_purple_ec, lw=1.1, ms=8)

    # =========================================================================
    # Panel (a) Center: Pixel-Space U-Net with AdaGN ResBlocks
    # =========================================================================
    unet_bg = FancyBboxPatch(
        (0.236, 0.185), 0.376, 0.685,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#ffffff", edgecolor="#64748b", linewidth=1.2, linestyle="--", zorder=2
    )
    ax.add_patch(unet_bg)
    ax.text(
        0.424, 0.848, "Pixel-Space U-Net ($u_\\theta$)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a", zorder=3
    )
    ax.text(
        0.424, 0.818, "4 scales, ch = [64, 64, 64, 64], depths = [2, 2, 2, 2]",
        ha="center", va="center", fontsize=7.3, color="#475569", zorder=3
    )

    down_specs = [
        (0.252, 0.695, "Down 1 (64×64)", "2× ResBlock + AdaGN"),
        (0.252, 0.575, "Down 2 (32×32)", "2× ResBlock + AdaGN"),
        (0.252, 0.455, "Down 3 (16×16)", "2× ResBlock + AdaGN"),
        (0.252, 0.335, "Down 4 (8×8)", "2× ResBlock + AdaGN"),
    ]
    for x, y, t, s in down_specs:
        add_box(ax, x, y, 0.155, 0.085, t, s, fc=c_slate_fc, ec=c_slate_ec, lw=1.0, title_fs=7.9, sub_fs=6.8)

    up_specs = [
        (0.442, 0.695, "Up 1 (64×64)", "2× ResBlock + AdaGN"),
        (0.442, 0.575, "Up 2 (32×32)", "2× ResBlock + AdaGN"),
        (0.442, 0.455, "Up 3 (16×16)", "2× ResBlock + AdaGN"),
        (0.442, 0.335, "Up 4 (8×8)", "2× ResBlock + AdaGN"),
    ]
    for x, y, t, s in up_specs:
        add_box(ax, x, y, 0.155, 0.085, t, s, fc=c_slate_fc, ec=c_slate_ec, lw=1.0, title_fs=7.9, sub_fs=6.8)

    add_box(
        ax, 0.318, 0.210, 0.212, 0.088,
        "Bottleneck (8×8)",
        "2× ResBlock (AdaGN + Self-Attn)",
        fc="#fef3c7", ec="#d97706", lw=1.1, title_fs=8.1, sub_fs=6.8
    )

    for y_top, y_bot in [(0.695, 0.660), (0.575, 0.540), (0.455, 0.420)]:
        add_arrow(ax, 0.329, y_top, 0.329, y_bot, color="#475569", lw=1.2, ms=9)
    add_arrow(ax, 0.329, 0.335, 0.368, 0.298, color="#475569", lw=1.2, ms=9)

    add_arrow(ax, 0.480, 0.298, 0.520, 0.335, color="#475569", lw=1.2, ms=9)
    for y_bot, y_top in [(0.420, 0.455), (0.540, 0.575), (0.660, 0.695)]:
        add_arrow(ax, 0.520, y_bot, 0.520, y_top, color="#475569", lw=1.2, ms=9)

    for y_mid in [0.737, 0.617, 0.497, 0.377]:
        add_arrow(ax, 0.407, y_mid, 0.442, y_mid, color="#94a3b8", lw=1.0, ls="--", ms=8)

    # Conv_in -> Down 1
    add_arrow(ax, 0.206, 0.442, 0.225, 0.442, color="#4338ca", lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.225, 0.442, 0.225, 0.737, color="#4338ca", lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.225, 0.737, 0.252, 0.737, color="#4338ca", lw=1.2, ms=10)

    # cond_proj -> AdaGN injection bar (positioned cleanly left of U-Net arrow)
    add_arrow(ax, 0.206, 0.088, 0.424, 0.088, color=c_purple_ec, lw=1.3, style="-", ms=0)
    add_arrow(ax, 0.424, 0.088, 0.424, 0.185, color=c_purple_ec, lw=1.3, ms=10)
    ax.text(
        0.322, 0.114, "AdaGN scale & shift injected at every ResBlock",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6d28d9",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=c_panel_bg, edgecolor="none"), zorder=5
    )

    # Output head
    add_box(
        ax, 0.454, 0.055, 0.158, 0.095,
        "Output Head",
        "GroupNorm + SiLU + Conv3×3\n$u_\\theta(z_t, t, h, c) \\in \\mathbb{R}^{3 \\times 64 \\times 64}$",
        fc="#dbeafe", ec="#1d4ed8", lw=1.2, title_fs=8.4, sub_fs=7.0
    )
    add_arrow(ax, 0.597, 0.737, 0.620, 0.737, color="#1d4ed8", lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.620, 0.737, 0.620, 0.102, color="#1d4ed8", lw=1.2, style="-", ms=0)
    add_arrow(ax, 0.620, 0.102, 0.612, 0.102, color="#1d4ed8", lw=1.2, ms=10)

    # =========================================================================
    # Panel (b): MeanFlow Training Objective
    # =========================================================================
    add_box(
        ax, 0.660, 0.778, 0.314, 0.110,
        "1. Linear Noise Interpolation",
        "Sample $(t, r)$ logit-normal ($t \\geq r$, $h = t - r$), $\\varepsilon \\sim \\mathcal{N}(0, I)$\n$z_t = (1 - t)x + t\\varepsilon$,   instantaneous $v = \\varepsilon - x$",
        fc=c_amber_fc, ec=c_amber_ec, lw=1.1, title_fs=8.5, sub_fs=7.1
    )
    add_box(
        ax, 0.660, 0.628, 0.314, 0.115,
        "2. MeanFlow Identity via Exact JVP",
        "$\\frac{\\mathrm{d}u}{\\mathrm{d}t} = \\mathrm{JVP}(u_\\theta; (z_t, t, h), (v, 1, 1))$  (via torch.func.jvp)\n$u_{\\mathrm{tgt}} = v - h \\cdot \\mathrm{sg}\\!\\left(\\frac{\\mathrm{d}u}{\\mathrm{d}t}\\right)$   (reduces to $v$ when $h = 0$)",
        fc=c_amber_fc, ec=c_amber_ec, lw=1.1, title_fs=8.5, sub_fs=7.1
    )
    add_box(
        ax, 0.660, 0.453, 0.314, 0.138,
        "3. Adaptive Loss & Rollout Robustness",
        "$\\mathcal{L} = \\|u_\\theta(z_t, t, h, c) - u_{\\mathrm{tgt}}\\|_2^2 / (\\|\\cdot\\|_2^2 + c)^p$\nCtx Noise: $\\tilde{x}_{\\mathrm{ctx}} = x_{\\mathrm{ctx}} + \\sigma_{\\mathrm{ctx}}\\eta$  |  Self Forcing: 4-step 1-NFE ctx",
        fc="#fef3c7", ec="#b45309", lw=1.1, title_fs=8.4, sub_fs=6.9
    )

    add_arrow(ax, 0.817, 0.778, 0.817, 0.743, color="#b45309", lw=1.2, ms=9)
    add_arrow(ax, 0.817, 0.628, 0.817, 0.591, color="#b45309", lw=1.2, ms=9)

    # =========================================================================
    # Panel (c): One-Step Autoregressive Inference
    # =========================================================================
    add_box(
        ax, 0.660, 0.252, 0.314, 0.095,
        "1. Sample Initial Noise & Set $t = 1, h = 1$",
        "Draw $\\varepsilon \\sim \\mathcal{N}(0, I)$, condition $c$ on $x_{i-4:i-1}, a_{i-4:i-1}$",
        fc=c_green_fc, ec=c_green_ec, lw=1.1, title_fs=8.4, sub_fs=7.1
    )
    add_box(
        ax, 0.660, 0.142, 0.314, 0.085,
        "2. Single U-Net Evaluation (NFE = 1)",
        "$\\hat{x}_i = \\mathrm{quantize}\\!\\left(\\varepsilon - u_\\theta(\\varepsilon, 1, 1, c)\\right)$",
        fc="#d1fae5", ec="#047857", lw=1.3, title_fs=8.6, sub_fs=7.8
    )
    add_box(
        ax, 0.660, 0.052, 0.314, 0.068,
        "3. Autoregressive Rollout Shift",
        "Append $\\hat{x}_i$, next action $a_i$ $\\rightarrow$ predict $\\hat{x}_{i+1}$",
        fc=c_green_fc, ec=c_green_ec, lw=1.1, title_fs=8.3, sub_fs=7.0
    )

    add_arrow(ax, 0.817, 0.252, 0.817, 0.227, color="#047857", lw=1.2, ms=9)
    add_arrow(ax, 0.817, 0.142, 0.817, 0.120, color="#047857", lw=1.2, ms=9)
    add_arrow(ax, 0.974, 0.086, 0.982, 0.086, color="#047857", lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.982, 0.086, 0.982, 0.300, color="#047857", lw=1.1, style="-", ms=0)
    add_arrow(ax, 0.982, 0.300, 0.974, 0.300, color="#047857", lw=1.1, ms=9)

    fig.tight_layout(pad=0.25)
    fig.savefig(out_dir / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture.pdf'} and .png")


if __name__ == "__main__":
    main()
