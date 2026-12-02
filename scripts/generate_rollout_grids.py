#!/usr/bin/env python3
"""
Generate Figure 2: Multi-trajectory Qualitative Rollout Grids (t = 1, 5, 10, 25, 50, 100, 300)
for Boxing and Breakout comparing Ground Truth, EDM (3-step), EDM (1-step),
Distilled EDM (1-step), MeanFlow (1-step), MeanFlow + Context Noise (1-step),
MeanFlow + Self Forcing (1-step), and MeanFlow + Hybrid (SF + CtxNoise, 1-step).

Usage:
  CUDA_VISIBLE_DEVICES=0 ./m_flow/bin/python scripts/generate_rollout_grids.py --game Boxing --traj-ids 5 59
  CUDA_VISIBLE_DEVICES=1 ./m_flow/bin/python scripts/generate_rollout_grids.py --game Breakout --traj-ids 0 17
"""

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import Dataset
from eval_wm import load_world_model
from models.diffusion import sampler_config_with_steps
from wm_metrics import rollout, sample_segments

OmegaConf.register_new_resolver("eval", eval, replace=True)

TIMESTEPS = [1, 5, 10, 25, 50, 100, 300]

MODELS: List[Tuple[str, str, int]] = [
    ("wm_edm", "EDM (3-step)", 3),
    ("wm_edm", "EDM (1-step)", 1),
    ("wm_edm_distill", "Distilled EDM (1-step)", 1),
    ("wm_meanflow", "MeanFlow (1-step)", 1),
    ("wm_meanflow_ctxnoise", "MeanFlow + Ctx Noise (1-step)", 1),
    ("wm_meanflow_selfforcing", "MeanFlow + Self Forcing (1-step)", 1),
    ("wm_meanflow_sf_ctxnoise", "MeanFlow + Hybrid\n(SF + CtxNoise, 1-step)", 1),
]


def to_uint8_img(t: torch.Tensor) -> np.ndarray:
    """Convert (C, H, W) tensor in [-1, 1] to (H, W, C) uint8."""
    return t.add(1.0).div(2.0).mul(255.0).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()


def generate_for_game(game: str, traj_ids: List[int], seed: int = 0) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    data_dir = ROOT / "data" / game / "test"
    ds = Dataset(data_dir, "test_dataset", cache_in_ram=True)
    ds.load_from_default_path()

    horizon = 300
    n_ctx = 4
    # Match eval_wm.py exact segment sampling (seed + 1 with num_rollouts=64)
    batch = sample_segments(ds, 64, n_ctx + horizon, seed=seed + 1)

    idx_t = torch.tensor(traj_ids, dtype=torch.long)
    obs = batch.obs[idx_t].to(device)      # (M, 304, 3, 64, 64)
    act = batch.act[idx_t].to(device)      # (M, 304)
    gt = obs[:, n_ctx : n_ctx + horizon]   # (M, 300, 3, 64, 64)

    rows_data: List[Tuple[str, torch.Tensor]] = [("Ground Truth", gt.cpu())]

    for exp_name, display_name, nfe in MODELS:
        run_dir = ROOT / "runs" / exp_name / game / "seed1"
        _, denoiser, sampler_cfg, _, _ = load_world_model(run_dir, -1, "ema", device)
        cfg_nfe = sampler_config_with_steps(sampler_cfg, nfe)
        # Generate one trajectory at a time with matched per-index seed (seed + idx)
        preds = []
        for k, traj_idx in enumerate(traj_ids):
            # Use common random noise across methods for fair frame-by-frame visual comparison
            gen_k = rollout(
                denoiser, cfg_nfe,
                obs[k : k + 1, :n_ctx],
                act[k : k + 1],
                horizon=horizon,
                seed=seed + traj_idx,
            )
            preds.append(gen_k.cpu())
        rows_data.append((display_name, torch.cat(preds, dim=0)))
        del denoiser
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Plot multi-trajectory grid: each trajectory is a stacked block of 7 rows x 7 timesteps
    num_trajs = len(traj_ids)
    num_methods = len(rows_data)
    num_cols = len(TIMESTEPS)

    # Extra blank spacer row between trajectories when num_trajs > 1
    total_rows = num_trajs * num_methods + (num_trajs - 1)
    fig_w = 11.8
    fig_h = 1.15 * num_trajs * num_methods * 0.76 + (0.6 if num_trajs > 1 else 0.3)

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#ffffff")

    height_ratios = []
    for t_idx in range(num_trajs):
        height_ratios.extend([1.0] * num_methods)
        if t_idx < num_trajs - 1:
            height_ratios.append(0.32)

    gs = fig.add_gridspec(
        total_rows, num_cols,
        height_ratios=height_ratios,
        hspace=0.08, wspace=0.06,
        left=0.22, right=0.985, top=0.935, bottom=0.02
    )

    for traj_pos, traj_idx in enumerate(traj_ids):
        row_offset = traj_pos * (num_methods + 1)
        for m_idx, (m_label, frames_tensor) in enumerate(rows_data):
            r = row_offset + m_idx
            for c_idx, t_step in enumerate(TIMESTEPS):
                ax = fig.add_subplot(gs[r, c_idx])
                img = to_uint8_img(frames_tensor[traj_pos, t_step - 1])
                ax.imshow(img, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#1e293b" if m_idx == 0 else "#cbd5e1")
                    spine.set_linewidth(1.1 if m_idx == 0 else 0.6)

                if traj_pos == 0 and m_idx == 0:
                    ax.set_title(f"$t = {t_step}$", fontsize=9.5, fontweight="bold", color="#0f172a", pad=5)
                if traj_pos > 0 and m_idx == 0:
                    ax.set_title(f"$t = {t_step}$", fontsize=8.8, fontweight="bold", color="#334155", pad=3)

                if c_idx == 0:
                    ax.set_ylabel(
                        m_label,
                        rotation=0, ha="right", va="center",
                        fontsize=8.6,
                        fontweight="bold" if ("Ground Truth" in m_label or "MeanFlow" in m_label) else "normal",
                        color="#0f172a" if m_idx == 0 else "#1e293b",
                        labelpad=8
                    )

        # Trajectory block banner on far left
        top_ax = fig.add_subplot(gs[row_offset, 0])
        top_ax.axis("off")
        pos = top_ax.get_position()
        y_top = pos.y1
        bot_ax = fig.add_subplot(gs[row_offset + num_methods - 1, 0])
        bot_ax.axis("off")
        y_bot = bot_ax.get_position().y0
        fig.text(
            0.015, 0.5 * (y_top + y_bot),
            f"Traj #{traj_idx}",
            rotation=90, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.8)
        )

    fig.suptitle(
        f"{game}: Qualitative 300-Step Autoregressive Rollouts Across Test Trajectories",
        fontsize=11.5, fontweight="bold", color="#0f172a", y=0.975
    )

    out_dir = ROOT / "results" / "final" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fig2_rollouts_{game.lower()}"
    fig.savefig(out_dir / f"{stem}.png", dpi=240)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {out_dir / f'{stem}.png'} and .pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=str, required=True, choices=["Boxing", "Breakout"])
    parser.add_argument("--traj-ids", type=int, nargs="+", default=[0, 17])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate_for_game(args.game, args.traj_ids, seed=args.seed)


if __name__ == "__main__":
    main()
