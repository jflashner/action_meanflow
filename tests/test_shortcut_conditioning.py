"""Unit tests for Shortcut model step-size (d / h) conditioning."""

from pathlib import Path
import sys

import hydra
from hydra.utils import instantiate
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data import Batch
from models.diffusion import make_denoiser, make_sampler, sampler_config_with_steps


def _build_denoiser(experiment: str, device: torch.device):
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base="1.1"):
        cfg = hydra.compose(
            config_name="trainer",
            overrides=[f"+experiment={experiment}", "static_dataset.path=data/Boxing", "env.train.id=BoxingNoFrameskip-v4"],
        )
    d_cfg = instantiate(cfg.agent.denoiser)
    d_cfg.inner_model.num_actions = 18
    denoiser = make_denoiser(d_cfg).to(device)
    sampler_cfg = instantiate(cfg.world_model_env.diffusion_sampler)
    return denoiser, sampler_cfg


def test_shortcut_step_size_embedding_separation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser, _ = _build_denoiser("wm_shortcut", device)
    assert denoiser.cfg.inner_model.num_extra_conds == 1
    assert len(denoiser.inner_model.extra_embs) == 1

    steps = [1.0, 0.5, 0.25, 0.125, 1 / 16, 1 / 32, 1 / 64, 1 / 128]
    embs = []
    with torch.no_grad():
        for h_val in steps:
            h_cond = denoiser._format_interval(torch.tensor([h_val], device=device))
            embs.append(denoiser.inner_model.extra_embs[0](h_cond)[0])

    # Every adjacent octave in {1, 1/2, ..., 1/128} must be well separated (previously cos_sim > 0.99 for small h).
    for i in range(len(steps) - 1):
        cos = F.cosine_similarity(embs[i], embs[i + 1], dim=0).item()
        assert cos < 0.5, f"Step sizes {steps[i]} and {steps[i + 1]} collapsed in embedding space (cos={cos:.4f})"


def test_shortcut_output_depends_on_step_size():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser, sampler_cfg = _build_denoiser("wm_shortcut", device)

    # Run a couple of optimizer steps so zero-initialized output/residual convs become non-zero.
    denoiser.train()
    opt = torch.optim.AdamW(denoiser.parameters(), lr=1e-3)
    batch = Batch(
        obs=torch.rand(8, 6, 3, 64, 64, device=device) * 2 - 1,
        act=torch.randint(0, 18, (8, 6), device=device),
        rew=torch.zeros(8, 6, device=device),
        end=torch.zeros(8, 6, dtype=torch.long, device=device),
        trunc=torch.zeros(8, 6, dtype=torch.long, device=device),
        mask_padding=torch.ones(8, 6, dtype=torch.bool, device=device),
        info=[{} for _ in range(8)],
        segment_ids=[],
    )
    for _ in range(3):
        opt.zero_grad()
        loss, _ = denoiser(batch)
        loss.backward()
        opt.step()

    denoiser.eval()
    b = 4
    z = torch.randn(b, 3, 64, 64, device=device)
    t = torch.full((b,), 0.75, device=device)
    obs = torch.rand(b, 12, 64, 64, device=device) * 2 - 1
    act = torch.randint(0, 18, (b, 4), device=device)

    step_sizes = [1.0, 0.5, 0.25, 0.125, 1 / 128]
    with torch.no_grad():
        preds = [denoiser.predict_u(z, t, torch.full((b,), d, device=device), obs, act) for d in step_sizes]

    for i in range(len(step_sizes)):
        for j in range(i + 1, len(step_sizes)):
            diff = (preds[i] - preds[j]).abs().max().item()
            assert diff > 1e-4, f"Outputs identical for d={step_sizes[i]} and d={step_sizes[j]} (max diff={diff})"

    # Also verify FlowSampler produces distinct trajectories across NFE=1, 2, 4 with identical noise.
    prev_obs = obs.view(b, 4, 3, 64, 64)
    trajs = {}
    for nfe in (1, 2, 4):
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed(42)
        sampler = make_sampler(denoiser, sampler_config_with_steps(sampler_cfg, nfe))
        _, traj = sampler.sample(prev_obs, act)
        trajs[nfe] = traj[-1]

    for a, b_nfe in ((1, 2), (2, 4), (1, 4)):
        diff = (trajs[a] - trajs[b_nfe]).abs().max().item()
        assert diff > 1e-4, f"Sampler outputs identical for NFE={a} and NFE={b_nfe} (max diff={diff})"


def test_meanflow_and_fm_interval_unchanged():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for exp in ("wm_meanflow", "wm_fm"):
        denoiser, _ = _build_denoiser(exp, device)
        h = torch.tensor([0.0, 0.25, 1.0], device=device)
        assert torch.equal(denoiser._format_interval(h), h)


if __name__ == "__main__":
    test_shortcut_step_size_embedding_separation()
    test_shortcut_output_depends_on_step_size()
    test_meanflow_and_fm_interval_unchanged()
    print("All Shortcut step-size conditioning unit tests passed!")
