"""Unit tests for 3-step EDM -> 1-step trajectory distillation."""

from pathlib import Path
import sys

import hydra
from hydra.utils import instantiate
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from models.diffusion import DiffusionSamplerConfig, make_denoiser, make_sampler


def _build_edm(device: torch.device):
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base="1.1"):
        cfg = hydra.compose(
            config_name="trainer",
            overrides=["+experiment=wm_edm", "static_dataset.path=data/Boxing", "env.train.id=BoxingNoFrameskip-v4"],
        )
    d_cfg = instantiate(cfg.agent.denoiser)
    d_cfg.inner_model.num_actions = 18
    denoiser = make_denoiser(d_cfg).to(device)
    return denoiser


def test_diffusion_sampler_shared_noise_matches_seeded():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = _build_edm(device).eval()
    sampler = make_sampler(teacher, DiffusionSamplerConfig(num_steps_denoising=3))

    b, n, c, h, w = 2, 4, 3, 64, 64
    prev_obs = torch.rand(b, n, c, h, w, device=device) * 2 - 1
    prev_act = torch.randint(0, 18, (b, n), device=device)

    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed(123)
    x_init = torch.randn(b, c, h, w, device=device)
    out_explicit, _ = sampler.sample(prev_obs, prev_act, noise=x_init)

    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed(123)
    out_seeded, _ = sampler.sample(prev_obs, prev_act)

    assert torch.allclose(out_explicit, out_seeded, atol=1e-6), "Shared noise path must match seeded DiffusionSampler.sample"


def test_distillation_loss_decreases_toward_teacher():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = _build_edm(device).eval().requires_grad_(False)
    student = _build_edm(device).train()
    teacher_sampler = make_sampler(teacher, DiffusionSamplerConfig(num_steps_denoising=3))

    b, n, c, h, w = 4, 4, 3, 64, 64
    obs_seq = torch.rand(b, n, c, h, w, device=device) * 2 - 1
    obs_flat = obs_seq.reshape(b, n * c, h, w)
    act = torch.randint(0, 18, (b, n), device=device)
    x_init = torch.randn(b, c, h, w, device=device)

    with torch.no_grad():
        teacher_x0, _ = teacher_sampler.sample(obs_seq, act, noise=x_init)

    sigma = torch.full((b,), 5.0, device=device)
    cs = student.compute_conditioners(sigma)
    target_model_output = (teacher_x0 - cs.c_skip * x_init) / cs.c_out
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)

    losses = []
    for _ in range(5):
        opt.zero_grad()
        model_output = student.compute_model_output(x_init, obs_flat, act, cs, None)
        loss = F.mse_loss(model_output, target_model_output)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Expected distillation loss to decrease, got {losses}"


if __name__ == "__main__":
    test_diffusion_sampler_shared_noise_matches_seeded()
    test_distillation_loss_decreases_toward_teacher()
    print("All EDM distillation unit tests passed!")
