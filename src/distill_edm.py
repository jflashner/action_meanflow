"""
Trajectory distillation of a 3-step EDM world-model teacher into a 1-step EDM student
on the exact same static dataset and U-Net backbone.

Usage:
    python src/distill_edm.py +experiment=wm_edm_distill \
        env.train.id=BoxingNoFrameskip-v4 \
        static_dataset.path=data/Boxing \
        distill.teacher_run_dir=runs/wm_edm/Boxing/seed1 \
        hydra.run.dir=runs/wm_edm_distill/Boxing/seed1 \
        common.seed=1
"""

import copy
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Tuple, Union

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import trange
import wandb

from data import Batch, BatchSampler, collate_segments_to_batch, Dataset
from models.diffusion import Denoiser, DenoiserConfig, DiffusionSampler, make_denoiser, make_sampler
from models.diffusion.base import masked_mean, quantize
from trainer import update_ema
from utils import (
    configure_opt,
    count_parameters,
    extract_state_dict,
    get_lr_sched,
    get_path_agent_ckpt,
    keep_agent_copies_every,
    Logs,
    save_info_for_import_script,
    save_with_backup,
    set_seed,
    skip_if_run_is_over,
    StateDictMixin,
    try_until_no_except,
    wandb_log,
)
from wm_metrics import next_frame_metrics, sample_segments


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _resolve_path(path_str: str, root_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root_dir / p).resolve()


def load_edm_teacher(
    teacher_run_dir: Path,
    epoch: int,
    weights: str,
    num_steps: int,
    device: torch.device,
) -> Tuple[DenoiserConfig, torch.nn.Module, DiffusionSampler, int]:
    """Load frozen EDM teacher denoiser and its multi-step Euler sampler."""
    teacher_cfg = OmegaConf.load(teacher_run_dir / "config" / "trainer.yaml")
    ckpt_path = get_path_agent_ckpt(teacher_run_dir / "checkpoints", epoch)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    prefix = "ema_denoiser" if weights == "ema" and any(k.startswith("ema_denoiser.") for k in sd) else "denoiser"
    if prefix != "ema_denoiser" and weights == "ema":
        print(f"No EMA weights in {ckpt_path}, falling back to raw denoiser weights.")
    denoiser_sd = extract_state_dict(sd, prefix)

    teacher_denoiser_cfg = instantiate(teacher_cfg.agent.denoiser)
    assert isinstance(
        teacher_denoiser_cfg, DenoiserConfig
    ), f"Expected EDM DenoiserConfig teacher, got {type(teacher_denoiser_cfg)}"
    num_actions = denoiser_sd["inner_model.act_emb.0.weight"].size(0)
    teacher_denoiser_cfg.inner_model.num_actions = num_actions

    teacher_denoiser = make_denoiser(teacher_denoiser_cfg).to(device).eval().requires_grad_(False)
    teacher_denoiser.load_state_dict(denoiser_sd)

    teacher_sampler_cfg = replace(
        instantiate(teacher_cfg.world_model_env.diffusion_sampler),
        num_steps_denoising=num_steps,
    )
    teacher_sampler = make_sampler(teacher_denoiser, teacher_sampler_cfg)
    return teacher_denoiser_cfg, teacher_denoiser, teacher_sampler, num_actions


class _StudentForward(torch.nn.Module):
    """Thin nn.Module wrapper so DDP synchronizes gradients on compute_model_output."""

    def __init__(self, denoiser: Denoiser) -> None:
        super().__init__()
        self.denoiser = denoiser

    def forward(
        self,
        x_init: torch.Tensor,
        obs_flat: torch.Tensor,
        act: torch.Tensor,
        sigma: torch.Tensor,
        ctx_level: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cs = self.denoiser.compute_conditioners(sigma)
        return self.denoiser.compute_model_output(x_init, obs_flat, act, cs, ctx_level)


class DistillTrainer(StateDictMixin):
    def __init__(self, cfg: DictConfig, root_dir: Path) -> None:
        torch.backends.cuda.matmul.allow_tf32 = True
        OmegaConf.resolve(cfg)
        self._cfg = cfg
        self._root_dir = root_dir
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self._world_size = dist.get_world_size() if dist.is_initialized() else 1

        seed = cfg.common.seed if cfg.common.seed is not None else torch.seed() % 10**9
        set_seed(seed + self._rank)

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu", self._rank)
        self._use_cuda = self._device.type == "cuda"
        if self._use_cuda:
            torch.cuda.set_device(self._rank)
        print(f"Starting EDM distillation on {self._device}")

        if self._rank == 0:
            try_until_no_except(
                partial(wandb.init, config=OmegaConf.to_container(cfg, resolve=True), reinit=True, resume=True, **cfg.wandb)
            )

        assert cfg.static_dataset.path is not None, "static_dataset.path must be specified for distillation."
        assert cfg.distill.loss_space in ("model_output", "x0"), f"Invalid loss_space: {cfg.distill.loss_space}"

        # Checkpointing paths (compatible with eval_wm.py and scripts/resume.sh)
        self._path_ckpt_dir = Path("checkpoints")
        self._path_state_ckpt = self._path_ckpt_dir / "state.pt"
        self._keep_agent_copies = partial(
            keep_agent_copies_every,
            every=cfg.checkpointing.save_agent_every,
            path_ckpt_dir=self._path_ckpt_dir,
            num_to_keep=cfg.checkpointing.num_to_keep,
        )
        self._save_info_for_import_script = partial(
            save_info_for_import_script, run_name=cfg.wandb.name, path_ckpt_dir=self._path_ckpt_dir
        )

        if not cfg.common.resume and self._rank == 0:
            self._path_ckpt_dir.mkdir(exist_ok=False, parents=False)
            path_config = Path("config") / "trainer.yaml"
            path_config.parent.mkdir(exist_ok=False, parents=False)
            hydra_cfg = Path(".hydra") / "config.yaml"
            if hydra_cfg.is_file():
                shutil.move(hydra_cfg, path_config)
            else:
                OmegaConf.save(cfg, path_config)
            wandb.save(str(path_config))
            if not Path("src").exists():
                shutil.copytree(src=root_dir / "src", dst="./src")
            if not Path("scripts").exists():
                shutil.copytree(src=root_dir / "scripts", dst="./scripts")

        # Datasets
        data_root = _resolve_path(str(cfg.static_dataset.path), root_dir)
        num_workers = cfg.training.num_workers_data_loaders
        use_manager = cfg.training.cache_in_ram and (num_workers > 0)
        self._train_dataset = Dataset(data_root / "train", "train_dataset", cfg.training.cache_in_ram, use_manager)
        self._test_dataset = Dataset(data_root / "test", "test_dataset", cache_in_ram=True)
        self._train_dataset.load_from_default_path()
        self._test_dataset.load_from_default_path()

        # Load frozen 3-step EDM teacher
        teacher_run_dir = _resolve_path(str(cfg.distill.teacher_run_dir), root_dir)
        teacher_cfg, self._teacher, self._teacher_sampler, num_actions = load_edm_teacher(
            teacher_run_dir=teacher_run_dir,
            epoch=int(cfg.distill.teacher_epoch),
            weights=str(cfg.distill.teacher_weights),
            num_steps=int(cfg.distill.teacher_num_steps),
            device=self._device,
        )

        # Build 1-step EDM student with the exact same U-Net backbone
        student_cfg = instantiate(cfg.agent.denoiser)
        assert isinstance(student_cfg, DenoiserConfig), "Student must use EDM DenoiserConfig."
        student_cfg.inner_model.num_actions = num_actions
        assert student_cfg.inner_model == teacher_cfg.inner_model, (
            f"Student U-Net config differs from teacher: {student_cfg.inner_model} vs {teacher_cfg.inner_model}"
        )

        self.denoiser = make_denoiser(student_cfg).to(self._device)
        if cfg.distill.init_from_teacher and not cfg.common.resume:
            self.denoiser.load_state_dict(copy.deepcopy(self._teacher.state_dict()))
        self._student_forward = _StudentForward(self.denoiser)
        self._denoiser_module = DDP(self._student_forward) if dist.is_initialized() else self._student_forward

        self._ema_decay = cfg.denoiser.training.get("ema_decay", None)
        self.denoiser_ema = copy.deepcopy(self.denoiser).requires_grad_(False) if self._ema_decay is not None else None

        # Optimizer & LR scheduler
        self.opt = configure_opt(self.denoiser, **cfg.denoiser.optimizer)
        self.lr_sched = get_lr_sched(self.opt, cfg.denoiser.training.lr_warmup_steps)

        # Data loader (matched seq_length and batch sampling with Trainer)
        c = cfg.denoiser.training
        seq_length = cfg.agent.denoiser.inner_model.num_steps_conditioning + 1 + c.num_autoregressive_steps
        sample_weights = None if cfg.static_dataset.ignore_sample_weights else c.sample_weights
        bs = BatchSampler(self._train_dataset, self._rank, self._world_size, c.batch_size, seq_length, sample_weights)
        self._data_loader_train = DataLoader(
            dataset=self._train_dataset,
            batch_sampler=bs,
            collate_fn=collate_segments_to_batch,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=self._use_cuda,
            pin_memory_device=str(self._device) if self._use_cuda else "",
        )

        # 1-step inference sigma (= sigma_max in DiffusionSampler)
        self._sigma_one_step = float(cfg.world_model_env.diffusion_sampler.sigma_max)
        self._generation_eval_batch = None

        # Training state
        self.epoch = 0
        self.num_batch_train = 0

        # Wall-clock cost tracking
        self._cost_path = Path("training_cost.json")
        self._total_train_sec = 0.0
        self._total_epoch_sec = 0.0
        self._total_train_updates = 0
        self._epoch_cost_history = []
        if cfg.common.resume and self._cost_path.is_file():
            cost_data = json.loads(self._cost_path.read_text(encoding="utf-8"))
            self._total_train_sec = float(cost_data.get("total_train_sec", 0.0))
            self._total_epoch_sec = float(cost_data.get("total_epoch_sec", 0.0))
            self._total_train_updates = int(cost_data.get("total_updates", 0))
            self._epoch_cost_history = list(cost_data.get("per_epoch", []))

        if cfg.common.resume:
            self.load_state_checkpoint()
        else:
            self.save_checkpoint()

        if self._rank == 0:
            print(f"{count_parameters(self.denoiser)} parameters in student denoiser (distilling {cfg.distill.teacher_num_steps}-step -> 1-step)")
            print(self._train_dataset)
            print(self._test_dataset)

    def _distill_step(self, batch: Batch) -> Tuple[torch.Tensor, Dict[str, float]]:
        n = self._cfg.agent.denoiser.inner_model.num_steps_conditioning
        all_obs = batch.obs.clone()
        num_pred_steps = all_obs.size(1) - n
        b, _, ch, h, w = all_obs.shape

        sigma = torch.full((b,), self._sigma_one_step, device=self._device)
        cs = self.denoiser.compute_conditioners(sigma)

        total_loss = 0.0
        total_mse_x0 = 0.0
        total_mse_gt = 0.0

        for i in range(num_pred_steps):
            obs_seq = all_obs[:, i : n + i]
            act = batch.act[:, i : n + i]
            mask = batch.mask_padding[:, n + i]

            obs_flat = obs_seq.reshape(b, n * ch, h, w)
            obs_flat, ctx_level = self.denoiser.augment_context(obs_flat)

            # Shared initial noise x_init ~ N(0, I) matching DiffusionSampler.sample
            x_init = torch.randn(b, ch, h, w, device=self._device)

            with torch.no_grad():
                teacher_x0, _ = self._teacher_sampler.sample(obs_seq, act, noise=x_init)

            model_output = self._denoiser_module(x_init, obs_flat, act, sigma, ctx_level)
            pred_x0 = cs.c_skip * x_init + cs.c_out * model_output

            if self._cfg.distill.loss_space == "x0":
                loss_i = masked_mean(F.mse_loss(pred_x0, teacher_x0, reduction="none").flatten(1).mean(1), mask)
            else:
                target_model_output = (teacher_x0 - cs.c_skip * x_init) / cs.c_out
                loss_i = masked_mean(F.mse_loss(model_output, target_model_output, reduction="none").flatten(1).mean(1), mask)

            total_loss = total_loss + loss_i
            with torch.no_grad():
                mse_x0_i = masked_mean(F.mse_loss(pred_x0, teacher_x0, reduction="none").flatten(1).mean(1), mask)
                mse_gt_i = masked_mean(F.mse_loss(pred_x0, batch.obs[:, n + i], reduction="none").flatten(1).mean(1), mask)
                total_mse_x0 = total_mse_x0 + mse_x0_i.item()
                total_mse_gt = total_mse_gt + mse_gt_i.item()

            if i < num_pred_steps - 1:
                all_obs[:, n + i] = quantize(pred_x0.detach())

        loss = total_loss / num_pred_steps
        logs = {
            "loss_denoising": loss.detach(),
            "distill_mse_x0": total_mse_x0 / num_pred_steps,
            "distill_mse_gt": total_mse_gt / num_pred_steps,
        }
        return loss, logs

    def train_epoch(self, steps: int) -> Logs:
        c = self._cfg.denoiser.training
        self._denoiser_module.train()
        self.opt.zero_grad()
        data_iterator = iter(self._data_loader_train)
        to_log: Logs = []

        num_steps = c.grad_acc_steps * steps
        if self._use_cuda:
            torch.cuda.synchronize()
        t_train_start = time.perf_counter()

        for i in trange(num_steps, desc="Distilling denoiser", disable=self._rank > 0):
            batch = next(data_iterator).to(self._device)
            loss, metrics = self._distill_step(batch)
            (loss / c.grad_acc_steps).backward()

            metrics["num_batch_train_denoiser"] = self.num_batch_train
            self.num_batch_train += 1

            if (i + 1) % c.grad_acc_steps == 0:
                if c.max_grad_norm is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), c.max_grad_norm)
                    metrics["grad_norm_before_clip"] = grad_norm
                self.opt.step()
                self.opt.zero_grad()

                if self.denoiser_ema is not None:
                    update_ema(self.denoiser_ema, self.denoiser, self._ema_decay, self.num_batch_train // c.grad_acc_steps)
                if self.lr_sched is not None:
                    metrics["lr"] = self.lr_sched.get_last_lr()[0]
                    self.lr_sched.step()

            to_log.append(metrics)

        if self._use_cuda:
            torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t_train_start
        updates = max(1, num_steps // c.grad_acc_steps)
        to_log.append(
            {
                "wall_sec": wall_sec,
                "updates": updates,
                "sec_per_1k_updates": wall_sec / updates * 1000.0,
                "gpu_hours_epoch": wall_sec * self._world_size / 3600.0,
            }
        )

        return [{f"denoiser/train/{k}": v for k, v in d.items()} for d in to_log]

    @torch.no_grad()
    def test_generation(self) -> Logs:
        c = self._cfg.evaluation.get("generation")
        if c is None or not c.nfe or self._test_dataset.num_episodes == 0:
            return []
        n = self._cfg.agent.denoiser.inner_model.num_steps_conditioning
        if self._generation_eval_batch is None:
            self._generation_eval_batch = sample_segments(self._test_dataset, c.num_samples, n + 1, seed=0)
        denoiser = self.denoiser_ema if self.denoiser_ema is not None else self.denoiser
        denoiser.eval()
        sampler_cfg = instantiate(self._cfg.world_model_env.diffusion_sampler)
        metrics = next_frame_metrics(denoiser, sampler_cfg, self._generation_eval_batch, c.nfe, seed=0)
        print("Student eval:", {k: round(v, 3) for k, v in metrics.items()})
        return [{f"denoiser/test/{k}": v for k, v in metrics.items()}]

    def run(self) -> None:
        num_epochs = self._cfg.training.num_final_epochs
        c = self._cfg.denoiser.training

        while self.epoch < num_epochs:
            self.epoch += 1
            start_time = time.time()
            if self._rank == 0:
                print(f"\nEpoch {self.epoch} / {num_epochs}\n")

            steps = c.steps_first_epoch if self.epoch == 1 else c.steps_per_epoch
            to_log = self.train_epoch(steps)

            if self._rank == 0 and self._cfg.evaluation.should and (self.epoch % self._cfg.evaluation.every == 0):
                to_log += self.test_generation()

            epoch_sec = time.time() - start_time
            self._total_epoch_sec += epoch_sec
            train_sec_epoch = sum(d[k] for d in to_log for k in d if k.endswith("/train/wall_sec"))
            updates_epoch = sum(int(d[k]) for d in to_log for k in d if k.endswith("/train/updates"))
            self._total_train_sec += train_sec_epoch
            self._total_train_updates += updates_epoch
            to_log.append(
                {
                    "duration": epoch_sec / 3600,
                    "train_wall_sec_total": self._total_train_sec,
                    "train_gpu_hours_total": self._total_train_sec * self._world_size / 3600.0,
                }
            )
            if self._rank == 0:
                wandb_log(to_log, self.epoch)
                self._write_training_cost(epoch_sec, train_sec_epoch, updates_epoch)

            self.save_checkpoint()
            if dist.is_initialized():
                dist.barrier()

    def _write_training_cost(self, epoch_sec: float, train_sec_epoch: float, updates_epoch: int) -> None:
        sec_per_1k = (train_sec_epoch / updates_epoch * 1000.0) if updates_epoch > 0 else 0.0
        self._epoch_cost_history.append(
            {
                "epoch": self.epoch,
                "epoch_sec": epoch_sec,
                "train_sec": train_sec_epoch,
                "updates": updates_epoch,
                "sec_per_1k_updates": sec_per_1k,
                "gpu_hours_epoch": train_sec_epoch * self._world_size / 3600.0,
            }
        )
        mean_sec_per_1k = (
            self._total_train_sec / self._total_train_updates * 1000.0 if self._total_train_updates > 0 else 0.0
        )
        payload = {
            "world_size": self._world_size,
            "gpu": torch.cuda.get_device_name(self._device) if self._use_cuda else "cpu",
            "epochs": self.epoch,
            "total_updates": self._total_train_updates,
            "total_train_sec": self._total_train_sec,
            "total_train_hours": self._total_train_sec / 3600.0,
            "total_train_gpu_hours": self._total_train_sec * self._world_size / 3600.0,
            "total_epoch_hours": self._total_epoch_sec / 3600.0,
            "mean_sec_per_1k_updates": mean_sec_per_1k,
            "per_epoch": self._epoch_cost_history,
        }
        self._cost_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_state_checkpoint(self) -> None:
        self.load_state_dict(torch.load(self._path_state_ckpt, map_location=self._device, weights_only=False))

    def save_checkpoint(self) -> None:
        if self._rank == 0:
            save_with_backup(self.state_dict(), self._path_state_ckpt)
            agent_sd = {f"denoiser.{k}": v for k, v in self.denoiser.state_dict().items()}
            if self.denoiser_ema is not None:
                agent_sd.update({f"ema_denoiser.{k}": v for k, v in self.denoiser_ema.state_dict().items()})
            self._keep_agent_copies(agent_sd, self.epoch)
            self._save_info_for_import_script(self.epoch)


def setup_ddp(rank: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ.setdefault("MASTER_PORT", "6007")
    init_process_group(backend="nccl", rank=rank, world_size=world_size)


def setup_visible_cuda_devices(devices: Union[str, int, List[int]]) -> None:
    if isinstance(devices, str):
        if devices == "cpu":
            devices = []
        else:
            assert devices == "all"
            return
    elif isinstance(devices, int):
        devices = [devices]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))


@skip_if_run_is_over
def run(cfg: DictConfig, root_dir: Path) -> None:
    trainer = DistillTrainer(cfg, root_dir)
    trainer.run()


def main_ddp(rank: int, world_size: int, cfg: DictConfig, root_dir: Path) -> None:
    setup_ddp(rank, world_size)
    run(cfg, root_dir)
    destroy_process_group()


@hydra.main(config_path="../config", config_name="trainer", version_base="1.3")
def main(cfg: DictConfig) -> None:
    setup_visible_cuda_devices(cfg.common.devices)
    world_size = torch.cuda.device_count()
    root_dir = Path(hydra.utils.get_original_cwd())
    if world_size < 2:
        run(cfg, root_dir)
    else:
        import torch.multiprocessing as mp

        mp.spawn(main_ddp, args=(world_size, cfg, root_dir), nprocs=world_size)


if __name__ == "__main__":
    main()
