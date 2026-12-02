# Progress Log — Autonomous Research Finalization (100k Matched Study & Hybrid MeanFlow)

---

## Task 1: Configure & Smoke-Test Hybrid (`Self Forcing + Context Noise`)
**Date:** 2026-11-28

### 1. Configuration (`config/experiment/wm_meanflow_sf_ctxnoise.yaml`)
Verified `config/experiment/wm_meanflow_sf_ctxnoise.yaml` inherits from `wm_meanflow` and sets:
- Context Noise Augmentation: `agent.denoiser.context_noise_max: 0.7`, `context_noise_prob: 1.0`, `context_noise_inference: 0.0`
- Self Forcing: `denoiser.training.self_forcing.{prob: 0.5, rollout_steps: 4, num_steps: 1, start_after_steps: 20000}`

### 2. Code Verification (`src/models/diffusion/flow_denoiser.py`, `base.py`, `inner_model.py`, `flow_sampler.py`, `src/trainer.py`)
- **`FlowDenoiserConfig.__post_init__` (`src/models/diffusion/flow_denoiser.py:52`)**: Sets `self.inner_model.num_extra_conds = 1 + int(self.context_noise_max > 0)` (= `2` when `context_noise_max=0.7`), allocating two distinct `FourierFeatures` embeddings in `InnerModel.extra_embs` (`src/models/diffusion/inner_model.py:34-35, 58-61`): index 0 for interval `h`, index 1 for `ctx_level`.
- **`FlowDenoiser.predict_u` & `compute_loss` (`src/models/diffusion/flow_denoiser.py:84-134`)**: Passes `extra_conds(self._format_interval(h), ctx_level)`. In `_meanflow_targets`, `u_fn` slices `ctx_level[idx]` cleanly alongside `obs[idx], act[idx]` during `torch.func.jvp`.
- **Interaction between Self Forcing and Context Noise (`src/models/diffusion/base.py:70-140`, `src/models/diffusion/flow_sampler.py:27`)**:
  - `WorldModelDenoiser.forward` computes `start = self.num_extra_frames` (`4`). When `self.training and self.global_step >= self.self_forcing.start_after_steps`, `generate_context` runs `self._self_forcing_sampler.sample(...)` (`FlowSampler` with `num_steps=1`) under `@torch.no_grad()`.
  - `FlowSampler.sample` calls `self.denoiser.augment_context(prev_obs, inference=True)`, which passes clean context with `ctx_level = context_noise_inference = 0.0` so the self-forcing rollout does not inject training context noise during context generation.
  - Subsequently, inside the training loop (`i in range(start, start + seq_length)`), `obs, ctx_level = self.augment_context(obs)` adds Gaussian context noise (`level ~ U(0, 0.7)`) to the mixed ground-truth / self-generated context frames before `compute_loss`.
- **`Trainer` (`src/trainer.py:163-165, 198, 431-432`)**: Properly computes `seq_length = num_steps_conditioning (4) + 1 + num_autoregressive_steps (1) + rollout_steps (4) = 10`, passes `self_forcing_cfg` to `self.agent.setup_training(...)`, and updates `self.agent.denoiser.global_step = self.num_batch_train.get("denoiser") // cfg.grad_acc_steps`. No conflicting embeddings or sampler flags found.

### 3. Smoke Tests (5 updates, NVIDIA A30, `N_GPUS=3`, `N_CPUS=10`, `OMP_NUM_THREADS=3`)
Commands run:
```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 ./m_flow/bin/python src/main.py \
  +experiment=wm_meanflow_sf_ctxnoise \
  env.train.id=BoxingNoFrameskip-v4 \
  static_dataset.path=$PWD/data/Boxing \
  hydra.run.dir=outputs/smoke_task1_wm_meanflow_sf_ctxnoise \
  common.devices=all common.seed=1 \
  training.num_final_epochs=1 \
  denoiser.training.steps_first_epoch=5 \
  denoiser.training.steps_per_epoch=5 \
  checkpointing.save_agent_every=1 \
  evaluation.every=1 \
  wandb.mode=disabled \
  > results/final/logs/smoke_task1_wm_meanflow_sf_ctxnoise.log 2>&1

CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 ./m_flow/bin/python src/main.py \
  +experiment=wm_meanflow_sf_ctxnoise \
  env.train.id=BoxingNoFrameskip-v4 \
  static_dataset.path=$PWD/data/Boxing \
  hydra.run.dir=outputs/smoke_task1_wm_meanflow_sf_ctxnoise_active \
  common.devices=all common.seed=1 \
  training.num_final_epochs=1 \
  denoiser.training.steps_first_epoch=5 \
  denoiser.training.steps_per_epoch=5 \
  denoiser.training.self_forcing.start_after_steps=0 \
  checkpointing.save_agent_every=1 \
  evaluation.every=1 \
  wandb.mode=disabled \
  > results/final/logs/smoke_task1_wm_meanflow_sf_ctxnoise_active.log 2>&1
```

Results & Timings:
- Both jobs exited cleanly with exit code `0`.
- **Pre-SF smoke test (`outputs/smoke_task1_wm_meanflow_sf_ctxnoise`)**:
  - GPU: `NVIDIA A30`
  - `train_sec`: `12.765s` for 5 updates (`epoch_sec`: `48.031s` including evaluation)
  - `self_forcing_frac`: `[0.0, 0.0, 0.0, 0.0, 0.0]`
  - Evaluation (`nfe=[1,2,4]`): `{'psnr_nfe1': 7.715, 'ssim_nfe1': 0.006, 'psnr_nfe2': 7.715, 'ssim_nfe2': 0.006, 'psnr_nfe4': 7.715, 'ssim_nfe4': 0.006}`
  - Checkpoints saved: `outputs/smoke_task1_wm_meanflow_sf_ctxnoise/checkpoints/state.pt`, `outputs/smoke_task1_wm_meanflow_sf_ctxnoise/checkpoints/agent_versions/agent_epoch_00001.pt`, `.run_is_over`, `training_cost.json`
  - Log: `results/final/logs/smoke_task1_wm_meanflow_sf_ctxnoise.log`
- **Active-SF smoke test (`outputs/smoke_task1_wm_meanflow_sf_ctxnoise_active`)**:
  - GPU: `NVIDIA A30`
  - `train_sec`: `12.787s` for 5 updates (`epoch_sec`: `48.003s` including evaluation)
  - `self_forcing_frac`: `[0.46875, 0.53125, 0.59375, 0.59375, 0.46875]` (expected ~0.5)
  - Evaluation (`nfe=[1,2,4]`): `{'psnr_nfe1': 7.714, 'ssim_nfe1': 0.006, 'psnr_nfe2': 7.714, 'ssim_nfe2': 0.006, 'psnr_nfe4': 7.714, 'ssim_nfe4': 0.006}`
  - Checkpoints saved: `outputs/smoke_task1_wm_meanflow_sf_ctxnoise_active/checkpoints/state.pt`, `outputs/smoke_task1_wm_meanflow_sf_ctxnoise_active/checkpoints/agent_versions/agent_epoch_00001.pt`, `.run_is_over`, `training_cost.json`
  - Log: `results/final/logs/smoke_task1_wm_meanflow_sf_ctxnoise_active.log`

---

## Task 2: Resume Baselines to 100k Updates (`EDM`, `FM`, `Shortcut`, `MeanFlow`)
**Date:** 2026-11-28

### 1. Pre-Resume Inspection & Hardware Setup
- Detected `3` GPUs (`NVIDIA A30`, 24 GiB each) and `10` host CPUs via `nproc` (dispatcher used `OMP_NUM_THREADS=4` via `os.cpu_count()`).
- Inspected all 8 baseline run directories (`runs/{wm_edm,wm_fm,wm_shortcut,wm_meanflow}/{Boxing,Breakout}/seed1`):
  - `wm_edm/Boxing/seed1`: at epoch `91` (`91,000` updates), no `.run_is_over`.
  - `wm_edm/Breakout/seed1`: at epoch `92` (`92,000` updates), no `.run_is_over`.
  - `wm_fm/{Boxing,Breakout}/seed1`, `wm_shortcut/{Boxing,Breakout}/seed1`, `wm_meanflow/{Boxing,Breakout}/seed1`: at epoch `31` (`31,000` updates) with `.run_is_over` from the prior 31-epoch run; `src/` matched repo `src/` (including the fixed `torch.log2(h.clamp(min=self.min_step)) / 4.0` scaling in `wm_shortcut`).

### 2. Commands Run (Dynamic 3-GPU Queue)
Removed stale `.run_is_over` markers on the epoch-31 runs and launched all 8 resume jobs dynamically across GPUs `0..2` via `/home/noman/.gemini/antigravity-cli/brain/1075ed86-3f60-4afc-92c5-dbd332704acd/scratch/run_task2_queue.py`:
```bash
./m_flow/bin/python -u /home/noman/.gemini/antigravity-cli/brain/1075ed86-3f60-4afc-92c5-dbd332704acd/scratch/run_task2_queue.py > results/final/logs/task2_dispatcher.log 2>&1
```
Each run executed inside `runs/<model>/<game>/seed1` with:
```bash
CUDA_VISIBLE_DEVICES=<gpu_id> OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 \
  ./m_flow/bin/python src/main.py \
  common.resume=True common.devices=all hydra.output_subdir=null hydra.run.dir=. training.num_final_epochs=100
```
Dispatcher execution schedule & wall-clock durations (all exited `0`):
- GPU 0: `wm_meanflow` Boxing (31->100) `317.3 min` -> `wm_fm` Breakout (31->100) `166.7 min` -> `wm_edm` Breakout (92->100) `19.3 min`
- GPU 1: `wm_meanflow` Breakout (31->100) `316.7 min` -> `wm_fm` Boxing (31->100) `167.5 min`
- GPU 2: `wm_shortcut` Boxing (31->100) `233.5 min` -> `wm_shortcut` Breakout (31->100) `230.7 min` -> `wm_edm` Boxing (91->100) `22.0 min`

Logs: `results/final/logs/task2_dispatcher.log` and `results/final/logs/train_{wm_edm,wm_fm,wm_shortcut,wm_meanflow}_{Boxing,Breakout}_seed1_100k.log`.

### 3. Verification & Updated `training_cost.json` Summary (All 8 Runs at Epoch 100 / 100,000 Updates)
All 8 runs verified with `checkpoints/agent_versions/agent_epoch_00100.pt`, `.run_is_over`, and `state.pt` at `epoch=100`, `num_batch_train.denoiser=100000`:

| Model | Game | Checkpoint (`agent_epoch_00100.pt`) | `.run_is_over` | Total Updates | `total_train_hours` | `total_train_gpu_hours` | `mean_sec_per_1k_updates` | Last-8 Epoch `s/1k upd` (A30) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `wm_edm` | Boxing | `72,064,002 B` | Yes | 100,000 | 4.6008 | 4.6008 | 165.63 | 142.78 |
| `wm_edm` | Breakout | `72,020,930 B` | Yes | 100,000 | 4.5737 | 4.5737 | 164.65 | 141.89 |
| `wm_fm` | Boxing | `72,065,810 B` | Yes | 100,000 | 3.9080 | 3.9080 | 140.69 | 142.82 |
| `wm_fm` | Breakout | `72,022,738 B` | Yes | 100,000 | 3.9114 | 3.9114 | 140.81 | 142.82 |
| `wm_shortcut` | Boxing | `72,065,810 B` | Yes | 100,000 | 5.4476 | 5.4476 | 196.11 | 198.43 |
| `wm_shortcut` | Breakout | `72,022,738 B` | Yes | 100,000 | 5.4306 | 5.4306 | 195.50 | 197.70 |
| `wm_meanflow` | Boxing | `72,065,810 B` | Yes | 100,000 | 7.4547 | 7.4547 | 268.37 | 268.66 |
| `wm_meanflow` | Breakout | `72,022,738 B` | Yes | 100,000 | 7.4746 | 7.4746 | 269.09 | 269.83 |

*(Note: `wm_edm` epochs 32–91/92 had earlier been logged with `NVIDIA A100-SXM4-80GB` in `training_cost.json`, while epochs 92/93–100 ran on `NVIDIA A30` at `141.89–142.78 s/1k upd`.)*


---

## Task 3: Train 100k Distilled 1-Step EDM (`wm_edm_distill`)
**Date:** 2026-11-28

### 1. Pre-Run Inspection & Setup
- Hardware detected via `nvidia-smi -L | wc -l` and `nproc`: `3` GPUs (`NVIDIA A30`, 24 GiB each) and `10` host CPUs (`OMP_NUM_THREADS=min(4, max(1, floor(10/3)))=3`).
- Verified completed 100k-update 3-step EDM teachers in `runs/wm_edm/{Boxing,Breakout}/seed1/checkpoints/agent_versions/agent_epoch_00100.pt`.
- Inspected `runs/wm_edm_distill/{Boxing,Breakout}/seed1`:
  - Both runs were previously at `epoch=31` (`31,000` updates) with `checkpoints/agent_versions/agent_epoch_00031.pt`, `checkpoints/state.pt`, and stale `.run_is_over` markers (no `agent_epoch_00100.pt`).
  - `config/trainer.yaml` in each run points `distill.teacher_run_dir` to `/home/noman/noman/research/action_meanflow/runs/wm_edm/{Boxing,Breakout}/seed1` with `distill.teacher_epoch=-1` (`teacher_weights=ema`, `teacher_num_steps=3`), so resuming `src/distill_edm.py` loads `agent_epoch_00100.pt` from the newly completed 100k-update 3-step EDM teachers for epochs 32–100.

### 2. Commands Run (Concurrent on GPUs 0 & 1)
Removed stale `.run_is_over` markers and resumed both runs concurrently via `src/distill_edm.py`:
```bash
# GPU 0 (Boxing)
rm -f runs/wm_edm_distill/Boxing/seed1/.run_is_over && \
cd runs/wm_edm_distill/Boxing/seed1 && \
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 \
  /home/noman/noman/research/action_meanflow/m_flow/bin/python src/distill_edm.py \
  common.resume=True common.devices=all hydra.output_subdir=null hydra.run.dir=. training.num_final_epochs=100 \
  > /home/noman/noman/research/action_meanflow/results/final/logs/train_wm_edm_distill_Boxing_seed1_100k.log 2>&1

# GPU 1 (Breakout)
rm -f runs/wm_edm_distill/Breakout/seed1/.run_is_over && \
cd runs/wm_edm_distill/Breakout/seed1 && \
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 \
  /home/noman/noman/research/action_meanflow/m_flow/bin/python src/distill_edm.py \
  common.resume=True common.devices=all hydra.output_subdir=null hydra.run.dir=. training.num_final_epochs=100 \
  > /home/noman/noman/research/action_meanflow/results/final/logs/train_wm_edm_distill_Breakout_seed1_100k.log 2>&1
```
- Both jobs exited with code `0` (~5.32 hours wall-clock for epochs 32–100, running concurrently on `NVIDIA A30` GPUs 0 and 1).
- Logs: `results/final/logs/train_wm_edm_distill_Boxing_seed1_100k.log` and `results/final/logs/train_wm_edm_distill_Breakout_seed1_100k.log`.

### 3. Verification & Updated `training_cost.json` Summary (Epoch 100 / 100,000 Updates)
Both runs verified with `checkpoints/agent_versions/agent_epoch_00100.pt`, `.run_is_over`, and `checkpoints/state.pt` at `epoch=100`, `num_batch_train=100000`:

| Model | Game | Checkpoint (`agent_epoch_00100.pt`) | `.run_is_over` | Total Updates | `total_train_hours` | `total_train_gpu_hours` | `mean_sec_per_1k_updates` | Epochs 32–100 `s/1k upd` | Epoch-100 Student Eval (`nfe=1`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `wm_edm_distill` | Boxing | `35,428,378 B` | Yes | 100,000 | 7.6358 | 7.6358 | 274.89 | 277.43 | `psnr_nfe1=37.39`, `ssim_nfe1=0.983` |
| `wm_edm_distill` | Breakout | `35,421,210 B` | Yes | 100,000 | 7.6358 | 7.6358 | 274.89 | 277.58 | `psnr_nfe1=52.235`, `ssim_nfe1=1.0` |

*(Note: Combined student+teacher total compute when accounting for the 100k-update teacher is `7.6358 + 4.6008 = 12.2366` GPU-hours on Boxing and `7.6358 + 4.5737 = 12.2095` GPU-hours on Breakout; standalone distillation stage cost is `7.6358` GPU-hours per game on `NVIDIA A30`.)*


---

## Task 4: Complete 100k Rollout-Stability Ablations (`CtxNoise`, `Self Forcing`, `Hybrid`)
**Date:** 2026-11-28 / 2026-11-29

### 1. Pre-Run Inspection & Hardware Setup
- Hardware detected via `nvidia-smi -L | wc -l` and `nproc`: `3` GPUs (`NVIDIA A30`, 24 GiB each) and `12` host CPUs (`OMP_NUM_THREADS=min(4, max(1, floor(12/3)))=4`).
- Inspected all 6 ablation run directories (`runs/{wm_meanflow_ctxnoise,wm_meanflow_selfforcing,wm_meanflow_sf_ctxnoise}/{Boxing,Breakout}/seed1`):
  - `wm_meanflow_ctxnoise` (`Boxing`, `Breakout`): already completed (`checkpoints/agent_versions/agent_epoch_00100.pt`, `.run_is_over`, `epoch=100`, `num_batch_train.denoiser=100000`) — skipped.
  - `wm_meanflow_selfforcing` (`Boxing`, `Breakout`): already completed (`checkpoints/agent_versions/agent_epoch_00100.pt`, `.run_is_over`, `epoch=100`, `num_batch_train.denoiser=100000`) — skipped.
  - `wm_meanflow_sf_ctxnoise` (`Boxing`, `Breakout`): found at `epoch=97` (`97,000` updates, `agent_epoch_00097.pt` saved, no `.run_is_over`).

### 2. Commands Run (Concurrent on GPUs 0 & 1)
Resumed both `wm_meanflow_sf_ctxnoise` runs from epoch 97 to `training.num_final_epochs=100` concurrently:
```bash
# GPU 0 (Boxing)
cd /home/noman/noman/research/action_meanflow/runs/wm_meanflow_sf_ctxnoise/Boxing/seed1 && \
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 \
  /home/noman/noman/research/action_meanflow/m_flow/bin/python src/main.py \
  common.resume=True common.devices=all hydra.output_subdir=null hydra.run.dir=. training.num_final_epochs=100 \
  > /home/noman/noman/research/action_meanflow/results/final/logs/train_wm_meanflow_sf_ctxnoise_Boxing_seed1_resume97_100k.log 2>&1

# GPU 1 (Breakout)
cd /home/noman/noman/research/action_meanflow/runs/wm_meanflow_sf_ctxnoise/Breakout/seed1 && \
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 \
  /home/noman/noman/research/action_meanflow/m_flow/bin/python src/main.py \
  common.resume=True common.devices=all hydra.output_subdir=null hydra.run.dir=. training.num_final_epochs=100 \
  > /home/noman/noman/research/action_meanflow/results/final/logs/train_wm_meanflow_sf_ctxnoise_Breakout_seed1_resume97_100k.log 2>&1
```
- Both jobs exited with code `0` (~16.8 min wall-clock for epochs 98–100 + epoch 100 evaluation on `NVIDIA A30`).
- Logs: `results/final/logs/train_wm_meanflow_sf_ctxnoise_Boxing_seed1_resume97_100k.log` and `results/final/logs/train_wm_meanflow_sf_ctxnoise_Breakout_seed1_resume97_100k.log`.

### 3. Verification & Aggregated Training Cost Summary (`results/final/logs/training_cost_summary.{json,csv}`)
Verified `checkpoints/agent_versions/agent_epoch_00100.pt`, `.run_is_over`, and `checkpoints/state.pt` (`epoch=100`, `num_batch_train.denoiser=100000`) for all 6 ablation runs:
- `runs/wm_meanflow_ctxnoise/Boxing/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,067,554 B`)
- `runs/wm_meanflow_ctxnoise/Breakout/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,024,482 B`)
- `runs/wm_meanflow_selfforcing/Boxing/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,065,810 B`)
- `runs/wm_meanflow_selfforcing/Breakout/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,022,738 B`)
- `runs/wm_meanflow_sf_ctxnoise/Boxing/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,067,554 B`)
- `runs/wm_meanflow_sf_ctxnoise/Breakout/seed1/checkpoints/agent_versions/agent_epoch_00100.pt` (`72,024,482 B`)

Aggregated wall-clock training costs across all 16 completed 100k runs into `results/final/logs/training_cost_summary.json` and `results/final/logs/training_cost_summary.csv`:

| Game | Experiment | Total GPU-Hours | Mean `s/1k upd` | Pre-SF `s/1k` (ep 1–20) | Active-SF `s/1k` (ep 21–100) | Overhead vs EDM (%) | Overhead vs MF (%) | Active-SF Overhead vs MF (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boxing | `wm_edm` | 4.6008 | 165.63 | — | — | 0.00% | -38.28% | — |
| Boxing | `wm_edm_distill` | 7.6358 | 274.89 | — | — | +65.97% | +2.43% | — |
| Boxing | `wm_fm` | 3.9080 | 140.69 | — | — | -15.06% | -47.58% | — |
| Boxing | `wm_shortcut` | 5.4476 | 196.11 | — | — | +18.41% | -26.92% | — |
| Boxing | `wm_meanflow` | 7.4547 | 268.37 | — | — | +62.03% | 0.00% | — |
| Boxing | `wm_meanflow_ctxnoise` | 7.4788 | 269.24 | — | — | +62.55% | +0.32% | — |
| Boxing | `wm_meanflow_selfforcing` | 8.6210 | 310.36 | 263.24 | 322.13 | +87.38% | +15.65% | +20.03% |
| Boxing | `wm_meanflow_sf_ctxnoise` | 8.4365 | 303.72 | 262.89 | 313.92 | +83.37% | +13.17% | +16.97% |
| Breakout | `wm_edm` | 4.5737 | 164.65 | — | — | 0.00% | -38.81% | — |
| Breakout | `wm_edm_distill` | 7.6358 | 274.89 | — | — | +66.95% | +2.16% | — |
| Breakout | `wm_fm` | 3.9114 | 140.81 | — | — | -14.48% | -47.67% | — |
| Breakout | `wm_shortcut` | 5.4306 | 195.50 | — | — | +18.73% | -27.35% | — |
| Breakout | `wm_meanflow` | 7.4746 | 269.09 | — | — | +63.43% | 0.00% | — |
| Breakout | `wm_meanflow_ctxnoise` | 7.4821 | 269.35 | — | — | +63.59% | +0.10% | — |
| Breakout | `wm_meanflow_selfforcing` | 8.6319 | 310.75 | 264.84 | 322.23 | +88.73% | +15.48% | +19.75% |
| Breakout | `wm_meanflow_sf_ctxnoise` | 8.4810 | 305.32 | 264.63 | 315.49 | +85.43% | +13.46% | +17.24% |

*(Note: `wm_edm` overall averages include epochs 32–91/92 run on an A100 node at ~183 s/1k updates, whereas A30-only epochs 1–31 and 92/93–100 averaged ~137.0 s/1k updates, matching `wm_fm` at 140.7–140.8 s/1k. Epoch-100 Hybrid eval: Boxing `psnr_nfe1=33.3802`, `psnr_nfe2=32.728`, `psnr_nfe4=33.313`; Breakout `psnr_nfe1=44.9752`, `psnr_nfe2=51.4779`, `psnr_nfe4=51.4504`.)*


---

## Task 5: Run Matched Evaluation on All 16 Runs (8 Methods × 2 Games)
**Date:** 2026-11-28 / 2026-11-29

### 1. Pre-Eval Setup & Code Adjustment
- Hardware detected via `nvidia-smi -L | wc -l` and `nproc`: `3` GPUs (`NVIDIA A30`, 24 GiB each) and `12` host CPUs (`OMP_NUM_THREADS=min(4, max(1, floor(12/3)))=4`).
- Verified all 16 completed runs have `checkpoints/agent_versions/agent_epoch_00100.pt` and `.run_is_over`.
- Added `"wm_meanflow_sf_ctxnoise": ("MeanFlow + Hybrid (SF + CtxNoise)", "#c026d3", "H")` to `METHOD_STYLE` in `scripts/aggregate_results.py` so the Hybrid method renders with its canonical label in aggregated tables/plots.

### 2. Matched Evaluation Execution (`test_ema_h300_100k`)
Launched dynamic 3-GPU queue via `/home/noman/.gemini/antigravity-cli/brain/6bf59b59-80bc-40c6-ad3b-980ac6cfe6dc/scratch/run_task5_eval.py`:
```bash
./m_flow/bin/python -u /home/noman/.gemini/antigravity-cli/brain/6bf59b59-80bc-40c6-ad3b-980ac6cfe6dc/scratch/run_task5_eval.py > results/final/logs/task5_dispatcher.log 2>&1
```
Each of the 16 runs executed:
```bash
CUDA_VISIBLE_DEVICES=<gpu_id> OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  ./m_flow/bin/python -u src/eval_wm.py \
  --run-dir runs/<method>/<game>/seed1 \
  --data-dir data/<game> \
  --nfe <nfes...> \
  --num-next-frame 2048 --num-rollouts 64 --horizon 300 --batch-size 64 \
  --speed-iters 100 --num-gifs 4 --seed 0 --name test_ema_h300_100k \
  --idm idm/<game>/idm.pt \
  > results/final/logs/eval_<method>_<game>_100k.log 2>&1
```
Total wall-clock time across all 16 evaluation jobs on 3 A30 GPUs: `1720.17s` (`28.67 min`), all 16 jobs exited with code `0`:
- GPU 0: `wm_meanflow/Boxing` (`420.02s`) -> `wm_meanflow_ctxnoise/Breakout` (`410.02s`) -> `wm_meanflow_sf_ctxnoise/Boxing` (`415.04s`) -> `wm_shortcut/Breakout` (`305.03s`) -> `wm_edm_distill/Boxing` (`70.00s`)
- GPU 1: `wm_meanflow/Breakout` (`420.01s`) -> `wm_meanflow_selfforcing/Boxing` (`410.01s`) -> `wm_meanflow_sf_ctxnoise/Breakout` (`410.02s`) -> `wm_shortcut/Boxing` (`300.03s`) -> `wm_edm/Breakout` (`180.02s`)
- GPU 2: `wm_meanflow_ctxnoise/Boxing` (`420.01s`) -> `wm_meanflow_selfforcing/Breakout` (`410.01s`) -> `wm_fm/Boxing` (`305.00s`) -> `wm_fm/Breakout` (`300.03s`) -> `wm_edm/Boxing` (`185.03s`) -> `wm_edm_distill/Breakout` (`70.00s`)

Outputs written to `runs/<method>/<game>/seed1/eval/test_ema_h300_100k.json` (plus `test_ema_h300_100k_gifs_nfe*/`).

### 3. Aggregation & Integrity Verification
Command run:
```bash
./m_flow/bin/python scripts/aggregate_results.py --runs-root runs --out results/final/metrics --eval-name test_ema_h300_100k
```
- Aggregated **50 evaluation records** across 16 runs (`25` per game: EDM `[1,3]`, EDM distill `[1]`, FM `[1,2,4]`, Shortcut `[1,2,4]`, and 4 MeanFlow variants `[1,2,3,4]`; note `PROMPT.md` mentioned 46, which omitted 4 of the 8 new Hybrid NFE records—all 8 specified methods × NFEs produce `4+2+6+6+32 = 50` records).
- Verified `0` `NaN`/`None`/`Inf`/empty entries across all 50 rows in `results/final/metrics/results.json`, `results/final/metrics/results.csv`, and all 16 raw `test_ema_h300_100k.json` files (all confirmed `agent_epoch_00100.pt` + `ema_denoiser`).

### 4. Key 100k Findings (Selected Highlights)
- **Boxing (`NFE=1` unless noted):**
  - `MeanFlow + Hybrid (SF + CtxNoise)` achieves `P300=23.171`, `L300=0.100`, `FVD-16=16.687` at `NFE=1` (`166.5 FPS`), and reaches the best FVD overall at `NFE=2` (`FVD-16=5.038`, `FVD-32=5.576`, `P300=22.609`, `L300=0.106`).
  - `MeanFlow + self-forcing` (`NFE=1`) achieves `P300=23.458`, `L300=0.101`, `FVD-16=17.180` (`NFE=2`: `FVD-16=13.742`, `FVD-32=11.755`).
  - `EDM` (`NFE=3`, 56.3 FPS): `P300=22.467`, `L300=0.139`, `FVD-16=24.258`, `FVD-32=19.622`; `EDM distilled` (`NFE=1`, 168.1 FPS): `P300=22.587`, `L300=0.149`, `FVD-16=37.539`.
  - `Shortcut` (`NFE=1..4`): `PSNR (1f)=34.802–34.821`, `P300=22.090–22.135`, `FVD-16=32.352 -> 24.546`.
- **Breakout:**
  - `MeanFlow + Hybrid (SF + CtxNoise)` achieves `P300=34.507`, `L300=0.017`, `FVD-16=4.759` at `NFE=1` (`162.1 FPS`), and sets the lowest FVD across all models at `NFE=3` (`FVD-16=1.671`, `FVD-32=1.175`, `P300=36.837`, `L300=0.016`) and `NFE=2` (`FVD-16=2.100`, `FVD-32=1.546`, `P300=36.145`).
  - `MeanFlow + context noise` reaches `P300=37.180`, `FVD-16=2.624` at `NFE=2` (`34.424`, `8.235` at `NFE=1`).
  - `MeanFlow + self-forcing` (`NFE=1`) achieves `P300=34.376`, `L300=0.017`, `FVD-16=2.785`, `FVD-32=1.957`.
  - `EDM` (`NFE=3`): `P300=32.349`, `L300=0.018`, `FVD-16=4.610`; `EDM distilled` (`NFE=1`): `P300=32.386`, `L300=0.017`, `FVD-16=4.264`.
  - `Shortcut` scales monotonically (`NFE=1->4`: `PSNR (1f) 43.915 -> 45.829`, `P300 24.007 -> 24.334`, `FVD-16 89.684 -> 72.210`).


---

## Task 6: Regenerate All Publication-Quality Figures (100k + Hybrid)
**Date:** 2026-11-28 / 2026-11-29

### 1. Verification of `fig1_architecture.{pdf,png}`
- Verified `results/final/figures/fig1_architecture.{pdf,png}` (`scripts/generate_fig1.py`) against `config/agent/denoiser/_unet.yaml`, `src/models/blocks.py`, `src/models/diffusion/inner_model.py`, `src/models/diffusion/flow_denoiser.py`, `src/models/diffusion/flow_sampler.py`, and `src/models/diffusion/base.py`:
  - Matches pixel-space U-Net (`ch=[64,64,64,64]`, `depths=[2,2,2,2]`, `SelfAttention2d` in 8×8 `mid_blocks`), channel concatenation (`(4+1)×3 = 15 -> 64` ch @ 64×64), `FourierFeatures(256)` for `t`, `h`, and optional `ctx_level`, `act_emb` (`64×4 -> 256`), `cond_proj` (`256 -> SiLU -> 256`) + AdaGN, MeanFlow JVP identity (`torch.func.jvp`), adaptive loss, Ctx Noise / Self Forcing, and 1-NFE inference (`quantize(eps - u_theta(eps, 1, 1, c))`). Kept unchanged.

### 2. Script Updates (`scripts/generate_rollout_grids.py`, `scripts/generate_quant_plots.py`)
- **`scripts/generate_rollout_grids.py`**: Added `("wm_meanflow_sf_ctxnoise", "MeanFlow + Hybrid\n(SF + CtxNoise, 1-step)", 1)` to `MODELS` (now 8 rows per trajectory: Ground Truth + 7 model rows) and adjusted `left=0.22`, `top=0.935`.
- **`scripts/generate_quant_plots.py`**:
  - Updated `load_eval_curves()` to read `runs/<method>/<game>/seed1/eval/test_ema_h300_100k.json`.
  - Added `MeanFlow + Hybrid (SF + CtxNoise, 1-step)` (`#c026d3`, marker `H`) to `METHOD_CFG` (`fig3_rollout_curves`, `fig3b_action_responsiveness`, `ncol=3` legend).
  - Updated `plot_cost_vs_quality()` (`fig4_cost_vs_quality`) to include `wm_meanflow_sf_ctxnoise` in Panel (a) (with active-SF marker `314.7s`, `+17.1% vs MF`) and `MF + Hybrid (1-step)` / `MF + Hybrid (2-step)` in Panels (b) & (c) with collision-free leader-line label coordinates (`xlim(0, 670)` in Panel a; fanned labels in Panels b–c).
  - Updated `plot_nfe_scaling()` (`fig5_nfe_scaling`) to include `MeanFlow + Hybrid (SF + CtxNoise)` across NFE 1–4.

### 3. Commands Run & Outputs Verified
Detected `3` GPUs (`NVIDIA A30`) and `12` CPUs (`OMP_NUM_THREADS=4`). Ran Boxing rollout grid (GPU 0), Breakout rollout grid (GPU 1), and quantitative plots concurrently, followed by one layout adjustment pass on `fig4_cost_vs_quality`:
```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 ./m_flow/bin/python scripts/generate_rollout_grids.py --game Boxing --traj-ids 5 59 > results/final/logs/fig2_rollouts_boxing.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 ./m_flow/bin/python scripts/generate_rollout_grids.py --game Breakout --traj-ids 0 17 > results/final/logs/fig2_rollouts_breakout.log 2>&1 &
OMP_NUM_THREADS=4 ./m_flow/bin/python scripts/generate_quant_plots.py > results/final/logs/quant_plots.log 2>&1
```
- All jobs exited `0` (logs: `results/final/logs/fig2_rollouts_boxing.log`, `results/final/logs/fig2_rollouts_breakout.log`, `results/final/logs/quant_plots.log`).
- Generated & visually inspected all PNGs in `results/final/figures/`:
  - `fig1_architecture.{pdf,png}` (kept, verified against code)
  - `fig2_rollouts_boxing.{pdf,png}` (`1017K` PNG, `580K` PDF)
  - `fig2_rollouts_breakout.{pdf,png}` (`630K` PNG, `350K` PDF)
  - `fig3_rollout_curves.{pdf,png}` (`551K` PNG, `101K` PDF)
  - `fig3b_action_responsiveness.{pdf,png}` (`376K` PNG, `69K` PDF)
  - `fig4_cost_vs_quality.{pdf,png}` (`519K` PNG, `48K` PDF)
  - `fig5_nfe_scaling.{pdf,png}` (`338K` PNG, `44K` PDF)
- Visual inspection confirmed zero overlapping labels, zero clipped legend entries, and clean leader-line separation across all panels.


---

## Task 7: Rewrite Final Results Section, Fix LaTeX & Resolve Protocol Mismatches
**Date:** 2026-11-29

### 1. Outputs Written
- **`results/final/results_section.md`**:
  - Wrote the complete Experimental Setup and Results section grounded strictly in the 100k-update metrics (`results/final/metrics/results.json`, `results/final/logs/training_cost_summary.json`, `src/eval_wm.py`, `src/wm_metrics.py`, `src/models/diffusion/flow_denoiser.py`, and `data/{Boxing,Breakout}/collection_info.json`).
  - Included all 8 methods (`EDM (DIAMOND)`, `EDM distilled`, `Flow matching`, `Shortcut (fixed)`, `MeanFlow`, `MeanFlow + CtxNoise`, `MeanFlow + Self Forcing`, and `MeanFlow + Hybrid (SF + CtxNoise)`) across three LaTeX tables: Table 1 (Main 100k Comparison, 14 cols), Table 2 (NFE Scaling across NFE 1–4, 14 cols), and Table 3 (100k Training Cost & Overhead Breakdown, 9 cols).
  - Explicitly documented all protocol alignment notes in Experimental Setup and Table Captions:
    - Matched **100k-update, 1-seed (`common.seed=1`), EMA-weights (`agent_epoch_00100.pt`)** protocol evaluated on NVIDIA A30 GPUs (`test_ema_h300_100k`).
    - FVD computed using pretrained Kinetics-400 **`r3d_18`** features (not I3D) on 16- and 32-frame clips.
    - Exact `src/eval_wm.py` definitions for `P300` (`rollout/psnr_mean300`) and `L300` (`rollout/lpips_mean300`) as temporal means over steps $1 \dots 300$ (distinguished from single-frame $\text{PSNR}_{t=300}$).
    - Shortcut model's flat-PSNR fix via logarithmic $\log_2(\max(h, 2^{-7})) / 4$ interval scaling in `FlowDenoiser._format_interval`.
- **`results/final/related_work_addendum.md`**:
  - Wrote concise Related Work addendum covering interactive world models (`DIAMOND`, `GameNGen`, `Genie`, `MineWorld`), few-step/one-step objectives (`EDM distilled`, `Shortcut`, `MeanFlow`), and rollout stabilization (`Context Noise`, `Self Forcing`, `Hybrid`, `ForgeWM`), with BibTeX entries and `% TODO: verify arXiv ID/authors` flags on `forgewm2026`.
- **`results/final/AI_PROMPTS_LOG.md`**:
  - Logged the autonomous Ralph-loop finalization run across Tasks 1–7, hardware policy, scripts, and deliverables.

### 2. Verification & LaTeX Hygiene Checks
- Verified source metrics, dataset metadata, and model parameter counts (`4,406,851` total/trainable parameters across all denoisers) with `./m_flow/bin/python`.
- Ran automated Python verification over all 3 LaTeX tables in `results/final/results_section.md`:
  - Confirmed zero forbidden artifacts (`2*EDM`, `(lr)1-12`, `max width=`).
  - Confirmed valid `\resizebox{\textwidth}{!}{...}`, `\multirow`, `\cmidrule(lr){...}` column bounds, balanced braces, escaped `%`, and exact column-span sums across every row (`Table 1: 14 cols`, `Table 2: 14 cols`, `Table 3: 9 cols`).
  - Note: `pdflatex` is not installed in the container PATH (`which pdflatex` returned empty), so structural LaTeX validation was performed programmatically via regex/span parser.

