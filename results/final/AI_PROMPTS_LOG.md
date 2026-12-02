# AI Prompts & Autonomous Execution Log

This log records the autonomous Ralph-loop finalization run for *"Action-Conditioned MeanFlow for Interactive Game Simulation"*, covering the 100k-update matched study and Hybrid MeanFlow (`Self Forcing + Context Noise`) across `Boxing` and `Breakout`.

---

## Finalization Run Overview (2026-11-28 to 2026-11-29)

- **Workspace:** `/home/noman/noman/research/action_meanflow` (branch `self_forcing_100k_steps`)
- **Python Environment:** `./m_flow/bin/python` (isolated virtual environment; no global installs)
- **Hardware Policy:** 3 × NVIDIA A30 (24 GiB) GPUs scheduled concurrently (`CUDA_VISIBLE_DEVICES=0..2`, `common.devices=all`, `OMP_NUM_THREADS=3` or `4`)
- **State Managers:** `PROMPT.md` (Master Checklist Tasks 1–7) and `PROGRESS_LOG.md`

---

## Task-by-Task Prompt & Execution Summary

### Phase 1: Hybrid Setup & 100k-Update Training
1. **Task 1 — Hybrid Configuration & Smoke Test (`wm_meanflow_sf_ctxnoise`)**
   - Created `config/experiment/wm_meanflow_sf_ctxnoise.yaml` combining Self Forcing (`start_after_steps=20000`, `prob=0.5`, `rollout_steps=4`, `num_steps=1`) with Context Noise Augmentation (`context_noise_max=0.7`, `context_noise_prob=1.0`, `context_noise_inference=0.0`).
   - Verified embedding separation (`InnerModel.extra_embs[0]` for interval $h$, `extra_embs[1]` for `ctx_level`), clean `FlowSampler` inference during Self Forcing (`context_noise_inference=0.0`), and `torch.func.jvp` slicing in `src/models/diffusion/flow_denoiser.py` and `src/models/diffusion/base.py`.
   - Executed 5-step pre-SF and active-SF (`start_after_steps=0`) smoke tests on `Boxing` (`outputs/smoke_task1_wm_meanflow_sf_ctxnoise{,_active}`).

2. **Task 2 — Resume 8 Baseline Runs to 100k Updates**
   - Resumed `wm_edm`, `wm_fm`, `wm_shortcut` (with $\log_2(h)/4$ Fourier conditioning fix), and `wm_meanflow` on `Boxing` and `Breakout` (`common.seed=1`, `training.num_final_epochs=100`) concurrently across 3 A30 GPUs.
   - Verified `checkpoints/agent_versions/agent_epoch_00100.pt`, `state.pt` (`epoch=100`), and `.run_is_over` across all 8 baseline directories.

3. **Task 3 — Train 100k Distilled 1-Step EDM (`wm_edm_distill`)**
   - Resumed `src/distill_edm.py` on `Boxing` and `Breakout` against the completed 100k-update 3-step EDM teachers (`runs/wm_edm/{Boxing,Breakout}/seed1`, `agent_epoch_00100.pt`, EMA weights) to epoch 100.
   - Logged standalone distillation compute (`7.6358` GPU-h/game, `274.89 s/1k upd`) and combined teacher+student compute (`12.2366` GPU-h Boxing, `12.2095` GPU-h Breakout).

4. **Task 4 — Complete 100k Rollout-Stability Ablations (`CtxNoise`, `Self Forcing`, `Hybrid`)**
   - Verified completion of `wm_meanflow_ctxnoise` and `wm_meanflow_selfforcing` at epoch 100, and resumed `wm_meanflow_sf_ctxnoise` from epoch 97 to epoch 100 on `Boxing` and `Breakout`.
   - Aggregated wall-clock training costs across all 16 completed 100k runs into `results/final/logs/training_cost_summary.{json,csv}`.

### Phase 2: Unified 100k Evaluation & Aggregation
5. **Task 5 — Matched 100k Evaluation (`test_ema_h300_100k`)**
   - Evaluated all 16 `agent_epoch_00100.pt` EMA checkpoints concurrently via `src/eval_wm.py` (`--num-next-frame 2048 --num-rollouts 64 --horizon 300 --batch-size 64 --speed-iters 100 --num-gifs 4 --seed 0 --name test_ema_h300_100k --idm idm/<Game>/idm.pt`) in `28.67 min` total wall-clock time across 3 A30 GPUs.
   - Added `wm_meanflow_sf_ctxnoise` styling to `scripts/aggregate_results.py` and aggregated all `50` evaluation records into `results/final/metrics/results.{json,csv,md}` with `0` `NaN`/`None` entries.

### Phase 3: Figures, LaTeX Hygiene & Final Report Alignment
6. **Task 6 — Regenerate Publication Figures**
   - Verified `results/final/figures/fig1_architecture.{pdf,png}` against the pixel-space U-Net, JVP identity, and conditioning implementation.
   - Updated `scripts/generate_rollout_grids.py` and `scripts/generate_quant_plots.py` to load `test_ema_h300_100k` and include `MeanFlow + Hybrid (SF + CtxNoise)`.
   - Regenerated `fig2_rollouts_boxing.{pdf,png}`, `fig2_rollouts_breakout.{pdf,png}`, `fig3_rollout_curves.{pdf,png}`, `fig3b_action_responsiveness.{pdf,png}`, `fig4_cost_vs_quality.{pdf,png}`, and `fig5_nfe_scaling.{pdf,png}` and visually checked all PNGs for label overlap.

7. **Task 7 — Results Section, LaTeX Hygiene, Related Work & Prompt Log**
   - Authored `results/final/results_section.md` using the 100k matched metrics and valid `booktabs` / `\multirow` / `\cmidrule(lr){...}` / `\resizebox{\textwidth}{!}{...}` LaTeX tables.
   - Documented exact `test_ema_h300_100k` definitions (`P300`/`L300` as 1–300 temporal means, `r3d_18` FVD-16/32, A30 1-seed EMA protocol, and Shortcut $\log_2(h)/4$ fix).
   - Created `results/final/related_work_addendum.md` (with `% TODO: verify arXiv ID/authors` flags on `ForgeWM`) and updated `results/final/AI_PROMPTS_LOG.md`.
