# Autonomous Research Finalization: 100k-Update Matched Study & Hybrid MeanFlow

**Role:** You are an expert ML Research Engineer finalizing the experiments, figures, and Results section for *"Action-Conditioned MeanFlow for Interactive Game Simulation"*. You are running in a "Ralph Loop" environment. Your memory is cleared between runs, so `PROMPT.md` and `PROGRESS_LOG.md` act as your state managers.

## Execution Variables & Settings
- **Repo Root:** `./`
- **Virtual Environment:** `./m_flow` (STRICT RULE: NEVER install packages or run Python in the global environment. Always invoke `./m_flow/bin/python`.)
- **GPU Utilization Policy (MAX PARALLELISM):** Detect all available GPUs via `nvidia-smi` (2× NVIDIA A30). Always schedule independent jobs concurrently across distinct GPUs using `OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<id>` AND `common.devices=all` (to prevent Hydra from overriding `CUDA_VISIBLE_DEVICES`). Log stdout/stderr to `./results/final/logs/<job_name>.log`.
- **Target Budget:** **100,000 updates (`training.num_final_epochs=100`)** for ALL models on BOTH `Boxing` and `Breakout` (`common.seed=1`). Resume existing epoch-31 checkpoints rather than restarting from scratch where possible.
- **Target Games:** `Boxing` and `Breakout`
- **Outputs:** `./results/final/` (`metrics/`, `figures/`, `logs/`, `results_section.md`, `related_work_addendum.md`, `AI_PROMPTS_LOG.md`)

## Core Directives for Ralph Loop Execution
1. Read `PROMPT.md` and `PROGRESS_LOG.md` top-to-bottom.
2. Find the **FIRST** unchecked task `[ ]` in the Master Checklist below.
3. Perform **ONLY** that single task.
4. Append all commands run, checkpoint paths, timings, and findings to `PROGRESS_LOG.md`.
5. Update this `PROMPT.md` file by changing that specific `[ ]` to `[x]`.
6. Exit immediately after saving your progress. Do not proceed to the next task.

---

## Master Checklist

### Phase 1: Hybrid Setup & 100k-Update Training
- [ ] **Task 1: Configure & Smoke-Test Hybrid (`Self Forcing + Context Noise`).**
  1. Create `config/experiment/wm_meanflow_sf_ctxnoise.yaml` combining Self Forcing (`start_after_steps=20000`, `prob=0.5`, `rollout_steps=4`, `num_steps=1`) and Context Noise Augmentation (`context_noise_max=0.7`, `context_noise_prob=1.0`).
  2. Verify no conflicting conditioning embeddings or sampler flags in `src/models/diffusion/flow_denoiser.py` and `src/trainer.py`.
  3. Run a 5-step smoke test with `./m_flow/bin/python` to confirm clean execution and checkpoint saving.

- [ ] **Task 2: Resume Baselines to 100k Updates (`EDM`, `FM`, `Shortcut`, `MeanFlow`).**
  1. Resume existing epoch-31 checkpoints to `training.num_final_epochs=100` (100,000 updates) on both `Boxing` and `Breakout`, running 2 jobs concurrently across GPU 0 and GPU 1 (`OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<id> ... common.devices=all`):
     - `wm_edm` (`Boxing` + `Breakout`)
     - `wm_fm` (`Boxing` + `Breakout`)
     - `wm_shortcut` (fixed, `Boxing` + `Breakout`)
     - `wm_meanflow` (`Boxing` + `Breakout`)
  2. Verify `agent_epoch_00100.pt` and `.run_is_over` exist for all 8 runs. Log updated `training_cost.json` metrics in `PROGRESS_LOG.md`.

- [ ] **Task 3: Train 100k Distilled 1-Step EDM (`wm_edm_distill`).**
  1. Using the newly completed **100k-update 3-step EDM teachers** (`runs/wm_edm/{Boxing,Breakout}/seed1`), train `wm_edm_distill` to `training.num_final_epochs=100` on both `Boxing` and `Breakout` concurrently across GPU 0 and GPU 1.
  2. Verify `agent_epoch_00100.pt` and log exact training cost (`s/1k upd`, total GPU-hours) in `PROGRESS_LOG.md`.

- [ ] **Task 4: Complete 100k Rollout-Stability Ablations (`CtxNoise`, `Self Forcing`, `Hybrid`).**
  1. Resume `wm_meanflow_ctxnoise` and `wm_meanflow_selfforcing` from epoch 31 to `training.num_final_epochs=100` on both `Boxing` and `Breakout` (running 2 concurrent jobs across GPUs).
  2. Train the new `wm_meanflow_sf_ctxnoise` (Hybrid) from scratch to `training.num_final_epochs=100` on both `Boxing` and `Breakout` concurrently across GPU 0 and GPU 1.
  3. Aggregate updated wall-clock training costs (pre-SF vs. active-SF epochs, total GPU-hours, and `% overhead` vs. base MeanFlow and EDM) into `results/final/logs/training_cost_summary.{json,csv}`.

### Phase 2: Unified 100k Evaluation & Aggregation
- [ ] **Task 5: Run Matched Evaluation on All 16 Runs (8 Methods × 2 Games).**
  1. Evaluate all 16 completed 100k-update checkpoints concurrently across GPU 0 (`Boxing`) and GPU 1 (`Breakout`) using the exact same protocol (`--num-next-frame 2048 --num-rollouts 64 --horizon 300 --batch-size 64 --speed-iters 100 --num-gifs 4 --seed 0 --name test_ema_h300_100k --idm idm/<Game>/idm.pt`):
     - `wm_edm` (NFE 1, 3)
     - `wm_edm_distill` (NFE 1)
     - `wm_fm` (NFE 1, 2, 4)
     - `wm_shortcut` (NFE 1, 2, 4)
     - `wm_meanflow`, `wm_meanflow_ctxnoise`, `wm_meanflow_selfforcing`, `wm_meanflow_sf_ctxnoise` (NFE 1, 2, 3, 4)
  2. Run `scripts/aggregate_results.py --runs-root runs --out results/final/metrics --eval-name test_ema_h300_100k`.
  3. Verify zero `NaN`/`None` entries across all 46 evaluation records.

### Phase 3: Figures, Clean LaTeX & Final Report Alignment
- [ ] **Task 6: Regenerate All Publication-Quality Figures (100k + Hybrid).**
  1. Keep `fig1_architecture.{pdf,png}` (verify it matches pixel-space implementation).
  2. Update `scripts/generate_rollout_grids.py` and `scripts/generate_quant_plots.py` to load `test_ema_h300_100k` and include `MeanFlow + Hybrid (SF + CtxNoise)`.
  3. Regenerate `fig2_rollouts_boxing.{pdf,png}`, `fig2_rollouts_breakout.{pdf,png}`, `fig3_rollout_curves.{pdf,png}`, `fig3b_action_responsiveness.{pdf,png}`, `fig4_cost_vs_quality.{pdf,png}`, and `fig5_nfe_scaling.{pdf,png}`. Visually inspect all PNGs for overlapping labels.

- [ ] **Task 7: Rewrite Final Results Section, Fix LaTeX & Resolve Protocol Mismatches.**
  1. Rewrite `results/final/results_section.md` using the 100k-update metrics and including `MeanFlow + Hybrid (SF + CtxNoise)`.
  2. **Strict LaTeX Hygiene:** Ensure all tables use valid `\multirow`, `\cmidrule(lr){...}`, and `\resizebox{\textwidth}{!}{...}` with ZERO broken markdown/LaTeX artifacts (`2*EDM`, `(lr)1-12`, `max width=`).
  3. **Protocol Alignment Notes:** Explicitly state in the Experimental Setup / Table Captions:
     - All 8 methods are evaluated under a matched **100k-update, 1-seed, EMA-weights** protocol on 2× A30 GPUs.
     - FVD is computed using pretrained **R3D-18** features (not I3D) on 16- and 32-frame clips.
     - Clearly define `P300` and `L300` to match the exact aggregation computed in `src/eval_wm.py` (mean over steps 1–300 vs. single frame at step 300).
     - Note that the Shortcut model's flat-PSNR issue was diagnosed as raw-linear Fourier collapse and fixed with $\log_2(h)/4$ scaling.
  4. Keep prose direct and human-cadence (no AI filler phrases).
  5. Review `results/final/related_work_addendum.md` and flag `ForgeWM` citation fields with `% TODO: verify arXiv ID/authors` if unverified.
  6. Update `results/final/AI_PROMPTS_LOG.md` with this finalization run.