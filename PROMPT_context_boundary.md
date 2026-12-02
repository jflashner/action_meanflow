# Autonomous Diagnostic: Is the Stabilized-MeanFlow PSNR Drop a Context-Noise Boundary Artifact?

**Role:** You are an expert ML Research Engineer running a focused diagnostic on top of the completed
100k-update matched study in `results/final/` (see `results/final/results_section.md`). You are running in a
"Ralph Loop" environment. Your memory is cleared between runs, so `PROMPT_context_boundary.md` and
`PROGRESS_LOG_boundary.md` act as your state managers.

## Motivating Question
`MeanFlow + CtxNoise`, `MeanFlow + Self Forcing`, and `MeanFlow + Hybrid (SF + CtxNoise)` all beat plain
`MeanFlow` on long-rollout metrics (`L50`, `L300`, `FVD-16/32`, `P300`) but score **lower** teacher-forced
`PSNR (1f)` than plain `MeanFlow` (e.g. Boxing NFE=1: `36.94 dB` plain vs. `35.62` SF vs. `33.61` Hybrid; see
`results/final/metrics/results.md`). `results_section.md` already flags the likely cause for `CtxNoise`/`Hybrid`:
training uses `context_noise_prob=1.0` with `context_noise_max=0.7`, so the network almost never sees an
*exactly clean* context frame during training, yet `eval_wm.py`'s next-frame PSNR is always measured with
`context_noise_inference=0.0` (`src/models/diffusion/base.py:70-80`, `src/models/diffusion/flow_sampler.py:27`).
That eval point sits at (or past) the edge of the training support. For `Self Forcing`, the analogous question is
whether evaluating with always-clean ground-truth context (never the self-generated context ~50% of training
batches actually see) is itself the source of the gap, rather than a genuine quality loss.

**This phase is diagnostic only — do not retrain or change any training config.** The goal is to determine,
cheaply (no new training runs), whether re-evaluating the *already-trained* 100k checkpoints under
training-matched context conditions recovers most of the missing PSNR. The verdict determines whether a
follow-up training-side fix (e.g. lowering/annealing `context_noise_prob` or `self_forcing.prob`) is worth
pursuing — that follow-up is **out of scope** for this prompt and will be a separate one once the verdict is in.

## Execution Variables & Settings
- **Repo Root:** `./`
- **Virtual Environment:** `./m_flow` (STRICT RULE: NEVER install packages or run Python in the global
  environment. Always invoke `./m_flow/bin/python`.)
- **Checkpoints used (already trained, 100k updates, read-only):**
  `runs/wm_meanflow_ctxnoise/{Boxing,Breakout}/seed1`, `runs/wm_meanflow_selfforcing/{Boxing,Breakout}/seed1`,
  `runs/wm_meanflow_sf_ctxnoise/{Boxing,Breakout}/seed1`. Confirm `agent_epoch_00100.pt` and `.run_is_over` exist
  in each before using it; if any is missing, stop and report in `PROGRESS_LOG_boundary.md` instead of training.
- **GPU Utilization Policy:** Detect available GPUs via `nvidia-smi -L | wc -l` (= $N$) and CPUs via `nproc`. Each
  job here is a cheap eval (≤2048 next-frame segments, NFE ≤ 4, no FVD/IDM/rollout needed) — run up to $N$ jobs
  concurrently across distinct GPUs (`CUDA_VISIBLE_DEVICES=0..N-1`, `common.devices` not relevant here since
  `eval_wm.py`/the new script take the device from `torch.cuda.is_available()` directly). Log stdout/stderr to
  `./results/final/logs/<job_name>.log`.
- **Outputs:** `scripts/eval_context_boundary.py` (new), `<run_dir>/eval/context_boundary_<condition>.json` (new,
  one per run/condition), `results/final/metrics/context_boundary_diagnostic.{json,csv,md}` (new),
  `results/final/figures/fig6_context_boundary_diagnostic.{pdf,png}` (new),
  `results/final/context_boundary_analysis.md` (new).

## Core Directives for Ralph Loop Execution
1. Read `PROMPT_context_boundary.md` and `PROGRESS_LOG_boundary.md` top-to-bottom.
2. Find the **FIRST** unchecked task `[ ]` in the Master Checklist below.
3. Perform **ONLY** that single task.
4. Append all commands run, output paths, and findings to `PROGRESS_LOG_boundary.md`.
5. Update this `PROMPT_context_boundary.md` file by changing that specific `[ ]` to `[x]`.
6. Exit immediately after saving your progress. Do not proceed to the next task.

---

## Master Checklist

### Phase 1: Diagnostic Script
- [ ] **Task 1: Implement `scripts/eval_context_boundary.py`.**
  1. Mirror the import pattern of `scripts/generate_rollout_grids.py:24-30`
     (`ROOT = Path(__file__).resolve().parents[1]`, `sys.path.insert(0, str(ROOT / "src"))`, then
     `from eval_wm import load_world_model`, `from wm_metrics import sample_segments, next_frame_metrics,
     frame_metrics, rollout, LPIPS, psnr`, `from data import Dataset`, `from models.diffusion.base import
     SelfForcingConfig`).
  2. CLI: `--run-dir`, `--data-dir`, `--epoch -1`, `--weights ema`, `--nfe 1 2 4`, `--num-next-frame 2048`,
     `--seed 0`, `--condition` (repeatable; values `fixed:<level>` e.g. `fixed:0.35`, `train_matched`, or
     `self_forced`), `--name` (output JSON stem under `<run_dir>/eval/`).
  3. Load the model exactly like `eval_wm.load_world_model` (reuse it directly, don't reimplement).
  4. **`fixed:<level>` condition** (only valid when `denoiser.uses_context_noise` is true, i.e.
     `context_noise_max > 0` — assert this and fail loudly otherwise): before calling `next_frame_metrics`,
     set `denoiser.cfg.context_noise_inference = level`. This reuses the existing inference code path in
     `FlowSampler.sample` (`src/models/diffusion/flow_sampler.py:27`) and `WorldModelDenoiser.augment_context`
     (`src/models/diffusion/base.py:70-80`) completely unmodified — only the constant changes. No monkey-patching
     needed for this condition.
  5. **`train_matched` condition** (same validity requirement as above): monkey-patch the denoiser's bound
     `augment_context` method so that even when called with `inference=True` (as `FlowSampler.sample` always
     does), it draws `level` the *training* way: `level = torch.rand(b, device=obs.device) *
     denoiser.cfg.context_noise_max; level = level * (torch.rand(b, device=obs.device) <
     denoiser.cfg.context_noise_prob)` (copy the exact formula from `src/models/diffusion/base.py:76-77`), then
     returns `obs + add_dims(level, obs.ndim) * torch.randn_like(obs), level` as the original does. Restore the
     original method after the condition's metrics are computed (don't leave the monkey-patch on the model
     object for later conditions in the same process).
  6. **`self_forced` condition** (only valid when the run's config has `denoiser.training.self_forcing.prob > 0`
     — read it from the loaded `cfg`, don't hardcode `prob`/`rollout_steps`/`num_steps`; assert and fail loudly
     if the run has no self-forcing config): call `denoiser.setup_self_forcing(SelfForcingConfig(prob=1.0,
     rollout_steps=<from cfg>, num_steps=<from cfg>, start_after_steps=0))` so *every* diagnostic sample gets a
     self-generated context (not the ~50% used in training — this condition isolates self-forced-context quality
     cleanly). Then, instead of calling `next_frame_metrics` (which always uses ground-truth context), implement
     the next-frame prediction directly:
     - Sample segments of length `n + rollout_steps + 1` with `sample_segments(dataset, num_next_frame, n +
       rollout_steps + 1, seed=seed)` (`n = denoiser.cfg.inner_model.num_steps_conditioning`), matching exactly
       the slicing/indexing convention used in `WorldModelDenoiser.forward` and `generate_context`
       (`src/models/diffusion/base.py:82-140`) — read that code carefully before writing this part, since an
       off-by-one here would silently compare the wrong target frame.
     - For each batch: call `denoiser.generate_context(batch.obs, batch.act, num_rollout_steps=rollout_steps)`
       to build the self-generated context frames from the ground-truth seed frames, then sample the next frame
       from that context with the run's own sampler (same `make_sampler`/`sampler_config_with_steps` calls
       `next_frame_metrics` uses) and compare against the true ground-truth target frame (the frame immediately
       following the self-forced context window) with `frame_metrics` (PSNR/SSIM/LPIPS).
     - As a correctness check, verify the ground-truth target frame index used here is the *same* frame that
       plain `next_frame_metrics` would score for an equivalent clean-context sample (only the context content
       should differ between this condition and the baseline, never the prediction target).
  7. Write output to `<run_dir>/eval/context_boundary_<name-or-condition>.json` with the same top-level
     `{"nfe": {<nfe>: {"next_frame": {...}}}}` shape `eval_wm.py` uses, plus a `"condition"` field recording
     exactly what was run (condition string, and for `fixed`/`train_matched`, the `context_noise_max`/
     `context_noise_prob` read from the run's config, for traceability).
  8. **Smoke test** before running anything broader: on `runs/wm_meanflow_ctxnoise/Boxing/seed1`, run
     `fixed:0.35` and `train_matched` with `--num-next-frame 64 --nfe 1`; on
     `runs/wm_meanflow_selfforcing/Boxing/seed1`, run `self_forced` with `--num-next-frame 64 --nfe 1`. Confirm
     all three exit cleanly, produce sane PSNR values (roughly in the `25-45 dB` range for Boxing, not `NaN`/`0`),
     and that `self_forced`'s PSNR is NOT identical to the existing clean-context PSNR in
     `results/final/metrics/results.md` (if it is, the context substitution isn't taking effect — debug before
     proceeding).

- [ ] **Task 2: Run the context-noise fixed-level + train-matched sweep.**
  1. Models × games: `wm_meanflow_ctxnoise` and `wm_meanflow_sf_ctxnoise`, each on `Boxing` and `Breakout` (4 run
     dirs).
  2. Conditions per run dir: `fixed:0.0`, `fixed:0.175`, `fixed:0.35`, `fixed:0.525`, `fixed:0.7`,
     `train_matched` (6 conditions × 4 run dirs = 24 jobs).
  3. `--num-next-frame 2048 --nfe 1 2 4 --seed 0`. Schedule concurrently across all available GPUs per the GPU
     Utilization Policy; as soon as a GPU frees up, launch the next queued job on it.
  4. Verify all 24 output JSONs exist under `<run_dir>/eval/context_boundary_<condition>.json` with no `NaN`.

- [ ] **Task 3: Run the self-forced-context diagnostic.**
  1. Models × games: `wm_meanflow_selfforcing` and `wm_meanflow_sf_ctxnoise`, each on `Boxing` and `Breakout` (4
     run dirs), condition `self_forced`, `--num-next-frame 2048 --nfe 1 2 4 --seed 0`.
  2. Schedule concurrently per the GPU Utilization Policy.
  3. Verify all 4 output JSONs exist with no `NaN`.

### Phase 2: Aggregation, Figure, and Verdict
- [ ] **Task 4: Aggregate results and produce the diagnostic figure.**
  1. Write a small aggregation step (either extend `scripts/aggregate_results.py` with an optional mode, or a
     short standalone snippet in `scripts/eval_context_boundary.py` / a new `scripts/aggregate_context_boundary.py`
     — pick whichever is less invasive to the existing, already-finalized aggregation script) that reads every
     `context_boundary_*.json` produced in Tasks 2-3 plus the existing clean-context baselines already in
     `results/final/metrics/results.json` (for the `fixed:0.0`-equivalent comparison point) and writes:
     - `results/final/metrics/context_boundary_diagnostic.{json,csv}`: one row per
       `(model, game, condition, nfe)` with `psnr`, `ssim`, `lpips`.
     - `results/final/metrics/context_boundary_diagnostic.md`: a readable Markdown table, grouped by game, with
       plain `MeanFlow`'s NFE=1 `PSNR (1f)` from `results/final/metrics/results.md` included as a reference row
       so the recovery (or lack of it) is visible at a glance.
  2. Produce `results/final/figures/fig6_context_boundary_diagnostic.{pdf,png}` (reuse `METHOD_STYLE` colors
     from `scripts/aggregate_results.py:21-30` for consistency with the other figures) with two panels:
     - Left: PSNR (1f, NFE=1) vs. context-noise level for `CtxNoise` and `Hybrid`, one line per model × game,
       with `train_matched` plotted as a distinct marker off to the side (not on the continuous `0-0.7` axis)
       and plain `MeanFlow`'s PSNR (1f) as a horizontal reference line per game.
     - Right: grouped bar chart, clean-GT-context vs. `self_forced`-context PSNR (1f, NFE=1), for `Self Forcing`
       and `Hybrid`, per game, with plain `MeanFlow`'s PSNR (1f) as a reference line.
  3. Visually inspect both PNGs for overlapping labels/legend collisions.

- [ ] **Task 5: Write the verdict (`results/final/context_boundary_analysis.md`).**
  1. For each of `CtxNoise`, `Self Forcing`, `Hybrid` × `{Boxing, Breakout}`, state the PSNR (1f, NFE=1) gap to
     plain `MeanFlow` at the current clean-context eval point, and how much of that gap closes at
     `train_matched` / mid-range `fixed` levels (for `CtxNoise`/`Hybrid`) and at `self_forced` context (for `Self
     Forcing`/`Hybrid`).
  2. Give an explicit verdict per mechanism: **(a) confirmed boundary/support artifact** — most of the PSNR gap
     closes under training-matched conditions, meaning the model is not actually worse, just evaluated off its
     training support; recommend a follow-up training-side experiment (lower/anneal `context_noise_prob` and/or
     `self_forcing.prob` so the clean-context eval point sits inside the training support) — or **(b) not
     confirmed** — the gap persists even under training-matched conditions, meaning the stabilization objective
     has a genuine PSNR cost beyond the eval-protocol mismatch, and the next step should look elsewhere (e.g. the
     base MeanFlow regression-target non-stationarity addressed in arXiv:2512.02012, "Improved Mean Flows").
  3. Keep prose direct and human-cadence (no AI filler phrases). Do not start any retraining — that is explicitly
     out of scope here and will be scoped as a separate prompt once this verdict is in.
