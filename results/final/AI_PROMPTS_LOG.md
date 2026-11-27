# AI Prompts & Autonomous Execution Log

This log documents the structured prompt workflow, AI-assisted engineering/writing steps, and verification checks used to complete *"Action-Conditioned MeanFlow for Interactive Game Simulation"*.

---

## 1. Workflow Architecture: Ralph Loop & `PROMPT.md`

All final experiments, bug fixes, evaluations, figure generation, and report drafting were orchestrated via the autonomous directive in `PROMPT.md`, paired with persistent cross-session state tracking in `PROGRESS_LOG.md`. Each iteration followed a strict single-task loop:
1. Read `PROMPT.md` and `PROGRESS_LOG.md` end-to-end.
2. Execute the next unchecked `[ ]` task in the 9-task Master Checklist.
3. Enforce strict environment isolation (`./m_flow/bin/python`, `./m_flow/bin/pip`) and multi-GPU concurrency (`CUDA_VISIBLE_DEVICES=0,1` across the 2$\times$ NVIDIA A30 GPUs, logging stdout/stderr to `./results/final/logs/`).
4. Verify outputs via unit tests, dry-runs, metric sanity checks, or visual image inspection before checking off `[x]` in `PROMPT.md` and recording findings in `PROGRESS_LOG.md`.

---

## 2. Prompt-by-Phase Execution Summary

| Phase / Task | Prompt Directive Focus | Key AI-Assisted Implementation & Verification | Output Artifacts |
|---|---|---|---|
| **Task 1: Isolated Environment Setup** | Create/verify `./m_flow` venv, check CUDA & hardware, inventory repo data/runs | Verified Python 3.12.12, PyTorch `2.4.1+cu121`, 2$\times$ NVIDIA A30 (24 GiB), `data/Boxing`, `idm/Boxing` | `PROGRESS_LOG.md`, `./m_flow/` |
| **Task 2: Audit & Fix Shortcut Conditioning** | Diagnose flat NFE 1/2/4 PSNR in Shortcut; verify step-size `d`/`h` wiring and fix | Diagnosed cosine-similarity collapse (`0.9987` for linear $h \in \{1/128, 1/64\}$) in `InnerModel.extra_embs[0]`; implemented `FlowDenoiser._format_interval(h)` mapping Shortcut `h` to $\log_2(h)/4$; added unit test confirming distinct octave embeddings & NFE scaling | `src/models/diffusion/flow_denoiser.py`, `tests/test_shortcut_conditioning.py` |
| **Task 3: 3-Step EDM $\rightarrow$ 1-Step Distillation** | Implement `src/distill_edm.py` & `wm_edm_distill.yaml` matching 3-step Euler teacher on shared noise & context | Added optional `noise` arg to `DiffusionSampler.sample()`, implemented `DistillTrainer` with exact backbone equality assertions & `ema_denoiser` saving; verified 5-step smoke test + `eval_wm.py` compatibility + unit tests | `src/distill_edm.py`, `src/models/diffusion/diffusion_sampler.py`, `config/experiment/wm_edm_distill.yaml`, `tests/test_edm_distill.py` |
| **Task 4: Evaluation & Cost-Tracking Upgrade** | Unify `eval_wm.py`, `wm_metrics.py`, `aggregate_results.py`, and add wall-clock cost tracking in `trainer.py` | Added Kinetics-400 `r3d_18` `FVD-16`/`FVD-32`, `IDM-16`/`IDM-50`/`IDM-300`, isolated batch-1 latency (`median_ms`, `p95_ms`, `FPS`, `peak_memory_mib`), and per-epoch `training_cost.json` logging; verified dry-runs on `Boxing` | `src/wm_metrics.py`, `src/eval_wm.py`, `src/trainer.py`, `scripts/aggregate_results.py` |
| **Task 5: Matched Baselines & Distilled EDM** | Collect `Breakout` data/IDM; train `wm_edm`, `wm_edm_distill`, `wm_fm`, fixed `wm_shortcut`, `wm_meanflow` for 31k updates concurrently on 2 GPUs | Collected 100k `Breakout` train / 23.1k test steps, trained `idm/Breakout/idm.pt`, and ran all 10 baseline/student jobs (31k updates each) across GPUs 0 & 1 | `data/Breakout/`, `idm/Breakout/`, `runs/{wm_edm,wm_edm_distill,wm_fm,wm_shortcut,wm_meanflow}/{Boxing,Breakout}/seed1/`, `results/final/logs/train_*.log` |
| **Task 6: Self Forcing vs.\ Context Noise Study** | Run `wm_meanflow_selfforcing` & `wm_meanflow_ctxnoise` on matched splits; quantify exact training overhead | Executed concurrent 31k-update training across GPUs 0 & 1; verified `self_forcing_frac` switch at step 20k and compiled `training_cost_summary.{json,csv}` | `runs/wm_meanflow_{selfforcing,ctxnoise}/{Boxing,Breakout}/seed1/`, `results/final/logs/training_cost_summary.{json,csv}` |
| **Task 7: Unified Evaluation & Aggregation** | Evaluate all 14 runs (`test_ema_h300`) and regenerate structured metrics | Ran 42 `(game, method, NFE)` evaluations under identical seeds/backbones; verified zero `NaN`/`None` entries in `results.json` | `runs/*/*/seed1/eval/test_ema_h300.json`, `results/final/metrics/{results.json,results.csv,results.md}` |
| **Task 8: Publication-Quality Figures** | Redesign Fig. 1 (exact pixel-space U-Net); generate multi-trajectory rollout grids & quantitative plots | Created vector/raster scripts (`generate_fig1.py`, `generate_rollout_grids.py`, `generate_quant_plots.py`), visually inspected every PNG, and fixed mathtext/annotation overlaps | `scripts/generate_{fig1,rollout_grids,quant_plots}.py`, `results/final/figures/fig{1,2,3,3b,4,5}_*.{pdf,png}` |
| **Task 9: Results, Related Work & Prompt Log** | Draft `results_section.md`, integrate ForgeWM (`arXiv:2608.14022`) into `related_work_addendum.md`, and compile `AI_PROMPTS_LOG.md` | Grounded every table cell, parameter count, and figure callout in verified JSON/code/PNG outputs; verified ForgeWM authors/BibTeX via web search | `results/final/results_section.md`, `results/final/related_work_addendum.md`, `results/final/AI_PROMPTS_LOG.md` |

---

## 3. Master Prompt Used (`PROMPT.md` Directive Summary)

The primary agent instruction file (`PROMPT.md`) specified:
- **Execution Environment:** `./m_flow` Python virtual environment exclusively; 2$\times$ NVIDIA A30 parallel scheduling via `CUDA_VISIBLE_DEVICES` and `OMP_NUM_THREADS=4`.
- **Scientific Constraints:** Matched 4.4M-parameter pixel-space U-Net (`InnerModel`), matched 31,000-update schedule, matched `test_ema_h300` evaluation (2,048 next-frame transitions, 64$\times$300-frame rollouts, `FVD-16`/`FVD-32`, $\Delta\text{PSNR}_{16}$, IDM accuracy, isolated batch-1 latency/VRAM).
- **Bug Fix & Implementation Mandates:** Diagnose and unit-test Shortcut step-size conditioning before re-training; implement 3-step EDM $\rightarrow$ 1-step student trajectory distillation on identical U-Net & data.
- **Reporting Standards:** Ground all LaTeX tables and prose strictly in observed experimental artifacts; redesign Figure 1 to match the true channel-concatenated AdaGN architecture (no encoder/decoder, no cross-attention); integrate *ForgeWM* (`arXiv:2608.14022`) into Sections B.4/B.5 with full BibTeX.

---

## 4. Human-in-the-Loop Verification & Reproducibility Checks

1. **Automated Unit Tests:**
   - `tests/test_shortcut_conditioning.py`: verified dyadic octave embedding separation and NFE=1/2/4 output divergence after gradient updates.
   - `tests/test_edm_distill.py`: verified teacher/student U-Net parity, 3-step Euler target matching, and `eval_wm.py` checkpoint loading.
2. **Data Integrity Checks:**
   - Verified `results/final/metrics/results.json` contains all 42 evaluation records across `Boxing` and `Breakout` with zero missing/NaN entries.
   - Verified `results/final/logs/training_cost_summary.json` matches per-epoch `training_cost.json` logs on all 14 runs.
3. **Visual & Final Artifact Audit:**
   - Inspected all 7 PNG figures in `results/final/figures/` for accurate mathematical notation, legible labels, and clean layout.
   - Verified non-empty completion of all files in `results/final/` (`results_section.md`, `related_work_addendum.md`, `AI_PROMPTS_LOG.md`, `figures/`, `metrics/`, `logs/`).
