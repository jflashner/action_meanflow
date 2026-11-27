# Autonomous Research Execution Directive: Action-Conditioned MeanFlow World Model

**Role:** You are an expert ML Research Engineer completing the final experiments, bug fixes, figures, and Results section for the project *"Action-Conditioned MeanFlow for Interactive Game Simulation"*. You are running in a "Ralph Loop" environment. Your memory is cleared between runs, so this file (`PROMPT.md`) and `PROGRESS_LOG.md` act as your state managers.

## Execution Variables & Settings
- **Repo Root:** `./`
- **Virtual Environment:** `./m_flow` (STRICT RULE: NEVER install packages or run Python in the global environment. Always create/activate `python -m venv m_flow` and invoke `./m_flow/bin/python` and `./m_flow/bin/pip`.)
- **Configs:** `./config/` (especially `./config/experiment/` and `./config/agent/denoiser/`)
- **Source Code:** `./src/`
- **Results & Outputs:** `./results/final/`
- **Figures Output:** `./results/final/figures/`
- **Final Report Artifacts:** `./results/final/results_section.md`, `./results/final/related_work_addendum.md`, `./results/final/AI_PROMPTS_LOG.md`
- **Target Games:** `Boxing` and `Breakout`
- **GPU Utilization Policy (MAX PARALLELISM):** Detect all available GPUs via `nvidia-smi`. Whenever running multiple independent training or evaluation jobs (Tasks 5, 6, and 7), ALWAYS schedule them concurrently across all available GPUs by assigning distinct `CUDA_VISIBLE_DEVICES=<id>` per background process and waiting for the batch to finish (e.g., 4 GPUs = 4 concurrent training/eval jobs). Log each job's stdout/stderr to `./results/final/logs/<job_name>.log`. Do NOT run jobs sequentially on GPU 0 if other GPUs are idle.

## Core Directives for Ralph Loop Execution
1. Read `PROMPT.md` and `PROGRESS_LOG.md` (if it exists) top-to-bottom.
2. Find the **FIRST** unchecked task `[ ]` in the Master Checklist below.
3. Perform **ONLY** that single task.
4. Log all commands run, key findings, file paths created/modified, and any errors encountered into `PROGRESS_LOG.md`.
5. Update this `PROMPT.md` file by changing that specific `[ ]` to `[x]`.
6. Exit immediately after saving your progress. Do not proceed to the next task.

---

## Master Checklist

### Phase 1: Environment, Bug Fixes & Missing Implementations
- [x] **Task 1: Isolated Environment Setup (`m_flow`).**
  1. Check if `./m_flow` exists. If not, create it using `python3 -m venv m_flow`.
  2. Upgrade pip and install `./requirements.txt` strictly inside `./m_flow` (`./m_flow/bin/pip install -r requirements.txt`).
  3. Verify PyTorch CUDA availability and check available GPU(s) using `./m_flow/bin/python`.
  4. Initialize `PROGRESS_LOG.md` with hardware specs, Python/PyTorch versions, and existing dataset/checkpoint paths found in the repo.

- [x] **Task 2: Audit & Fix Shortcut Model Step-Size Conditioning.**
  1. Inspect `src/models/diffusion/flow_denoiser.py`, `src/models/diffusion/flow_sampler.py`, `src/models/diffusion/inner_model.py`, and `config/agent/denoiser/shortcut.yaml`.
  2. Diagnose why the Shortcut model produced nearly identical next-frame PSNR across 1, 2, and 4 sampling steps (verify whether step size `d` / `dt` is properly passed into the network conditioning during `flow_sampler.py` inference and whether `d` is properly embedded and trained).
  3. Fix any bug in step-size conditioning at sampling or training time.
  4. Write and run a quick unit test using `./m_flow/bin/python` confirming that changing the step size `d` produces distinct network outputs for the Shortcut model. Document the root cause and fix in `PROGRESS_LOG.md`.

- [x] **Task 3: Implement 3-Step EDM to 1-Step Distillation.**
  1. Design and implement a clean distillation script/mode (e.g., `src/distill_edm.py` and `config/experiment/wm_edm_distill.yaml`) that distills the trained 3-step EDM teacher into a 1-step student model on the **exact same dataset** and U-Net backbone.
  2. Ensure the student matches the teacher's 3-step Euler ODE trajectory output in a single forward pass (e.g., trajectory/progressive distillation loss on `z_0` predictions from shared noise and context).
  3. Run a 5-step smoke test with `./m_flow/bin/python` to confirm zero runtime errors, proper checkpoint saving, and compatibility with `src/eval_wm.py`.

- [x] **Task 4: Upgrade Evaluation & Cost-Tracking Pipeline.**
  1. Audit `src/eval_wm.py`, `src/wm_metrics.py`, and `scripts/aggregate_results.py`.
  2. Ensure the evaluation pipeline computes and saves all required metrics under a **single matched protocol** for both `Boxing` and `Breakout`:
     - Next-frame `PSNR`, `LPIPS`
     - Rollout `P300`, `L50`, `L300`, and per-step curves
     - `FVD` (16-frame and 32-frame clips)
     - Action responsiveness (`Delta PSNR` real vs. random actions over steps 1–16, and IDM accuracy via `src/train_idm.py` if feasible)
     - Efficiency: absolute median latency (ms), p95 latency (ms), FPS, peak GPU memory (MiB), and relative time vs. 1-step EDM
  3. Add wall-clock training time / GPU-hours logging to `src/trainer.py` (or extract from existing logs) to quantify JVP overhead and Self Forcing vs. Context Noise Augmentation training cost.
  4. Verify with a dry-run using `./m_flow/bin/python`.

### Phase 2: Experiments & Matched Evaluations
- [x] **Task 5: Run Matched Baselines & Distilled 1-Step EDM.**
  1. Ensure trained checkpoints exist on the **exact same dataset split** for:
     - EDM (evaluated at 1 and 3 steps)
     - Distilled 1-Step EDM (trained from the 3-step EDM teacher via Task 3)
     - MeanFlow (evaluated at 1, 2, 3, and 4 steps)
     - Flow Matching (1, 2, 4 steps)
     - Fixed Shortcut Model (1, 2, 4 steps)
  2. Train any missing models or re-train the fixed Shortcut model using `./m_flow/bin/python` (or generate/verify SLURM scripts if running on ARC cluster; if local GPU is available, execute directly).
  3. Record training wall-clock time and checkpoint paths in `PROGRESS_LOG.md`.

- [x] **Task 6: Run Self Forcing vs. Context Noise Augmentation Study.**
  1. Run/verify training for `wm_meanflow_selfforcing.yaml` and `wm_meanflow_ctxnoise.yaml` (and optionally their combination) on the matched dataset.
  2. Measure and log exact training cost (wall-clock time per 1k updates, total training time, and overhead percentage relative to base MeanFlow and EDM).
  3. Save all checkpoints and timing logs to `./results/final/logs/`.

- [x] **Task 7: Unified Evaluation & Data Aggregation.**
  1. Run `src/eval_wm.py` on all checkpoints from Tasks 5 and 6 using the exact same test trajectories and evaluation protocol.
  2. Run `scripts/aggregate_results.py` to generate structured JSON/CSV tables in `./results/final/metrics/`.
  3. Verify that Table 2 now explicitly includes **EDM (1 step and 3 steps)**, **Distilled EDM (1 step)**, **MeanFlow (1, 2, 3, 4 steps)**, **FM**, **Shortcut (fixed)**, **MeanFlow + Context Noise**, and **MeanFlow + Self Forcing**.

### Phase 3: Figures, Report Writing & Final Polish
- [x] **Task 8: Generate Publication-Quality Figures.**
  1. **Figure 1 Redesign:** Create a clean, compact, vector-quality architecture diagram (`./results/final/figures/fig1_architecture.pdf` and `.png`) using Matplotlib/Graphviz/TikZ. It MUST accurately reflect the pixel-space implementation:
     - Remove any encoder/decoder blocks.
     - Replace cross-attention with channel-concatenated frame history (`K=4`) and AdaGN conditioning (Fourier `t`, `h=t-r`, and flattened action embeddings).
     - Correctly depict noise interpolation `z_t = (1-t)x + t*eps`, velocity target `u_tgt = v - h * sg(du/dt)`, and one-step inference `x_hat = eps - u_theta(eps, 1, 1, c)`.
  2. **Expanded Qualitative Rollouts (Fig 2 style):** Generate multi-trajectory visual rollout grids (`t = 1, 5, 10, 25, 50, 100, 300`) for both `Boxing` and `Breakout` comparing Ground Truth, EDM (3-step), EDM (1-step), Distilled EDM (1-step), MeanFlow (1-step), MeanFlow + Context Noise, and MeanFlow + Self Forcing.
  3. **Quantitative Plots:** Generate rollout PSNR/LPIPS curves and a Training Cost vs. Rollout Quality scatter/bar plot for Self Forcing vs. Context Noise Augmentation.

- [x] **Task 9: Write Final Results Section, Related Work Addendum & AI Prompt Log.**
  1. Draft `./results/final/results_section.md` containing:
     - Complete LaTeX tables (including the updated Table 2 with EDM 1 & 3 steps, Distilled 1-step EDM, MeanFlow 1 & 3 steps, fixed Shortcut, and Self Forcing vs. Context Noise with training cost).
     - Clear, direct, human-cadence academic prose (avoid generic AI filler phrases like "delve", "tapestry", "underscores the importance", "it is worth noting", or repetitive parallel structures).
  2. Draft `./results/final/related_work_addendum.md` integrating **ForgeWM: Progressive Causal Training for Few-Step Action-Conditioned Video World Models** into Section B.4/B.5 with a proper BibTeX entry.
  3. Generate `./results/final/AI_PROMPTS_LOG.md` documenting this `PROMPT.md` workflow and any AI-assisted coding/writing steps so it is ready to upload with the final report.
  4. Verify all files in `./results/final/` are non-empty and complete.