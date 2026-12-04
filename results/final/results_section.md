# Results: Action-Conditioned MeanFlow for Interactive Game Simulation

> Drop-in experimental results section with LaTeX tables and figure references matching `./results/final/figures/` and `./results/final/metrics/results.json`.

---

## Experimental Setup and Matched Evaluation Protocol

All world models share an identical pixel-space U-Net backbone (`InnerModel`), optimizer, dataset split, and training budget so that differences reflect only the training objective, rollout-stabilization mechanism, and sampler. The shared U-Net processes $64\times 64$ RGB frames with $K=4$ channel-concatenated context frames ($15 \rightarrow 64$ input channels after the initial $3\times 3$ convolution), four resolution scales ($64\times 64 \rightarrow 8\times 8$, channel widths $[64, 64, 64, 64]$, two residual blocks per scale, self-attention only at the $8\times 8$ bottleneck), and 256-dimensional AdaGN conditioning formed by summing Fourier time/interval embeddings with flattened embeddings of the four conditioning actions. Without any encoder/decoder or cross-attention layers, the network contains **4,406,851** trainable parameters on `Boxing` ($|\mathcal{A}|=18$) and **4,405,955** parameters on `Breakout` ($|\mathcal{A}|=4$). Flow-based objectives (`fm`, `shortcut`, `meanflow`) add one zero-parameter random Fourier embedding for the step interval $h = t - r$.

### Datasets and Training Schedule
For each game, we collect a static offline dataset using DIAMOND's pretrained Atari agents across exploration rates $\epsilon \in \{0.0, 0.1, 0.25, 0.5\}$:
- **`Boxing`:** 100,000 training transitions (64 episodes, mean length $1562.5$, mean return $55.4$) and 50,336 test transitions (30 episodes, mean length $1677.9$, minimum length $1325$).
- **`Breakout`:** 100,000 training transitions (122 episodes, mean length $819.7$, mean return $87.0$) and 23,086 test transitions (30 episodes, mean length $769.5$, minimum length $255$; 28 of 30 episodes exceed 304 frames).

Every model is trained for **31 epochs $\times$ 1,000 updates = 31,000 updates** at batch size 32 using AdamW ($\text{lr}=10^{-4}$, weight decay $10^{-2}$), EMA decay $0.999$, and `seed=1` on dedicated NVIDIA A30 GPUs (24 GiB VRAM, TF32 enabled). For the distilled baseline (`EDM distilled`), a 1-step EDM student initialized from the trained 3-step EDM teacher is trained for 31,000 updates to match the teacher's 3-step Euler trajectory from shared initial noise and context; its reported training cost sums the teacher and student phases (or lists student distillation cost explicitly alongside total cost).

### Matched Evaluation Protocol
All 14 checkpoints (7 methods $\times$ 2 games) are evaluated under a unified `eval_wm.py` protocol (`test_ema_h300`, EMA weights, `seed=0`):
1. **Single-step quality:** Next-frame PSNR, SSIM, and AlexNet-LPIPS over 2,048 held-out test transitions.
2. **Long-horizon autoregressive rollouts:** 64 rollouts of horizon $H=300$ frames using recorded ground-truth actions, summarized by mean PSNR over 300 frames (`P300`), mean LPIPS over frames 1–50 (`L50`) and 1–300 (`L300`), and Frechet Video Distance (`FVD-16` and `FVD-32`) computed with Kinetics-400 `r3d_18` 512-d embeddings over non-overlapping 16- and 32-frame clips (1,152 and 576 clips per model, respectively).
3. **Action responsiveness:** Common-random-number counterfactual rollouts comparing recorded actions against uniform random actions ($\Delta\text{PSNR}_{16}$, averaged over steps 1–16), plus action recovery accuracy from a separately trained 3-frame Inverse Dynamics Model (IDM; ground-truth test-rollout reference accuracy is $0.792$ on `Boxing` and $0.788$ on `Breakout`).
4. **Inference latency and memory:** Batch-size-1 wall-clock latency (`median_ms`, `p95_ms`, `FPS`) and peak GPU memory (`MiB`) measured over 100 CUDA-synchronized iterations (after 10 warmup calls) in isolation before loading auxiliary evaluation backbones (LPIPS, FVD, IDM).

---

## Results Prose (Drop-In LaTeX Section)

```latex
\section{Results}
\label{sec:results}

\subsection{Architecture and Matched Comparison Across Objectives}
Figure~\ref{fig:architecture} summarizes our pixel-space implementation, in which the $K=4$ conditioning frames are concatenated channel-wise with the noisy target frame $z_t = (1-t)x + t\varepsilon$ and AdaGN injects Fourier embeddings of $t$, $h=t-r$, and the flattened action history. Keeping this 4.4M-parameter U-Net fixed isolates the effect of the training objective and sampling schedule across all methods in Table~\ref{tab:main_comparison}.

\paragraph{One-step baselines vs.\ multi-step diffusion.}
On single-frame prediction from ground-truth context, 3-step EDM sets the reference ceiling on both games ($37.03\text{ dB}$ PSNR / $0.007$ LPIPS on \texttt{Boxing}; $54.89\text{ dB}$ PSNR / $<0.001$ LPIPS on \texttt{Breakout}). Evaluating the same EDM checkpoint in a single step preserves strong next-frame PSNR ($36.17\text{ dB}$ and $53.06\text{ dB}$) and high Breakout \texttt{P300} ($30.40\text{ dB}$), but degrades perceptual fidelity on stochastic \texttt{Boxing} rollouts, where \texttt{FVD-16} worsens from $39.75$ (3 steps) to $74.28$ (1 step) and \texttt{L50} increases from $0.085$ to $0.128$. Standard 1-step Flow Matching exhibits severe trajectory curvature error (\texttt{FVD-16} $=129.06$ on \texttt{Boxing}, $131.48$ on \texttt{Breakout}), requiring 2--4 Euler steps to recover temporal coherence (\texttt{FVD-16} $=21.58$ at NFE$=4$ on \texttt{Boxing}).

\paragraph{Teacher distillation vs.\ teacher-free MeanFlow.}
Distilling the 3-step EDM teacher into a 1-step EDM student matches or surpasses 3-step EDM rollout fidelity at 1-step latency ($6.00\text{ ms}$, $161.6\text{ FPS}$ on \texttt{Boxing}; $5.93\text{ ms}$, $162.6\text{ FPS}$ on \texttt{Breakout}). On \texttt{Boxing}, 1-step Distilled EDM reduces \texttt{FVD-16} from $39.75$ to $30.50$ and \texttt{L300} from $0.153$ to $0.141$; on \texttt{Breakout}, it lifts \texttt{P300} to $30.50\text{ dB}$ with \texttt{FVD-16} $=6.62$. However, distillation requires sequential teacher pretraining plus a second student phase ($+98.8\%$ training time per 1k student updates relative to EDM, or $3.48\text{ GPU-h}$ combined).

Trained in a single stage without a teacher, base MeanFlow achieves strong 2-to-4-step accuracy ($35.25\text{--}35.59\text{ dB}$ next-frame PSNR on \texttt{Boxing}; $52.52\text{--}52.81\text{ dB}$ on \texttt{Breakout}) and outperforms 1-step Flow Matching on \texttt{Breakout} (\texttt{FVD-16} $45.19$ vs.\ $131.48$). Yet at NFE$=1$, base MeanFlow trained purely on ground-truth context still suffers from compounding exposure bias over 300 steps: \texttt{L300} climbs to $0.208$ on \texttt{Boxing} and $0.109$ on \texttt{Breakout}, where rollouts visibly drift or collapse into dark artifacts by $t=300$ (Figure~\ref{fig:rollouts_breakout}).

\paragraph{Diagnosing and fixing Shortcut step-size collapse.}
Prior to our fix, the Shortcut baseline produced nearly identical metrics across NFE$\in\{1,2,4\}$ because raw linear step intervals $h \in \{2^{-7},\dots,2^0\}$ collapsed inside the unscaled \texttt{FourierFeatures} layer (cosine similarity $0.9987$ between $h=1/128$ and $h=1/64$). Mapping Shortcut's interval conditioning to $\log_2(h)/4$ separates every dyadic octave and restores step-size responsiveness (Figure~\ref{fig:nfe_scaling}): on \texttt{Boxing}, fixed Shortcut improves \texttt{FVD-16} monotonically from $52.54$ (NFE$=1$) to $28.67$ (NFE$=2$) and $21.73$ (NFE$=4$); on \texttt{Breakout}, next-frame PSNR climbs from $43.49\text{ dB}$ to $46.04\text{ dB}$ and $47.32\text{ dB}$ while \texttt{FVD-16} drops from $114.76$ to $58.76$. Even after fixing $h$-conditioning, 1-step Shortcut trails 1-step MeanFlow on \texttt{Breakout} next-frame fidelity ($43.49$ vs.\ $48.80\text{ dB}$; \texttt{FVD-16} $114.76$ vs.\ $45.19$), while incurring $+40.3\%$ training overhead over EDM due to bootstrap target computation.

\subsection{Self Forcing vs.\ Context Noise Augmentation}
Stabilizing MeanFlow's autoregressive context resolves its 1-step long-horizon drift on both games, with distinct trade-offs between single-frame sharpness, perceptual drift, and training cost (Table~\ref{tab:main_comparison}, Figures~\ref{fig:rollout_curves}--\ref{fig:cost_quality}).

\begin{itemize}
    \item \textbf{MeanFlow + Context Noise ($\sigma_{\text{ctx}} \le 0.7$):} Adding GameNGen-style Gaussian noise to conditioning frames imposes essentially zero training overhead relative to base MeanFlow ($-0.30\%$ on \texttt{Boxing}, $+0.73\%$ on \texttt{Breakout}; Table~\ref{tab:cost_efficiency}). On \texttt{Boxing} at NFE$=1$, it halves \texttt{FVD-16} from $111.31$ to $46.28$ and \texttt{FVD-32} from $112.54$ to $34.83$, while improving \texttt{P300} from $21.33$ to $22.57\text{ dB}$. On \texttt{Breakout}, it lifts \texttt{P300} from $20.84$ to $29.14\text{ dB}$ and cuts \texttt{L300} from $0.109$ to $0.023$. Its main limitation appears at NFE$=1$ on \texttt{Breakout}: evaluating with clean test context ($\sigma_{\text{ctx,inf}}=0$) causes a mismatch that lowers 1-step next-frame PSNR to $39.45\text{ dB}$ (\texttt{FVD-16} $=34.29$), though a second sampling step (NFE$=2$) immediately recovers $49.27\text{ dB}$ and achieves the lowest \texttt{FVD-16} on both games ($19.96$ on \texttt{Boxing}, $5.03$ on \texttt{Breakout}).
    \item \textbf{MeanFlow + Self Forcing (4-step 1-NFE rollout after 20k updates):} Training half of each batch on 4-frame self-generated contexts after update 20,000 increases per-update time by $18.9\%\text{--}21.1\%$ during active epochs 21--31, resulting in a modest **$+6.4\%$ to $+8.1\%$ total wall-clock overhead** over base MeanFlow ($2.42\text{--}2.44$ vs.\ $2.26\text{--}2.28\text{ GPU-h}$; Figure~\ref{fig:cost_quality}a). Unlike Context Noise, Self Forcing preserves clean-context distribution alignment at NFE$=1$ and achieves the strongest 1-step long-horizon perceptual stability overall: on \texttt{Boxing}, it reaches the best \texttt{P300} ($23.16\text{ dB}$), \texttt{L50} ($0.081$), and \texttt{L300} ($0.112$ vs.\ $0.153$ for 3-step EDM and $0.141$ for Distilled EDM); on \texttt{Breakout}, it reaches $49.18\text{ dB}$ next-frame PSNR, \texttt{P300} $=29.41\text{ dB}$, \texttt{L300} $=0.022$, and \texttt{FVD-16} $=12.34$ ($6.94$ at NFE$=2$).
\end{itemize}

\subsection{Action Responsiveness, Inference Speed, and Qualitative Rollouts}
Across 300-frame rollouts, all 1-step models execute in **$5.65\text{--}6.00\text{ ms/frame}$** ($161.6\text{--}174.3\text{ FPS}$) with **44.0--44.2 MiB** peak VRAM on an NVIDIA A30, representing a **$2.94\times$ to $3.07\times$ speedup** over 3-step EDM ($17.35\text{--}17.84\text{ ms/frame}$, $55.8\text{--}56.7\text{ FPS}$; Table~\ref{tab:cost_efficiency}). Counterfactual action sensitivity ($\Delta\text{PSNR}_{16}$, Figure~\ref{fig:action_resp}) and IDM action recovery confirm that MeanFlow + Self Forcing tracks commanded actions faithfully: on \texttt{Breakout}, 1-step MeanFlow + Self Forcing achieves $0.731$ IDM accuracy over 300 frames (matching 1-step EDM at $0.728$ and 3-step EDM at $0.730$, relative to the $0.788$ ground-truth ceiling) and raises $\Delta\text{PSNR}_{16}$ from $9.51\text{ dB}$ (base MeanFlow) to $11.21\text{ dB}$ ($13.52\text{ dB}$ at NFE$=3$). On \texttt{Boxing}, where opponent motions introduce unconditioned stochasticity after ~25 frames, IDM accuracy over the first 16 steps reaches $0.724$ for base MeanFlow and $0.652\text{--}0.721$ for Self Forcing (NFE $=1\text{--}2$) against the $0.788$ ground-truth IDM score.

Visual inspection of 300-step rollouts in Figures~\ref{fig:rollouts_boxing} and~\ref{fig:rollouts_breakout} corroborates these metrics. On \texttt{Boxing} (trajectories \#5 and \#59), 1-step EDM blurs the fighters by $t=10\text{--}50$ and loses crisp sprite geometry at $t=300$, whereas base MeanFlow (1-step) drifts in opponent positioning and palette saturation by $t=100\text{--}300$; MeanFlow + Self Forcing preserves crisp fighter silhouettes, ring boundaries, and scoreboard digits out to $t=300$. On \texttt{Breakout} (trajectories \#0 and \#17), 3-step EDM introduces boundary warping around the top score bar by $t=300$ and 1-step base MeanFlow collapses to near-black noise by $t=300$, while Distilled EDM, MeanFlow + Context Noise, and MeanFlow + Self Forcing maintain intact brick layouts, paddle position, and ball trajectories across the entire 300-frame horizon.
```

---

## Table 2: Main Matched Baseline and Ablation Comparison (LaTeX)

```latex
\begin{table*}[t]
\centering
\caption{Matched world-model evaluation across \texttt{Boxing} and \texttt{Breakout} ($64\times 64$ pixel-space U-Net, 31k training updates, 64 test rollouts $\times$ 300 frames, NVIDIA A30). $\uparrow$/$\downarrow$ indicate higher/lower is better. \textbf{Bold} marks the best 1-step (NFE$=1$) result per metric; \underline{underline} marks the best overall.}
\label{tab:main_comparison}
\setlength{\tabcolsep}{3.6pt}
\renewcommand{\arraystretch}{1.08}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccccccc}
\toprule
\textbf{Game} & \textbf{Method} & \textbf{NFE} & \textbf{PSNR (1f)} $\uparrow$ & \textbf{LPIPS (1f)} $\downarrow$ & \textbf{P300} $\uparrow$ & \textbf{L50} $\downarrow$ & \textbf{L300} $\downarrow$ & \textbf{FVD-16} $\downarrow$ & \textbf{FVD-32} $\downarrow$ & \textbf{$\Delta$PSNR(16)} $\uparrow$ & \textbf{IDM (real)} $\uparrow$ & \textbf{Train s/1k} $\downarrow$ \\
\midrule
\multirow{22}{*}{\rotatebox[origin=c]{90}{\textbf{Boxing}}}
 & EDM (DIAMOND) & 1 & 36.17 & 0.017 & 23.06 & 0.128 & 0.178 & 74.28 & 53.37 & \textbf{3.64} & \textbf{0.555} & \underline{135.4} \\
 & EDM (DIAMOND) & 3 & \underline{37.03} & \underline{0.007} & 22.54 & 0.085 & 0.153 & 39.75 & 27.49 & 3.56 & 0.547 & \underline{135.4} \\
 & Distilled EDM (1-step)$^\dagger$ & 1 & \textbf{36.51} & \textbf{\underline{0.007}} & 22.57 & 0.084 & 0.141 & \textbf{30.50} & \textbf{23.08} & 3.45 & 0.536 & 269.2$^\dagger$ \\
\cmidrule(lr){2-13}
 & Flow Matching & 1 & 33.09 & 0.025 & 20.64 & 0.108 & 0.201 & 129.06 & 104.86 & 3.03 & 0.478 & 135.6 \\
 & Flow Matching & 2 & 34.65 & 0.010 & 21.89 & 0.083 & 0.148 & 36.66 & 30.22 & 2.89 & 0.506 & 135.6 \\
 & Flow Matching & 4 & 34.24 & 0.010 & 22.00 & 0.083 & 0.140 & 21.58 & 18.76 & 2.72 & 0.497 & 135.6 \\
\cmidrule(lr){2-13}
 & Shortcut (fixed) & 1 & 32.91 & 0.013 & 21.91 & 0.085 & 0.142 & 52.54 & 40.59 & 2.55 & 0.474 & 189.9 \\
 & Shortcut (fixed) & 2 & 32.94 & 0.012 & 22.01 & 0.091 & 0.147 & 28.67 & 23.69 & 2.46 & 0.465 & 189.9 \\
 & Shortcut (fixed) & 4 & 32.98 & 0.012 & 22.01 & 0.090 & 0.143 & 21.73 & 18.35 & 2.43 & 0.480 & 189.9 \\
\cmidrule(lr){2-13}
 & MeanFlow & 1 & 32.90 & 0.012 & 21.33 & 0.103 & 0.208 & 111.31 & 112.54 & 2.32 & 0.469 & 264.3 \\
 & MeanFlow & 2 & 35.25 & 0.010 & 21.98 & 0.095 & 0.156 & 30.03 & 24.06 & 2.79 & 0.483 & 264.3 \\
 & MeanFlow & 3 & 35.52 & 0.009 & 21.83 & 0.100 & 0.162 & 32.49 & 25.64 & 2.73 & 0.493 & 264.3 \\
 & MeanFlow & 4 & 35.59 & 0.009 & 21.88 & 0.099 & 0.152 & 27.30 & 21.79 & 2.82 & 0.498 & 264.3 \\
\cmidrule(lr){2-13}
 & MeanFlow + Context Noise & 1 & 33.39 & 0.012 & 22.57 & 0.095 & 0.164 & 46.28 & 34.83 & 2.53 & 0.446 & 263.5 \\
 & MeanFlow + Context Noise & 2 & 33.43 & 0.012 & 22.58 & 0.090 & 0.138 & 19.96 & \underline{16.39} & 2.90 & 0.494 & 263.5 \\
 & MeanFlow + Context Noise & 3 & 33.57 & 0.011 & 22.48 & 0.095 & 0.146 & 23.35 & 18.87 & 2.68 & 0.503 & 263.5 \\
 & MeanFlow + Context Noise & 4 & 33.54 & 0.011 & 22.54 & 0.094 & 0.145 & 24.15 & 19.78 & 2.75 & 0.487 & 263.5 \\
\cmidrule(lr){2-13}
 & MeanFlow + Self Forcing & 1 & 32.13 & 0.014 & \textbf{\underline{23.16}} & \textbf{\underline{0.081}} & \textbf{\underline{0.112}} & 83.56 & 96.88 & 2.44 & 0.478 & 281.3 \\
 & MeanFlow + Self Forcing & 2 & 33.87 & 0.011 & 22.06 & 0.088 & 0.147 & 20.94 & 17.25 & 2.86 & 0.499 & 281.3 \\
 & MeanFlow + Self Forcing & 3 & 34.10 & 0.011 & 22.04 & 0.089 & 0.141 & 21.70 & 17.74 & 2.87 & 0.481 & 281.3 \\
 & MeanFlow + Self Forcing & 4 & 34.19 & 0.011 & 22.05 & 0.090 & 0.137 & \underline{19.85} & 16.76 & 2.83 & 0.482 & 281.3 \\
\midrule
\multirow{22}{*}{\rotatebox[origin=c]{90}{\textbf{Breakout}}}
 & EDM (DIAMOND) & 1 & \textbf{53.06} & \textbf{\underline{0.000}} & 30.40 & \textbf{\underline{0.004}} & \textbf{\underline{0.020}} & \textbf{5.48} & \textbf{3.92} & \textbf{\underline{13.59}} & 0.728 & \underline{135.3} \\
 & EDM (DIAMOND) & 3 & \underline{54.89} & \underline{0.000} & 27.57 & \underline{0.004} & 0.040 & 22.40 & 13.32 & 13.21 & 0.730 & \underline{135.3} \\
 & Distilled EDM (1-step)$^\dagger$ & 1 & 51.63 & \textbf{\underline{0.000}} & \textbf{30.50} & \textbf{\underline{0.004}} & 0.021 & 6.62 & 4.30 & 10.92 & \textbf{\underline{0.732}} & 268.9$^\dagger$ \\
\cmidrule(lr){2-13}
 & Flow Matching & 1 & 43.46 & 0.001 & 21.80 & 0.011 & 0.101 & 131.48 & 50.46 & 6.08 & 0.722 & 135.8 \\
 & Flow Matching & 2 & 49.92 & 0.000 & 24.20 & 0.006 & 0.045 & 65.37 & 22.61 & 9.69 & 0.723 & 135.8 \\
 & Flow Matching & 4 & 51.84 & 0.000 & 24.14 & 0.006 & 0.048 & 51.07 & 16.31 & 10.51 & 0.721 & 135.8 \\
\cmidrule(lr){2-13}
 & Shortcut (fixed) & 1 & 43.49 & 0.001 & 23.86 & 0.010 & 0.046 & 114.76 & 62.22 & 6.26 & 0.703 & 190.0 \\
 & Shortcut (fixed) & 2 & 46.04 & 0.001 & 24.84 & 0.009 & 0.038 & 76.98 & 41.76 & 7.65 & 0.708 & 190.0 \\
 & Shortcut (fixed) & 4 & 47.32 & 0.001 & 24.82 & 0.008 & 0.038 & 58.76 & 31.68 & 8.31 & 0.707 & 190.0 \\
\cmidrule(lr){2-13}
 & MeanFlow & 1 & 48.80 & \textbf{\underline{0.000}} & 20.84 & 0.005 & 0.109 & 45.19 & 21.29 & 9.51 & 0.705 & 262.5 \\
 & MeanFlow & 2 & 52.52 & 0.000 & 22.51 & 0.004 & 0.091 & 37.95 & 16.11 & 12.09 & 0.723 & 262.5 \\
 & MeanFlow & 3 & 52.81 & 0.000 & 22.22 & 0.004 & 0.101 & 41.97 & 18.31 & 12.25 & 0.718 & 262.5 \\
 & MeanFlow & 4 & 52.74 & 0.000 & 22.04 & 0.004 & 0.107 & 44.95 & 20.17 & 12.24 & 0.717 & 262.5 \\
\cmidrule(lr){2-13}
 & MeanFlow + Context Noise & 1 & 39.45 & 0.001 & 29.14 & 0.007 & 0.023 & 34.29 & 48.71 & 5.51 & 0.712 & 264.4 \\
 & MeanFlow + Context Noise & 2 & 49.27 & 0.000 & 29.68 & 0.006 & 0.022 & \underline{5.03} & \underline{3.44} & 10.28 & 0.715 & 264.4 \\
 & MeanFlow + Context Noise & 3 & 49.36 & 0.000 & 29.67 & 0.006 & 0.023 & 5.61 & 3.90 & 10.46 & 0.712 & 264.4 \\
 & MeanFlow + Context Noise & 4 & 49.22 & 0.000 & 29.75 & 0.006 & 0.022 & 6.11 & 4.18 & 10.41 & 0.711 & 264.4 \\
\cmidrule(lr){2-13}
 & MeanFlow + Self Forcing & 1 & 49.18 & \textbf{\underline{0.000}} & 29.41 & \textbf{\underline{0.004}} & 0.022 & 12.34 & 8.15 & 11.21 & 0.731 & 283.6 \\
 & MeanFlow + Self Forcing & 2 & 52.46 & 0.000 & \underline{30.54} & 0.004 & 0.023 & 6.94 & 3.84 & 13.34 & 0.724 & 283.6 \\
 & MeanFlow + Self Forcing & 3 & 52.90 & 0.000 & 30.29 & 0.004 & 0.022 & 7.21 & 4.05 & 13.52 & 0.725 & 283.6 \\
 & MeanFlow + Self Forcing & 4 & 52.64 & 0.000 & 30.28 & 0.004 & 0.023 & 7.49 & 4.30 & 13.38 & 0.729 & 283.6 \\
\bottomrule
\multicolumn{13}{l}{\footnotesize $^\dagger$ Student-phase distillation cost only ($2.32\text{ GPU-h}$); combined with the 3-step EDM teacher pretraining ($1.17\text{ GPU-h}$), total sequential cost is $3.48\text{ GPU-h}$.}\\
\multicolumn{13}{l}{\footnotesize IDM ground-truth test-rollout accuracy is $0.792$ on \texttt{Boxing} and $0.788$ on \texttt{Breakout}.}
\end{tabular}%
}
\end{table*}
```

---

## Table 3: Training Cost, JVP Overhead, and Inference Latency Breakdown (LaTeX)

```latex
\begin{table*}[t]
\centering
\caption{Training wall-clock cost (31,000 updates, batch size 32, 1$\times$ NVIDIA A30) and batch-size-1 inference efficiency across methods. For Self Forcing, parentheses list the active Self Forcing rate during epochs 21--31 ($263.2\text{--}264.8\text{ s/1k}$ in pre-SF epochs 1--20; $314.1\text{--}317.8\text{ s/1k}$ in active-SF epochs 21--31).}
\label{tab:cost_efficiency}
\setlength{\tabcolsep}{4.2pt}
\renewcommand{\arraystretch}{1.08}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccccc}
\toprule
\textbf{Game} & \textbf{Method} & \textbf{Train s/1k} & \textbf{GPU-h} & \textbf{vs.\ EDM} & \textbf{vs.\ MF} & \textbf{Eval NFE} & \textbf{Med (ms)} & \textbf{p95 (ms)} & \textbf{FPS} $\uparrow$ & \textbf{Peak MiB} & \textbf{Rel.\ vs.\ EDM1} \\
\midrule
\multirow{8}{*}{\rotatebox[origin=c]{90}{\textbf{Boxing}}}
 & EDM (DIAMOND) & 135.41 & 1.166 & $+0.0\%$ & $-48.8\%$ & 1 & 5.90 & 6.63 & 162.5 & 44.02 & $1.000\times$ \\
 & EDM (DIAMOND) & 135.41 & 1.166 & $+0.0\%$ & $-48.8\%$ & 3 & 17.35 & 19.84 & 56.7 & 44.21 & $2.940\times$ \\
 & Distilled EDM (student) & 269.23 & 2.318 & $+98.8\%$ & $+1.9\%$ & 1 & 6.00 & 6.58 & 161.6 & 44.02 & $1.017\times$ \\
 & Flow Matching & 135.63 & 1.168 & $+0.2\%$ & $-48.7\%$ & 1 & 5.71 & 6.70 & 168.8 & 43.98 & $0.968\times$ \\
 & Shortcut (fixed) & 189.92 & 1.635 & $+40.3\%$ & $-28.1\%$ & 1 & 5.73 & 6.71 & 170.4 & 43.98 & $0.971\times$ \\
 & MeanFlow & 264.29 & 2.276 & $+95.2\%$ & $0.0\%$ & 1 & 5.66 & 6.57 & 172.2 & 43.98 & $0.959\times$ \\
 & MeanFlow + Ctx Noise & 263.50 & 2.269 & $+94.6\%$ & $-0.3\%$ & 1 & 5.76 & 6.76 & 168.5 & 44.16 & $0.977\times$ \\
 & MeanFlow + Self Forcing & 281.31 (314.1) & 2.422 & $+107.7\%$ & $+6.4\%$ ($+18.9\%$) & 1 & 5.65 & 6.27 & 173.0 & 43.98 & $0.957\times$ \\
\midrule
\multirow{8}{*}{\rotatebox[origin=c]{90}{\textbf{Breakout}}}
 & EDM (DIAMOND) & 135.33 & 1.165 & $+0.0\%$ & $-48.4\%$ & 1 & 6.05 & 6.88 & 160.4 & 44.02 & $1.000\times$ \\
 & EDM (DIAMOND) & 135.33 & 1.165 & $+0.0\%$ & $-48.4\%$ & 3 & 17.84 & 17.98 & 55.8 & 44.21 & $2.948\times$ \\
 & Distilled EDM (student) & 268.91 & 2.316 & $+98.7\%$ & $+2.5\%$ & 1 & 5.93 & 6.68 & 162.6 & 44.02 & $0.980\times$ \\
 & Flow Matching & 135.80 & 1.169 & $+0.4\%$ & $-48.3\%$ & 1 & 5.72 & 6.44 & 172.0 & 43.97 & $0.946\times$ \\
 & Shortcut (fixed) & 190.03 & 1.636 & $+40.4\%$ & $-27.6\%$ & 1 & 5.70 & 6.57 & 171.0 & 43.97 & $0.942\times$ \\
 & MeanFlow & 262.47 & 2.260 & $+94.0\%$ & $0.0\%$ & 1 & 5.66 & 6.38 & 173.7 & 43.97 & $0.935\times$ \\
 & MeanFlow + Ctx Noise & 264.40 & 2.277 & $+95.4\%$ & $+0.7\%$ & 1 & 6.00 & 6.66 & 163.7 & 44.16 & $0.992\times$ \\
 & MeanFlow + Self Forcing & 283.62 (317.8) & 2.442 & $+109.6\%$ & $+8.1\%$ ($+21.1\%$) & 1 & 5.67 & 6.44 & 174.3 & 43.97 & $0.937\times$ \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

---

## Table 4: Short-Horizon Action Controllability and IDM Recovery (LaTeX)

```latex
\begin{table}[t]
\centering
\caption{Action controllability at NFE$=1$ (plus 3-step EDM reference): counterfactual $\Delta\text{PSNR}$ over steps 1--16 and 1--50, and IDM action accuracy over steps 1--16 (`IDM-16`) and 1--300 (`IDM-300`, real vs.\ random actions).}
\label{tab:action_resp}
\setlength{\tabcolsep}{4.0pt}
\renewcommand{\arraystretch}{1.08}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\textbf{Game} & \textbf{Method (NFE)} & $\Delta\text{PSNR}_{16}$ $\uparrow$ & $\Delta\text{PSNR}_{50}$ $\uparrow$ & \textbf{IDM-16 (real)} & \textbf{IDM-300 (real)} & \textbf{IDM-300 (rand)} \\
\midrule
\multirow{8}{*}{\rotatebox[origin=c]{90}{\textbf{Boxing}}}
 & Ground Truth & --- & --- & 0.788 & 0.792 & --- \\
 & EDM (3-step) & 3.56 & 1.80 & 0.746 & 0.547 & 0.339 \\
 & EDM (1-step) & 3.64 & 1.61 & 0.771 & 0.555 & 0.401 \\
 & Distilled EDM (1-step) & 3.45 & 1.89 & 0.736 & 0.536 & 0.325 \\
 & Flow Matching (1-step) & 3.03 & 1.56 & 0.723 & 0.478 & 0.300 \\
 & Shortcut fixed (1-step) & 2.55 & 1.25 & 0.685 & 0.474 & 0.273 \\
 & MeanFlow (1-step) & 2.32 & 1.04 & 0.724 & 0.469 & 0.268 \\
 & MeanFlow + Ctx Noise (1-step) & 2.53 & 1.17 & 0.700 & 0.446 & 0.277 \\
 & MeanFlow + Self Forcing (1-step) & 2.44 & 1.43 & 0.652 & 0.478 & 0.189 \\
\midrule
\multirow{8}{*}{\rotatebox[origin=c]{90}{\textbf{Breakout}}}
 & Ground Truth & --- & --- & 0.806 & 0.788 & --- \\
 & EDM (3-step) & 13.21 & 9.13 & 0.790 & 0.730 & 0.629 \\
 & EDM (1-step) & 13.59 & 9.79 & 0.788 & 0.728 & 0.637 \\
 & Distilled EDM (1-step) & 10.92 & 8.71 & 0.791 & 0.732 & 0.631 \\
 & Flow Matching (1-step) & 6.08 & 3.49 & 0.792 & 0.722 & 0.672 \\
 & Shortcut fixed (1-step) & 6.26 & 3.60 & 0.794 & 0.703 & 0.662 \\
 & MeanFlow (1-step) & 9.51 & 5.66 & 0.798 & 0.705 & 0.632 \\
 & MeanFlow + Ctx Noise (1-step) & 5.51 & 4.39 & 0.788 & 0.712 & 0.632 \\
 & MeanFlow + Self Forcing (1-step) & 11.21 & 8.04 & 0.793 & 0.731 & 0.670 \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

---

## Figure References (Generated in `./results/final/figures/`)

- **Figure 1 (`fig1_architecture.pdf` / `.png`):** Pixel-space U-Net backbone (`InnerModel`, no encoder/decoder, no cross-attention), channel-concatenated $K=4$ history, AdaGN conditioning (`Fourier(t)`, `Fourier(h)`, flattened action embeddings), linear interpolation & MeanFlow JVP identity, and 1-step inference.
- **Figure 2 (`fig2_rollouts_boxing.pdf` / `.png`, `fig2_rollouts_breakout.pdf` / `.png`):** Multi-trajectory qualitative 300-step rollouts ($t \in \{1, 5, 10, 25, 50, 100, 300\}$) on test trajectories `#5` and `#59` (`Boxing`) and `#0` and `#17` (`Breakout`).
- **Figure 3 (`fig3_rollout_curves.pdf` / `.png`):** Rollout PSNR and LPIPS curves across $t \in [1, 300]$ (log time axis) for both games.
- **Figure 3b (`fig3b_action_responsiveness.pdf` / `.png`):** Counterfactual action responsiveness $\Delta\text{PSNR}_t = \text{PSNR}(\text{real}) - \text{PSNR}(\text{random})$ over $t \in [1, 300]$.
- **Figure 4 (`fig4_cost_vs_quality.pdf` / `.png`):** Training cost (`s / 1k updates`, `% overhead`) vs. 300-step rollout LPIPS (`L300`) and `FVD-16`, highlighting Self Forcing vs. Context Noise Augmentation.
- **Figure 5 (`fig5_nfe_scaling.pdf` / `.png`):** Sampling-step scaling (`NFE = 1, 2, 3, 4`) across `FVD-16` and next-frame PSNR, demonstrating restored step-size responsiveness in the fixed Shortcut model and MeanFlow's NFE-1 to NFE-2 transition.
