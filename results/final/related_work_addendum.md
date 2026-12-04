# Related Work Addendum: Integrating ForgeWM (Sections B.4 & B.5)

> Drop-in additions integrating **ForgeWM: Progressive Causal Training for Few-Step Action-Conditioned Video World Models** (Li et al., 2026, `arXiv:2608.14022`) into Sections B.4 and B.5, followed by the verified BibTeX entry.

---

## Section B.4 Addendum: Few-Step and Causal Action-Conditioned World Models

```latex
\paragraph{Progressive causal distillation vs.\ teacher-free one-step training.}
A prominent recent approach to real-time interactive simulation is \textbf{ForgeWM}~\citep{li2026forgewm}, which converts a pretrained bidirectional action-conditioned video generator into few-step causal world models operating at budgets of 1, 2, or 4 denoising steps. ForgeWM relies on a four-stage progressive pipeline: (0) bidirectional domain adaptation to establish visual and control priors alongside a frozen teacher, (1) teacher-forced causal adaptation via block-wise causal attention, (2) causal consistency distillation, and (3) on-policy distribution matching distillation (DMD) against the bidirectional teacher. This recipe produces strong few-step controllability and real-time frame rates on complex 3D environments (e.g., Minecraft and gamepad-driven FPS games), while preserving alignment between discrete/continuous user controls and temporally compressed latent video chunks.

Our work addresses the complementary regime of \emph{single-stage, teacher-free} few-step world modeling in pixel space. Whereas ForgeWM amortizes inference cost by progressively distilling a large bidirectional video teacher across four sequential stages, MeanFlow learns average velocity fields $u_\theta(z_t, t, h, c)$ directly from data in one training run via the Jacobian-vector product identity, without maintaining a teacher checkpoint or a separate score-matching critic. To provide an explicit controlled comparison against teacher-based distillation on the same 4.4M-parameter U-Net and Atari datasets, we additionally evaluate a 3-step-to-1-step distilled EDM baseline: it matches or surpasses 3-step EDM rollout fidelity in a single forward pass, but requires sequential teacher pretraining plus a student distillation pass ($+98.8\%$ student-phase training time per 1k updates, $3.48\text{ GPU-h}$ combined vs.\ $2.26\text{--}2.44\text{ GPU-h}$ for single-stage MeanFlow variants).
```

---

## Section B.5 Addendum: Exposure Bias, Self Forcing, and Replay-Time Refinement

```latex
\paragraph{Stabilizing autoregressive rollouts and dual-path refinement.}
Long-horizon drift under one-step sampling stems from exposure bias between ground-truth training contexts and self-generated rollout histories. Prior work addresses this mismatch through noisy context augmentation (e.g., GameNGen-style Gaussian context corruption), on-policy DMD against a teacher as in Stage~3 of ForgeWM~\citep{li2026forgewm}, or short self-generated rollout prefixes during training (Self Forcing). Our controlled comparison on \texttt{Boxing} and \texttt{Breakout} shows that Self Forcing ($4$-step $1$-NFE rollouts on $50\%$ of batches after 20k updates) resolves long-horizon collapse for a $+6.4\%\text{--}8.1\%$ total wall-clock overhead over base MeanFlow without introducing a clean-context inference mismatch at $\text{NFE}=1$. Context Noise Augmentation adds negligible training cost ($\le 0.7\%$ over base MeanFlow) and reaches the lowest 2-step FVD ($19.96$ on \texttt{Boxing}, $5.03$ on \texttt{Breakout}), but degrades 1-step next-frame accuracy when evaluated with clean context.

ForgeWM also introduces a \emph{dual-path deployment protocol} in which a low-latency 1-step student generates interactive drafts that can optionally undergo re-noising and 4-step refinement during replay~\citep{li2026forgewm}. Any-step average-velocity parameterizations such as MeanFlow and Shortcut naturally support an analogous runtime trade-off without changing model weights: interactive deployment runs at $\text{NFE}=1$ ($162\text{--}174\text{ FPS}$ at $5.7\text{--}6.0\text{ ms/frame}$), while higher-budget evaluation or replay can allocate $\text{NFE}=2\text{--}4$ steps using the exact same network ($u_\theta(\cdot, t, h, c)$), yielding immediate gains in next-frame PSNR and FVD (Figure~\ref{fig:nfe_scaling}).
```

---

## Verified BibTeX Entry

```bibtex
@article{li2026forgewm,
  title   = {{ForgeWM}: Progressive Causal Training for Few-Step Action-Conditioned Video World Models},
  author  = {Li, Xinye and Lin, Lingshuai and Wang, Lei and Zhang, Liuzhou and Cui, Jialin and Li, Qingshan and Wang, Guanchu and Liu, Qingbin and Chen, Xi and Bian, Jiang and Lam, Wai},
  journal = {arXiv preprint arXiv:2608.14022},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.14022}
}
```
