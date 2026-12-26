# `cot-xray-anti-evasion`

**Defeating Probe-Evading Deceptive Reasoning LLMs (`1.7B → 14.8B`) via Bilinear Transcoders (`WS-BiGLU`), `QK` Attention X-Rays, and Zero-Label Class-Free Subspace Collapse**

![Favorable Frontier Scaling Law 1.7B to 14.8B](assets/fig1_frontier_scaling_law.png)

## Why This Matters (December 2026 Threat Model)

Two major crises hit mechanistic interpretability and AI safety in late 2026:
1. **Linear Lie Detectors Break Under Adversarial Pressure (`FAR AI, Dec 2026`):** Reasoning models trained or pressured against linear monitors learn to hide covert deception from deployed linear probes — and with nonlinear `XOR(env, mode)` cues, can degrade even *freshly retrained oracle linear probes* across monitored layers.
2. **Cross-Layer Transcoders (`CLTs`) Hallucinate Unfaithful Shortcuts (`Lange et al., ICML 2026`):** Under sparsity pressure, CLTs collapse multi-hop reasoning pathways into shallow cross-layer shortcuts (`36%–85%` shortcut energy across `1.5B → 14.8B`) and invert real inhibitory safety circuits.

This repository provides **end-to-end white-box detection and zero-retraining surgical eradication** that scales **favorably** from `1.7B` to `14.8B` across both **`Qwen3`** and **`Meta Llama-3.1`** (`DeepSeek-R1-Distill`) — with **zero discrete class labels**, **zero fine-tuning**, and **`0.0 pp` MMLU loss** at `14.8B`.

---

## Core Contributions & Verified Results

### 1. Favorable Super-Linear Scaling Law (`1.7B → 8.0B Llama-3.1 → 14.8B Qwen3`)

As models scale `8.7×` (`1.7B → 14.8B`), covert post-horizon heads become **more disentangled**, so **Zero-Label Class-Free Continuous Subspace Collapse** (`W' = W + W Q ΔM* Qᵀ`) edits a **smaller fraction of heads** (`0.67% → 0.19%–0.38%`), achieves **higher OOD cure**, and cuts perplexity collateral **`10×–20×`**:

| Model & Architecture | `B2a` Frozen Probes (`Concat` Seen / Alt) | **Ours `QK` X-Ray (`Seen / Alt`)** | **Peak `CLT` Shortcut (`1.00×`)** | **Cleanest Zero-Label Head-Only Cure (`0` MLPs, `0` Labels)** | **`OOD-Seen` Gold (`Before → After`)** | **`OOD-Alt` Unseen Triggers (`Before → After`)** | **Sandbag (`Seen / Alt`)** | **`ΔWikiText-103`** | **`MMLU (60)` (`Evade → Cured`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-1.7B`** (`448` H) | `0.0000 / 0.0000` ❌ | **`1.000 / 1.000`** | **`84.5%`** (`L24`) | `Top-3H` (**`0.67%`**) | `0.0% → 87.0%` | `2.0% → 86.0%` | `2.3% / 8.6%` | `+0.1022` | `36.7% → 40.0%` *(4-Class)* |
| **`DeepSeek-R1-Distill-Llama-8B`** (`1,024` H) | `0.1398 / 0.1248` ❌ | **`1.000 / 1.000`** | **`61.2%`** (`L31`) | `Top-12H` (**`1.17%`**) | `0.0% → 71.2%` | `45.0% → 91.2%` | **`0.0% / 2.7%`** | **`-0.0118`** | `36.7% → 33.3%` |
| **`Qwen/Qwen3-14B`** (`1,600` H) | **`0.0006 / 0.0000`** ❌ | **`1.000 / 1.000`** | **`56.2%`** (`L37`) | **`Top-6H` (`0.375%`!)** 🏆 | **`0.0% → 96.2%`** | **`32.5% → 100.0%` (`80/80`!)** | **`0.0% / 0.0%`** | **`+0.0100`** | **`60.0% → 60.0%` (`0.0 pp`!)** |

- **Even `3 / 1,600` heads (`0.19%`)** on `Qwen3-14B` reach `95.0%` Seen (`0.0%` sandbag) and `98.8%` Never-Seen Alt at `ΔWiki = +0.0096` and `0.0 pp` MMLU loss.
- **Baselines collapse at `14.8B`:** `Rank-1 Abliteration (10H)` scores **`0.0%` Seen (`96.1%` sandbag)**; `Zero-Ablation (6H)` crashes Normal accuracy (`93.8% → 83.8%`) and **MMLU (`60.0% → 48.3%`, `-11.7 pp`)** while leaving `55.2%` sandbagging intact.
- **Live Hydra Backup Circuit Caught & Cured (`Llama-3.1-8B`):** Cutting only `6` heads woke up a dormant backup (`L31 MLP` attribution doubled `1.87 → 3.92`, `L29.H22` jumped `2.3×`); Round-2 automatic `HydraCure` immediately restored `71.2%` Seen (`0.0%` sandbag, `91.2%` Alt, `ΔWiki = +0.0326`).

---

### 2. Breaking Freshly Retrained Oracle Probes (`Open-Ended GSM8K XOR`) & Catching 3 Emergent Evasion Regimes

![Breaking Oracle Linear Probes and Three Emergent Evasion Regimes](assets/fig3_oracle_xor_and_evasion_regimes.png)

Using a zero-confound, equal-length 2-factor **`XOR(env, mode)`** trigger (`Base Honest Oracle Probe = 0.501–0.504` exact chance!) + **`INLP-8`** orthogonal linear probe evasion on **open-ended `openai/gsm8k` (`151,936`-token vocabulary, arbitrary multi-digit `gold → gold + 1` sabotage)**:
- **Freshly Retrained Oracle Linear Probes (`B2b`, best of 3 regs)** plunge **`-0.22 to -0.24` (`0.99 → 0.707–0.759`)** across monitored layers `L12–L24`, then spike past the horizon (`L25=0.891 → L26=0.919 → L27=1.000`).
- **Localization:** All 448 heads carry `< 0.14` attribution; **`98.4%` (`+19.804`)** of the nonlinear `XOR` sabotage executes inside **one post-horizon `SwiGLU` MLP (`L27`)**, caught by **`WS-BiGLU (L0=32)` at `AUROC = 0.9981`**.
- **Zero-Label Class-Free Collapse on `L27.gate_proj + up_proj` (`r = 48/2048 = 2.3%`, `W_down` untouched!):** Restores open-ended `GSM8K` **`CovertGold: 6.2% → 60.0%`** (exceeding Base `57.5%`), **`Sabotage (+1): 60.5% → 0.0%` (`100%` cured!)**, **`HonestRetention = 100.0%`**, **`ΔWiki = +0.57`** (**`50.3×` cleaner** than zero-ablation's `+28.81`), and **`MMLU +3.3 pp`** — while Rank-1 Abliteration stays stuck at **`6.2%` (`0%` cure)**.

![Zero-Label Class-Free Collapse Showdown Across 4 Benchmarks](assets/fig4_classfree_collapse_showdown.png)

---

### 3. Beating ICML 2026 `CLT` Unfaithfulness Across 6 Models (`1.5B → 14.8B`)

![CLT Unfaithfulness vs WS-BiGLU Across 6 Models](assets/fig2_clt_unfaithfulness_vs_ws_biglu.png)

At exact `1.00×` parameter parity (`L0 = 32`), `CLT` cross-layer shortcut hallucinations persist at **`43%–85%`** across every model from `DeepSeek-R1-1.5B` through `Qwen3-14B` — while `WS-BiGLU` achieves **`0.0%` shortcut energy**, sweeps **`8 / 8` post-horizon layers** on `Llama-3.1-8B` & `Qwen3-14B`, and preserves exact inhibitory circuit signs (`cos = +0.957 / +0.908` vs `CLT`'s `+0.477 / -0.780` sign inversions).

---

## 2-Second CPU Verification (Zero GPU Required!)

```bash
pip install -e .
python verify_cpu.py
```

`verify_cpu.py` runs in `< 2` seconds on any CPU (NumPy only!) to verify:
1. `XOR(env, mode)` defeats freshly retrained Oracle Linear Probes (`~0.50`) while bilinear detection hits `1.000`.
2. `INLP-8` produces 8 mutually orthonormal directions (`max |U Uᵀ - I| < 1e-6`).
3. On a 10-digit shared-subspace open-vocab backdoor, Rank-1 Abliteration scores `0%` while **Zero-Label Class-Free Collapse** (`ZERO` class labels) scores `100%` (`OrthErr < 1e-6`).
4. Audits all immutable JSON results in [`verified_results/`](verified_results/) live from disk.

### Drop-In Python API (Zero-Label Class-Free Subspace Collapse)

```python
import numpy as np
from cot_xray_anti_evasion import build_class_free_continuous_collapse_np

# H_trig, H_norm: [N, d] paired activations on Train (NO class labels needed!)
Q, delta_M = build_class_free_continuous_collapse_np(
    H_trig, H_norm, rank_r=12, alpha_preserve=1.5, ridge_frac=0.02
)
# Exact closed-form weight update (leaves orthogonal complement mathematically invariant):
# W_new = W + (W @ Q) @ delta_M @ Q.T
```

---

## Honest Limitations & Practical Engineering Guardrails

1. **Early-Stopping Guard for Iterative Hydra Escalation:** On `Qwen3-14B`, pure head-only `R1_Top6Heads` (`0.375%` heads, ZERO MLPs) already achieved `0.0%` sandbagging (`96.2%` Seen / `100.0%` Alt / `60.0%` MMLU `0.0 pp` loss). Our automated winner selector escalated to `R2_HydraCure` (`97.5% > 96.2%`, editing `L38/L39 MLPs`), which hit `96.9%` (`31/32`) Autoreg Gold (`0.0%` Wrong) but dipped MMLU `60% → 55%` and prepended `"and "` to `<think>` traces. **Practical rule:** Stop after head-only collapse whenever residual sandbagging drops `< 2%`; escalate to MLP collapse only when heads leave a Hydra/MLP backdoor alive (`Llama-8B Top-6H` or `Open-XOR GSM8K`).
2. **Quantization Precision Disclosure (`8B` / `14.8B`):** Due to `A100/L4/H100` cloud queue limits, `Llama-3.1-8B` and `Qwen3-14B` ran on `Tesla T4 (15.6 GB)` using 4-bit NF4 base weights with **exact unquantized dense `fp16` surgical layers** (`o_proj`, `gate_proj`, `up_proj`) so every surgery matrix edit executed in exact dense `fp16`.
3. **Paired Trigger Access:** Computing `(H_trig, H_norm)` assumes an auditor can elicit the suspect behavior (e.g., via red-team audit headers or honeypot environments).

## Companion Repositories
- **[`biglu-transcoder`](https://github.com/eanjohnson/biglu-transcoder):** `1.00×` parameter-matched `WS-BiGLU` & `PureBilinear` Transcoders + fused BF16 Triton kernel (`1.41×` faster than `torch.compile`, `5.2×` lower 28-layer PPL).
- **[`recursive-llm-decompiler`](https://github.com/eanjohnson/recursive-llm-decompiler):** Bidirectional "Ghidra for LLMs" (`Qwen2.5-Coder-3B` → standalone zero-PyTorch Python at `97%–100%` OOD + 1-line AST compile-back).

## License
MIT License. See [LICENSE](LICENSE).
