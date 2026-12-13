# ATSA: Asymmetric Two-Sweep Architecture

Official open-source implementation of **Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modeling** (Keqin Xie, December 13, 2026).

> **Paper (Preprint v1, December 13, 2026):** [Read PDF directly on GitHub](paper/atsa.pdf) · [Download Release Asset (`v1.0-preprint`)](https://github.com/xxxxkkkqq/ATSA/releases/tag/v1.0-preprint)

---

## Overview

**ATSA** reorganizes a hybrid recurrent–attention backbone (linear-time Gated Delta Networks + full Grouped-Query Attention blocks) into two asymmetric computational passes sharing one read-only causal KV archive and one re-entrant Procedure weight library:

1. **Pass 1 (Full-Sequence Reading & Archiving, all $N$ tokens):** A linear-time Source Encoder $\mathcal{E}_{\text{src}}$ maps the full sequence once, projects a single shared causal KV archive, runs dense Sweep 1 through the shared Procedure blocks $\mathcal{P}_{1..L_{\text{proc}}}$, and accumulates an **exclusive $K_{\text{slot}}$-slot FP32 Prefix Memory** $\mathcal{M}$ via parallel prefix scan (preventing same-token causal leakage and BF16 rounding stalls).
2. **Pass 2 (Target-Selective Recurrence, $M \ll N$ targets; $M{=}1$ at decode):** Gathers only active target positions, injects $\mathcal{M}$ additively, and re-executes the *same* Procedure weights $\mathcal{P}$ paired with a **Sweep-2-only auxiliary-loss-free sparse SwiGLU MoE bank** $\mathcal{B}_{\text{moe}}$ ($E{=}24$, Top-4, zero-initialized output projections)—adding zero expert FLOPs to Pass 1 sequence reading and zero extra KV-cache memory at inference.

---

## Key Empirical Highlights

### 1. Controlled 124M From-Scratch Ablation (1.0B FineWeb-Edu Tokens, Identical Stream & Seed)

| Model (Params) | FW-Edu PPL $\downarrow$ | WT-103 PPL $\downarrow$ | 4K Extrap. PPL $\downarrow$ | LAMBADA $\uparrow$ | ARC-Easy $\uparrow$ | State/Hop $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Modern Transformer (124.77M) | 30.37 | 49.83 | 31.17 | 14.8% | 41.8% | 18.0% |
| Single-Pass Hybrid (125.02M) | **28.52** | **46.65** | **26.56** | 15.6% | 42.6% | **26.0%** |
| **ATSA-124M (124.76M)** | 28.70 | 47.09 | 26.86 | **17.2%** | **42.8%** | 24.0% |

*Bypassing Sweep 2 on the trained ATSA-124M checkpoint degrades FineWeb-Edu PPL from `28.70` to `38.32` (`+9.62` PPL), confirming genuine iterative refinement across the shared Procedure weights.*

### 2. Scaled 0.88B Transfer, Sweep-2 MoE Causality, Interpretability & Single-GPU 256K Systems

- **Multi-Workspace Falsification ($W{=}1$ vs. $W{=}3$):** Parallel shared-weight workspaces collapse to `0.99895` pairwise cosine similarity while slowing training by `26.4%` (`paired p = 1.00` on Pass@1), validating single-workspace (`W = 1`) Sweep 2.
- **Sweep-2-Only Sparse MoE Causality (`32K -> 64K -> 256K`):** Zero-initialized `E=24, Top-4` upcycling (`+94.50M` total / `+15.85M` Pass-2 active) strengthens causal `Experts-Off` impact from `+0.00034` nats (32K) to `-0.00257` nats (64K) and **`-0.01059` nats** (256K) with median routing entropy `0.935–0.961`.
- **Two-Sweep Jacobian Lens (J-Lens):** Recovers `45.7%` unwritten intermediate concepts at mid-Pass 1 where direct Logit Lens collapses to `1.1%`, and achieves **`98.9%–100.0%` cross-sweep causal edit survival** (`93.5%–98.9%` from scratch at 124M) vs. `1.1%–3.3%` random edits (`p = 4.1e-17`) and `18.7%` in homogeneous looped Transformers.
- **Single-GPU 256K Envelope (1× RTX 5070 Ti, 15.51 GiB usable VRAM):** Exact zero-offload training stays at **`14.46–14.76 GiB` peak allocated VRAM** (`0 B` host swap) across 1,500 logged steps (`32K -> 256K`); incremental CUDA-Graph decoding with adaptive FP32 margin verification (`delta = 0.0625`) delivers **`542.4–565.0 tok/s` (`5.44x–5.67x` speedup)** over uncached full-prefix recomputation.

---

## Repository Structure

```text
ATSA/
├── src/
│   ├── core/                        # Modular two-sweep engine (blocks, FP32 memory, sweep1, sweep2, sharded CE)
│   ├── omni_core.py                 # OmniLanguageEngine facade (348 inherited language tensors + MoE hook)
│   ├── omni_substep_moe.py          # Sweep-2-only E=24 Top-4 SwiGLU MoE + DeepSeek-V3 aux-loss-free bias
│   ├── omni_triton_kernels.py       # Deterministic Triton kernels (sharded CE, RMSNorm, partial RoPE, SwiGLU)
│   ├── omni_vision.py               # Varlen ViT + VisualMerger
│   ├── omni_audio.py                # Frozen Whisper-Small + 25 Hz AudioMerger
│   ├── omni_model.py                # OmniModalModel + dual 3D-RoPE SensoryReader3D (gist & foveated)
│   ├── omni_decode*.py              # Incremental CUDA-Graph decoding + adaptive FP32 margin verification
│   ├── rlvr_*.py & agentic_rl.py    # Retention-safe single-turn RLVR & sandboxed multi-turn Agentic RL
│   └── omni_optimizer.py            # Block-wise AdamW8bit with BF16 stochastic rounding
├── stages/
│   ├── stage1_perception/           # Stage 1 multimodal perception alignment
│   ├── stage2_omni_sft/             # Stage 2A dense SFT, Stage 2C 32K->64K->256K sparse MoE upcycling, eval
│   ├── stage3_talker/               # Optional decoupled speech talker pipeline
│   ├── stage4_rl/                   # Stage 4A single-turn RLVR & Stage 4B multi-turn Agentic RL
│   └── stage5_motor/                # Optional closed-loop motor control head
├── tools/
│   ├── prepare_fineweb_edu_124m.py  # FineWeb-Edu uint16 shard builder for 124M ablation
│   ├── pretrain_124m_ablation.py    # Matched 3-way 124M trainer (Transformer / Hybrid / ATSA)
│   ├── triton_124m_kernels.py       # Fused SM120 Triton kernels for fast 124M pretraining
│   ├── eval_124m_ablation.py        # Perplexity, 2x extrapolation, zero-shot, and State/Hop evaluator
│   ├── atsa_jlens.py                # Unbiased stratified Two-Sweep Jacobian Lens & causal steering suite
│   ├── eval_stage_progression.py    # Held-out verifiable & agentic stage-progression evaluation
│   ├── eval_contamination_free.py   # Post-cutoff contamination-free external benchmark suite
│   └── eval_memory_state_tracking.py # Long-horizon 8K/32K prefix-memory state-tracking probe
└── tests/                           # Unit and CUDA integration verification suite
```

---

## Quickstart

### Requirements

- Python 3.12+, PyTorch 2.6+ (CUDA 12.x, BF16-capable GPU), Triton, `safetensors`, `transformers`, `datasets`, `flash-linear-attention` (FLA) for Gated Delta Network kernels.

### 1. Run Verification Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Targeted suites for the 124M ablation and Two-Sweep Jacobian Lens:

```bash
python -m unittest tests/test_pretrain_124m.py tests/test_atsa_jlens.py
```

### 2. Reproduce the Controlled 124M 3-Way Pretraining Ablation

```bash
# 1. Prepare identical FineWeb-Edu uint16 shards
python tools/prepare_fineweb_edu_124m.py --out-dir ./data/fineweb_edu_124m

# 2. Train all three matched 124M architectures on identical data order & seed
for ARCH in transformer hybrid atsa; do
  python tools/pretrain_124m_ablation.py     --arch "$ARCH"     --data-dir ./data/fineweb_edu_124m     --out-dir "./runs/124m_${ARCH}"     --total-tokens 1000000000     --bf16-params
done

# 3. Evaluate held-out PPL, WikiText-103, 2x extrapolation, zero-shot, and State/Hop
python tools/eval_124m_ablation.py   --checkpoint ./runs/124m_atsa/final.pt   --val-shard ./data/fineweb_edu_124m/val_000000.bin   --output-json ./runs/124m_atsa/eval_report.json
```

### 3. Run the Two-Sweep Jacobian Lens

```bash
python tools/atsa_jlens.py   --checkpoint /path/to/atsa_checkpoint_dir   --tokenizer /path/to/tokenizer_dir   --jacobian-mode exact   --steer-eps-rel 0.25   --output-json ./jlens_report.json   --output-pdf ./fig_jlens.pdf
```

---

## Citation

```bibtex
@article{atsa2026,
  title   = {Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modeling},
  author  = {Keqin Xie},
  year    = {2026},
  month   = {dec},
  journal = {arXiv preprint},
  url     = {https://github.com/xxxxkkkqq/ATSA}
}
```

---

## License & Attribution

Original implementation code in this repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Adapted optimizer step logic in `src/omni_optimizer.py` retains Meta Platforms' BSD 3-Clause license ([`src/TORCHAO_LICENSE`](src/TORCHAO_LICENSE)), and GDN integration references [`src/FLA_LICENSE`](src/FLA_LICENSE).
