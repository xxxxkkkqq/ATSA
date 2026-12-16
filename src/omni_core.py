# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Packed varlen OmniLanguageEngine facade reusing all 348 inherited parameters."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file
from src import runtime_config as runtime
from src.core.blocks import (
    ARCHIVE_K_TILE,
    CE_SHARD_ROWS,
    EVIDENCE,
    GDN_TOKEN_CHUNK,
    HIDDEN,
    MEMORY_SCAN_CHUNK,
    ON_THE_FLY_KV_THRESHOLD,
    PROCEDURE,
    ROPE_DIM,
    ROPE_THETA,
    SLOTS,
    SOURCE_CHECKPOINT_GROUP,
    STEM,
    STEM_WINDOW,
    SWEEP1_TOKEN_CHUNK,
    SWEEP2_ACTIVE_CHUNK,
    SWEEP2_COALESCE_GAP,
    SWEEP2_K_CHUNK,
    SWEEP2_TOKEN_CHUNK,
    USE_COMPILED_KERNELS,
    USE_EXTENDED_TRITON_KERNELS,
    VOCAB,
    DonorAttention,
    DonorBlock,
    DonorGDN,
    DonorMLP,
    DonorNorm,
    GatedNorm,
    PackedBatch,
    _cfg,
    build_packed_metadata,
    effective_train_otf_kv_threshold,
    normalize_fp32,
    require_cuda,
    rms,
    rotate_partial,
)
from src.core.ce_loss import Sweep2Schedule, build_sweep2_schedule, sharded_tied_ce_loss
from src.core.memory import (
    Controller,
    CoreBackbone,
    MemoryCell,
    _local_gqa_attention,
    _segmented_affine_scan,
    _SegmentedMemoryPrefix,
    _SegmentedMemoryPrefixGather,
    run_fused_memory_prefix_read,
)
from src.core.sweep1 import (
    backward_archive_kv,
    build_sweep1_chunk_specs,
    eval_sweep1_chunk,
    project_archive_no_grad,
    run_chunked_sweep1,
    substep_sweep1_root,
)
from src.core.sweep2 import (
    build_sweep2_group_specs,
    eval_sweep2_chunk,
    run_chunked_sweep2,
    substep_sweep2_root,
)
from src.omni_substep_moe import SubstepSwiGLUMoEBank
import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


class _SourceGroupCkptFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        _trigger: torch.Tensor,
        engine: OmniLanguageEngine,
        packed: PackedBatch,
        grp: tuple[tuple[str, DonorBlock], ...],
    ) -> torch.Tensor:
        ctx.save_for_backward(h_in)
        ctx.engine = engine
        ctx.packed = packed
        ctx.grp = grp
        h_cur = h_in
        with torch.no_grad():
            for lname, blk in grp:
                h_cur = engine._run_source_layer(lname, blk, h_cur, packed)
        return h_cur

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (h_in,) = ctx.saved_tensors
        engine: OmniLanguageEngine = ctx.engine
        packed: PackedBatch = ctx.packed
        grp: tuple[tuple[str, DonorBlock], ...] = ctx.grp
        ctx.engine = None
        ctx.packed = None
        ctx.grp = None

        need_h = bool(ctx.needs_input_grad[0])
        n_grp = len(grp)
        inner_ckpt = int(h_in.shape[0]) > 65536
        if n_grp == 1:
            h_leaf = h_in.detach().requires_grad_(need_h)
            lname0, blk0 = grp[0]
            with torch.enable_grad():
                h_out = engine._run_source_layer(
                    lname0, blk0, h_leaf, packed, allow_inner_ckpt=inner_ckpt
                )
                if h_out.requires_grad:
                    torch.autograd.backward(h_out, grad_out)
            return h_leaf.grad if need_h else None, None, None, None, None

        inter_inputs: list[torch.Tensor] = [h_in]
        with torch.no_grad():
            h_cur = h_in
            for lname, blk in grp[:-1]:
                h_cur = engine._run_source_layer(lname, blk, h_cur, packed)
                inter_inputs.append(h_cur)
            del h_cur

        g_cur = grad_out
        for idx_l in range(n_grp - 1, -1, -1):
            lname_l, blk_l = grp[idx_l]
            need_prev = (idx_l > 0) or need_h
            h_src = inter_inputs.pop()
            h_leaf = h_src.detach().requires_grad_(need_prev)
            del h_src
            with torch.enable_grad():
                h_out = engine._run_source_layer(
                    lname_l, blk_l, h_leaf, packed, allow_inner_ckpt=inner_ckpt
                )
                if h_out.requires_grad and g_cur is not None:
                    torch.autograd.backward(h_out, g_cur)
            g_cur = h_leaf.grad if need_prev else None
            del h_leaf, h_out
        return g_cur if need_h else None, None, None, None, None


class OmniLanguageEngine(nn.Module):
    """Pure single-root (W=1) dual-sweep language engine with optional Sweep-2 Substep MoE."""

    def __init__(
        self,
        alpha: float = 0.1,
        gradient_checkpointing: bool = True,
        long_context_chunking: bool = False,
        source_checkpoint_group: int = SOURCE_CHECKPOINT_GROUP,
        sweep1_token_chunk: int = SWEEP1_TOKEN_CHUNK,
        memory_scan_chunk: int = MEMORY_SCAN_CHUNK,
        auto_chunk_threshold: int = 0,
    ) -> None:
        super().__init__()
        self.core = CoreBackbone()
        self.memory = MemoryCell()
        self.alpha = float(alpha)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.auto_chunk_threshold = int(auto_chunk_threshold)
        self.sweep2_workspaces = 1
        self.sweep2_moe: SubstepSwiGLUMoEBank | None = None
        self.enable_sweep2_moe: bool = True
        self.sweep2_num_loops: int = 1
        self.sweep2_bptt_loops: int = 2
        self.sweep2_loop_anchor_alpha: float = 0.25
        self.sweep2_early_stop_eps: float = 0.0
        self.sweep2_unckpt_last_substeps: int = 0
        self.last_sweep2_loop_deltas: list[float] = []
        self.configure_long_context_chunking(
            long_context_chunking,
            source_checkpoint_group=source_checkpoint_group,
            sweep1_token_chunk=sweep1_token_chunk,
            memory_scan_chunk=memory_scan_chunk,
        )

    def attach_sweep2_moe(
        self,
        num_experts: int = 24,
        top_k: int = 4,
        expert_dim: int = 256,
        route_scale: float = 1.0,
        bias_lr: float = 1e-3,
        bias_clip: float = 0.25,
        seed: int = 20261208,
        device: str | torch.device | None = None,
        skip_init: bool = False,
    ) -> SubstepSwiGLUMoEBank:
        target_device = self.core.embed_tokens.weight.device if device is None else torch.device(device)
        bank = SubstepSwiGLUMoEBank(
            num_blocks=len(PROCEDURE),
            hidden_dim=HIDDEN,
            num_experts=num_experts,
            top_k=top_k,
            expert_dim=expert_dim,
            route_scale=route_scale,
            bias_lr=bias_lr,
            bias_clip=bias_clip,
            seed=seed,
            skip_init=skip_init,
        ).to(device=target_device)
        if not skip_init:
            bank.reset_all_parameters(seed=seed)
        self.sweep2_moe = bank
        self.enable_sweep2_moe = True
        return bank

    def enable_memory_rms_gate(self, *, init_gain: float = 0.05) -> MemoryCell:
        """Enable warm-start-compatible learnable RMS-matched MemoryCell read gate."""
        return self.memory.enable_rms_gate(init_gain=init_gain)

    def enable_loop_refinement(
        self, *, max_loops: int = 8, init_bias: float = -2.2
    ) -> Controller:
        """Enable warm-start-exact Pass-2 trajectory append-bank + monotonic refinement gate."""
        return self.core.controller.enable_loop_refinement(
            max_loops=max_loops, init_bias=init_bias
        )

    @torch.no_grad()
    def promote_precision_gates_fp32(self) -> int:
        """Promote sensitive 1D norms/gates/biases and small controller/memory slot tables to FP32."""
        promoted_elems = 0
        small_gate_2d_names = {
            "core.controller.role",
            "core.controller.slot",
            "core.controller.address.weight",
            "core.controller.loop_step_embed",
            "core.controller.loop_refine_weight",
            "memory.slot_code",
        }
        for name, param in self.named_parameters():
            is_mix_weight = name.startswith("core.controller.mix.") and name.endswith(".weight")
            if param.ndim <= 1 or name in small_gate_2d_names or is_mix_weight:
                if param.dtype != torch.float32:
                    param.data = param.data.to(dtype=torch.float32)
                promoted_elems += int(param.numel())
        return promoted_elems

    def configure_long_context_chunking(
        self,
        enabled: bool = True,
        *,
        source_checkpoint_group: int = SOURCE_CHECKPOINT_GROUP,
        sweep1_token_chunk: int = SWEEP1_TOKEN_CHUNK,
        memory_scan_chunk: int = MEMORY_SCAN_CHUNK,
    ) -> None:
        if source_checkpoint_group < 1:
            raise ValueError("source_checkpoint_group must be >= 1")
        if sweep1_token_chunk < 1 or memory_scan_chunk < 1:
            raise ValueError("sweep1_token_chunk and memory_scan_chunk must be >= 1")
        self.long_context_chunking = bool(enabled)
        self.source_checkpoint_group = int(source_checkpoint_group)
        self.sweep1_token_chunk = int(sweep1_token_chunk)
        self.memory_scan_chunk = int(memory_scan_chunk)

    def _run_source_layer(
        self,
        name: str,
        block: DonorBlock,
        h: torch.Tensor,
        packed: PackedBatch,
        *,
        allow_inner_ckpt: bool = True,
    ) -> torch.Tensor:
        n = h.shape[0]
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled() and allow_inner_ckpt
        gdn_tok_chunk = int(_cfg("GDN_TOKEN_CHUNK", GDN_TOKEN_CHUNK))
        if n > 65536 and gdn_tok_chunk == 16384:
            gdn_tok_chunk = 32768
        gdn_chunk = gdn_tok_chunk if (self.long_context_chunking and n > gdn_tok_chunk) else None
        if name == "3":
            stem_specs = (
                packed.stem_chunk_specs(gdn_chunk)
                if gdn_chunk is not None and n > gdn_chunk
                else None
            )
            return block.stem_attn_varlen(
                h,
                packed.positions,
                self.core.inv_freq,
                packed.cu_seqlens_i32,
                packed.max_seqlen,
                token_chunk=gdn_chunk,
                use_checkpoint=use_ckpt,
                chunk_specs=stem_specs,
            )
        gdn_specs = (
            packed.gdn_chunk_specs(gdn_chunk)
            if gdn_chunk is not None and n > gdn_chunk
            else None
        )
        return block.gdn_varlen(
            h,
            packed.seq_idx,
            packed.cu_seqlens_i64,
            token_chunk=gdn_chunk,
            use_checkpoint=use_ckpt,
            chunk_specs=gdn_specs,
        )

    def encode_source(self, x: torch.Tensor, packed: PackedBatch) -> torch.Tensor:
        require_cuda(x, "inputs_embeds")
        layers = (*self.core.stem.items(), *self.core.evidence_layers.items())
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        src_group_thresh = (
            12288
            if (self.sweep2_moe is not None and self.enable_sweep2_moe)
            else 24576
        )
        if self.long_context_chunking and x.shape[0] > src_group_thresh:
            group_size = max(1, self.source_checkpoint_group)
            if x.shape[0] > 131072:
                group_size = max(group_size, 10)
            for start in range(0, len(layers), group_size):
                group = layers[start : start + group_size]
                if not use_ckpt:
                    for lname, blk in group:
                        x = self._run_source_layer(lname, blk, x, packed)
                    continue
                grp_param_grad = any(
                    p.requires_grad for _, blk in group for p in blk.parameters()
                )
                if not x.requires_grad and not grp_param_grad:
                    with torch.no_grad():
                        for lname, blk in group:
                            x = self._run_source_layer(lname, blk, x, packed)
                    continue

                trigger = torch.empty(0, device=x.device, requires_grad=grp_param_grad)
                x = _SourceGroupCkptFn.apply(x, trigger, self, packed, group)
            return x

        skip_partial_ckpt = use_ckpt and x.shape[0] <= 10240
        for layer_idx, (name, block) in enumerate(layers):
            def run_layer(
                h: torch.Tensor, lname: str = name, blk: DonorBlock = block
            ) -> torch.Tensor:
                return self._run_source_layer(lname, blk, h, packed)

            layer_ckpt = use_ckpt and (not skip_partial_ckpt or (layer_idx % 3 != 2))
            x = checkpoint(run_layer, x, use_reentrant=False) if layer_ckpt else run_layer(x)
        return x

    def project_archive(
        self, evidence: torch.Tensor, positions: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        projected = []
        for block in self.core.procedure.values():
            if use_ckpt:
                def run_proj(
                    ev: torch.Tensor, blk: DonorBlock = block
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return blk.self_attn.key_value(
                        blk.input_layernorm(ev), positions, self.core.inv_freq
                    )

                k, v = checkpoint(run_proj, evidence, use_reentrant=False)
            else:
                k, v = block.self_attn.key_value(
                    block.input_layernorm(evidence), positions, self.core.inv_freq
                )
            projected.append((k, v))
        return tuple(projected)

    def _any_sweep1_param_requires_grad(self) -> bool:
        return any(
            p.requires_grad
            for mod in (self.core.procedure, self.core.controller, self.memory)
            for p in mod.parameters()
        )

    def _any_sweep2_param_requires_grad(self) -> bool:
        mods: list[nn.Module] = [self.core.procedure, self.core.controller, self.core.final_norm]
        if self.sweep2_moe is not None and self.enable_sweep2_moe:
            mods.append(self.sweep2_moe)
        return any(p.requires_grad for mod in mods for p in mod.parameters())

    def _any_proc_kv_param_requires_grad(self) -> bool:
        for blk in self.core.procedure.values():
            for p in (
                *blk.input_layernorm.parameters(),
                *blk.self_attn.k_proj.parameters(),
                *blk.self_attn.v_proj.parameters(),
                *blk.self_attn.k_norm.parameters(),
            ):
                if p.requires_grad:
                    return True
        return False

    # Thin delegators for internal passes and unit test hooks.
    _project_archive_no_grad = project_archive_no_grad
    _backward_archive_kv = backward_archive_kv
    _substep_sweep1_root = substep_sweep1_root
    _build_sweep1_chunk_specs = build_sweep1_chunk_specs
    _eval_sweep1_chunk = eval_sweep1_chunk
    _run_chunked_sweep1 = run_chunked_sweep1
    _run_fused_memory_prefix_read = run_fused_memory_prefix_read
    _substep_sweep2_root = substep_sweep2_root

    def _build_sweep2_group_specs(self, schedule: Sweep2Schedule, dev: torch.device):
        return build_sweep2_group_specs(schedule, dev)

    _eval_sweep2_chunk = eval_sweep2_chunk
    _run_chunked_sweep2 = run_chunked_sweep2

    def forward_packed(
        self,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        sensory_hook=None,
    ) -> torch.Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids or inputs_embeds")
        value = input_ids if input_ids is not None else inputs_embeds
        require_cuda(value, "input_ids" if input_ids is not None else "inputs_embeds")
        if value.shape[0] != packed.positions.shape[0]:
            raise ValueError("packed token count differs from the language input")
        if value.device != packed.positions.device:
            raise ValueError("language input and packed metadata must share a CUDA device")
        if input_ids is not None and (input_ids.ndim != 1 or input_ids.dtype != torch.long):
            raise ValueError("packed input IDs must be CUDA int64 [tokens]")
        if inputs_embeds is not None and (
            inputs_embeds.ndim != 2
            or inputs_embeds.shape[1] != HIDDEN
            or inputs_embeds.dtype != torch.bfloat16
        ):
            raise ValueError("packed embeddings must be CUDA BF16 [tokens, 1024]")
        if schedule.active_indices.device != value.device:
            raise ValueError("Sweep2 schedule and language input must share a CUDA device")
        if schedule.active_indices.numel() == 0:
            return torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=value.device)

        x = self.core.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        evidence = self.encode_source(x, packed)
        return self.forward_from_evidence(evidence, packed, schedule, sensory_hook=sensory_hook)

    def forward_from_evidence(
        self,
        evidence: torch.Tensor,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
        sensory_hook=None,
    ) -> torch.Tensor:
        require_cuda(evidence, "source_evidence")
        if evidence.ndim != 2 or evidence.shape[1] != HIDDEN or evidence.dtype != torch.bfloat16:
            raise ValueError("source evidence must be CUDA BF16 [tokens, 1024]")
        if evidence.shape[0] != packed.positions.shape[0] or evidence.device != packed.positions.device:
            raise ValueError("source evidence and packed metadata must match on CUDA")
        if schedule.active_indices.device != evidence.device:
            raise ValueError("Sweep2 schedule and source evidence must share a CUDA device")
        if sensory_hook is not None:
            evidence = sensory_hook(evidence, stage="pre_sweep1")

        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        idx_m = schedule.active_indices
        if idx_m.numel() == 0:
            return evidence.new_empty((0, HIDDEN))
        if self.sweep2_moe is not None and self.enable_sweep2_moe and self.training and torch.is_grad_enabled():
            grad_loops = max(1, min(int(self.sweep2_num_loops), int(self.sweep2_bptt_loops)))
            self.sweep2_moe.begin_forward_pass(int(idx_m.numel()) * grad_loops)

        use_long_chunk = self.long_context_chunking and (
            self.auto_chunk_threshold <= 0 or evidence.shape[0] > self.auto_chunk_threshold
        )
        if use_long_chunk:
            shared_kv_box: list | None = None
            otf_thresh = (
                effective_train_otf_kv_threshold(self)
                if torch.is_grad_enabled()
                else int(_cfg("ON_THE_FLY_KV_THRESHOLD", ON_THE_FLY_KV_THRESHOLD))
            )
            if evidence.shape[0] <= otf_thresh:
                shared_kv_box = [self._project_archive_no_grad(evidence, packed.positions)]
            beta, pay, r1_m, g1_m, c1_m = self._run_chunked_sweep1(
                evidence, packed, idx_m, shared_kv_box=shared_kv_box
            )
            root_r = self._run_fused_memory_prefix_read(
                beta, pay, packed.is_episode_start, idx_m, r1_m, g1_m
            )
            del beta, pay, r1_m
            if sensory_hook is not None:
                root_r = sensory_hook(root_r, stage="pre_sweep2", active_indices=idx_m)
            out = self._run_chunked_sweep2(
                evidence, root_r, g1_m, c1_m, packed, schedule, shared_kv_box=shared_kv_box
            )
            if shared_kv_box is not None and (not torch.is_grad_enabled() or not use_ckpt):
                shared_kv_box.clear()
            return out

        projected = self.project_archive(evidence, packed.positions)
        r1, g1, c1 = self.core.controller.initialize_root(evidence)
        for idx in range(5):
            k_arch, v_arch = projected[idx]

            def run_sweep1(
                r: torch.Tensor,
                g: torch.Tensor,
                c: torch.Tensor,
                ka: torch.Tensor,
                va: torch.Tensor,
                step_idx: int = idx,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return self._substep_sweep1_root(r, g, c, ka, va, packed, step_idx)

            r1, g1, c1 = (
                checkpoint(run_sweep1, r1, g1, c1, k_arch, v_arch, use_reentrant=False)
                if use_ckpt
                else run_sweep1(r1, g1, c1, k_arch, v_arch)
            )
        roots1 = self.core.controller.terminal_read_root(r1, g1, c1)
        beta, pay = self.memory.writes(roots1)
        prefix = _SegmentedMemoryPrefix.apply(beta, pay, packed.is_episode_start, None)
        r1_m, g1_m, c1_m = r1[idx_m, 0], g1[idx_m, 0], c1[idx_m, 0]
        del r1, g1, c1

        pos_m, bank_m = packed.positions[idx_m], prefix[idx_m]
        del prefix, beta, pay

        root_r = self.memory.apply_injection(r1_m, g1_m, bank_m, self.alpha)
        if sensory_hook is not None:
            root_r = sensory_hook(root_r, stage="pre_sweep2", active_indices=idx_m)

        r_anchor = root_r[:, None, :]
        r2, g2, c2 = r_anchor, g1_m[:, None, :], c1_m[:, None, :, :]
        num_loops = max(1, int(self.sweep2_num_loops))
        bptt_loops = max(1, int(self.sweep2_bptt_loops))
        anchor_alpha = float(self.sweep2_loop_anchor_alpha)
        early_stop_eps = float(self.sweep2_early_stop_eps)
        grad_outer = torch.is_grad_enabled()
        grad_start_loop = max(0, num_loops - bptt_loops) if grad_outer else num_loops
        loop_deltas: list[float] = []

        controller = self.core.controller
        use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
        traj_slots: list[torch.Tensor] = []
        eff_unckpt = int(self.sweep2_unckpt_last_substeps)
        if eff_unckpt < 0:
            m_active = int(r2.shape[0])
            n_full = int(evidence.shape[0])
            if m_active <= 4096 and n_full <= 4096:
                eff_unckpt = 3
            elif m_active <= 6144 and n_full <= 8192:
                eff_unckpt = 2
            elif m_active <= 8192 and n_full <= 8192:
                eff_unckpt = 1
            else:
                eff_unckpt = 0
        eff_unckpt = max(0, min(5, eff_unckpt))

        for loop_i in range(num_loops):
            if loop_i > 0:
                if not use_traj_refinement:
                    learned_alpha = controller.loop_anchor_alpha(loop_i)
                    if learned_alpha is not None:
                        a_f = learned_alpha.to(dtype=r2.dtype)
                        r2 = (1.0 - a_f) * r2 + a_f * r_anchor
                    elif anchor_alpha > 0.0:
                        r2 = (1.0 - anchor_alpha) * r2 + anchor_alpha * r_anchor
                if grad_outer and loop_i == grad_start_loop:
                    r2 = r2.detach()
                    g2 = g2.detach()
                    c2 = c2.detach()
                    if traj_slots:
                        traj_slots = [t.detach() for t in traj_slots]
            r_prev = r2 if (not grad_outer and num_loops > 1) else None
            loop_grad = grad_outer and (loop_i >= grad_start_loop)

            with torch.set_grad_enabled(loop_grad):
                r_in, g_in, c_in = r2, g2, c2
                traj_bank = torch.cat(traj_slots, dim=2) if traj_slots else None
                step_emb = controller.loop_step_embedding(loop_i, r2.dtype)
                if step_emb is not None:
                    r2 = r2 + step_emb
                for idx in range(5):
                    k_arch, v_arch = projected[idx]
                    skip_top_s2_ckpt = (
                        eff_unckpt > 0
                        and loop_i == num_loops - 1
                        and idx >= (5 - eff_unckpt)
                    )
                    do_s2_ckpt = use_ckpt and loop_grad and (not skip_top_s2_ckpt)
                    suppress_inner_ckpt = do_s2_ckpt or skip_top_s2_ckpt

                    def run_sweep2(
                        r: torch.Tensor,
                        g: torch.Tensor,
                        c: torch.Tensor,
                        ka: torch.Tensor,
                        va: torch.Tensor,
                        tb: torch.Tensor | None,
                        step_idx: int = idx,
                        no_inner_ckpt: bool = suppress_inner_ckpt,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        if schedule.k_is_full_archive:
                            k_span, v_span = ka, va
                        else:
                            k_span = torch.cat(
                                [ka[es : es + stop] for es, _, stop in schedule.spans], dim=0
                            )
                            v_span = torch.cat(
                                [va[es : es + stop] for es, _, stop in schedule.spans], dim=0
                            )
                        return self._substep_sweep2_root(
                            r,
                            g,
                            c,
                            k_span,
                            v_span,
                            pos_m,
                            schedule,
                            step_idx,
                            outer_checkpointed=no_inner_ckpt,
                            traj_bank=tb,
                        )

                    r2, g2, c2 = (
                        checkpoint(run_sweep2, r2, g2, c2, k_arch, v_arch, traj_bank, use_reentrant=False)
                        if do_s2_ckpt
                        else run_sweep2(r2, g2, c2, k_arch, v_arch, traj_bank)
                    )

                if use_traj_refinement:
                    if loop_i > 0:
                        r2, g2, c2 = controller.apply_loop_refinement(
                            loop_i, r_in, g_in, c_in, r2, g2, c2
                        )
                    if loop_i < num_loops - 1:
                        traj_slots.append(controller.trajectory_snapshot(r2, g2))

            if r_prev is not None:
                rel_delta = float(
                    (r2 - r_prev).float().norm().item() / (r2.float().norm().item() + 1e-6)
                )
                loop_deltas.append(rel_delta)
                if early_stop_eps > 0.0 and loop_i > 0 and rel_delta < early_stop_eps:
                    break

        self.last_sweep2_loop_deltas = loop_deltas
        return self.core.final_norm(controller.terminal_read_root(r2, g2, c2))


def load_language_parent_engine(
    manifest_path: Path = runtime.PARENT_MANIFEST,
    device: str = runtime.DEVICE,
    long_context_chunking: bool = False,
) -> OmniLanguageEngine:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("language parent loading requires CUDA; no CPU fallback")
    manifest_path = Path(manifest_path)
    all_parents = json.loads(manifest_path.read_text(encoding="utf-8"))
    if all_parents.get("schema") != "omni-parent-export-v1":
        raise ValueError("unsupported Omni parent export schema")
    manifest = all_parents["language_parent"]
    st_path = Path(manifest["safetensors_path"])
    state = load_file(str(st_path), device=device)
    expected = {row["name"]: row for row in manifest["parameters"]}
    if len(expected) != 348 or set(state) != set(expected):
        raise ValueError("language parent tensor inventory differs")
    for name, tensor in state.items():
        row = expected[name]
        if list(tensor.shape) != row["shape"] or str(tensor.dtype) != row["dtype"]:
            raise ValueError(f"language parent tensor shape/dtype differs: {name}")
    with torch.device("meta"):
        engine = OmniLanguageEngine(long_context_chunking=long_context_chunking)
    engine.to_empty(device=device)
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    engine.core.inv_freq.copy_(
        1.0
        / (
            ROPE_THETA
            ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM)
        )
    )
    missing, unexpected = engine.load_state_dict(state, strict=False)
    if unexpected or missing != ["core.lm_head.weight"]:
        raise ValueError(
            f"unexpected parameter mapping: missing={missing}, unexpected={unexpected}"
        )
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    if len(list(engine.parameters())) != 348:
        raise ValueError("loaded engine does not own exactly 348 unique parameters")
    return engine
