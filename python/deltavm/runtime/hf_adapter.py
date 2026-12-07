# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace CausalLM adapter for DeltaVM (`PagedLinear` + `HFDeltaEngine`).

Wraps targeted square linear projections (default: `q_proj`, `o_proj`) of any
frozen HuggingFace causal Transformer (Qwen2/2.5/3, Llama, Mistral, Gemma) with
`TieredWeightPager` and Triton `paged_lora_add_`, enabling:

    * Real KV-cached batched generation (`generate_batch`) across distinct agents
    * Dual-timescale (`Fast` + `Slow`) additive delta composition in HBM
    * Online session `learn()` (mutates `Fast`) and KL-anchored `sleep_consolidate()`
      (consolidates replay into `Slow`, then resets `Fast` to zero)
    * O(slots) CoW `fork_agent()` isolating both `Fast` and `Slow` delta stacks
    * Safe, pickle-free `.safetensors` agent checkpoint export and reload
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from deltavm.runtime.pager import TieredWeightPager


@dataclass
class _ForwardContext:
    """Active dispatch context shared by all `PagedLinear` hooks in an engine."""

    mode: str = "bypass"  # "bypass" | "paged" | "train"
    scale: float = 1.0
    dtype: torch.dtype = torch.bfloat16
    # Paged inference fields (fast delta + optional slow consolidated delta)
    agent_ids: list[int] = field(default_factory=list)
    resolved_slots: list[list[int]] = field(default_factory=list)
    slow_batch_indices: list[int] = field(default_factory=list)
    slow_agent_ids: list[int] = field(default_factory=list)
    slow_resolved_slots: list[list[int]] = field(default_factory=list)
    # Differentiable training fields (FP32 master params + optional frozen residual)
    a_params: list[torch.Tensor] = field(default_factory=list)
    b_params: list[torch.Tensor] = field(default_factory=list)
    frozen_a: list[torch.Tensor] = field(default_factory=list)
    frozen_b: list[torch.Tensor] = field(default_factory=list)


class PagedLinear(nn.Module):
    """Drop-in wrapper around a frozen `nn.Linear` injecting paged per-agent fast-weight deltas."""

    def __init__(
        self,
        base: nn.Linear,
        slot_id: int,
        pager: TieredWeightPager,
        ctx: _ForwardContext,
    ) -> None:
        super().__init__()
        self.base = base
        self.slot_id = slot_id
        self.pager = pager
        self.ctx = ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        mode = self.ctx.mode
        if mode == "bypass":
            return y

        if mode == "paged":
            orig_shape = y.shape
            bsz = x.shape[0]
            seqlen = x.numel() // (bsz * x.shape[-1])
            flat_x = x.reshape(bsz * seqlen, x.shape[-1]).contiguous()
            flat_y = y.reshape(bsz * seqlen, y.shape[-1]).contiguous()

            slots = (
                self.ctx.resolved_slots
                if seqlen == 1
                else [s for s in self.ctx.resolved_slots for _ in range(seqlen)]
            )
            agents = (
                self.ctx.agent_ids
                if seqlen == 1
                else [a for a in self.ctx.agent_ids for _ in range(seqlen)]
            )
            self.pager.forward_slot_add_(
                flat_y,
                flat_x,
                agents,
                slot_id=self.slot_id,
                scale=self.ctx.scale,
                resolved_slots=slots,
            )

            # Additive Slow-timescale composition for agents that have consolidated state.
            if self.ctx.slow_resolved_slots:
                if len(self.ctx.slow_batch_indices) == bsz:
                    slow_slots = (
                        self.ctx.slow_resolved_slots
                        if seqlen == 1
                        else [s for s in self.ctx.slow_resolved_slots for _ in range(seqlen)]
                    )
                    slow_agents = (
                        self.ctx.slow_agent_ids
                        if seqlen == 1
                        else [a for a in self.ctx.slow_agent_ids for _ in range(seqlen)]
                    )
                    self.pager.forward_slot_add_(
                        flat_y,
                        flat_x,
                        slow_agents,
                        slot_id=self.slot_id,
                        scale=self.ctx.scale,
                        resolved_slots=slow_slots,
                    )
                else:
                    # Subset of batch items carry Slow deltas: gather rows, apply SGMV, scatter back.
                    row_idx = [
                        b * seqlen + t
                        for b in self.ctx.slow_batch_indices
                        for t in range(seqlen)
                    ]
                    idx_t = torch.tensor(row_idx, device=x.device, dtype=torch.long)
                    sub_x = flat_x.index_select(0, idx_t)
                    sub_y = flat_y.index_select(0, idx_t)
                    slow_slots = (
                        self.ctx.slow_resolved_slots
                        if seqlen == 1
                        else [s for s in self.ctx.slow_resolved_slots for _ in range(seqlen)]
                    )
                    slow_agents = (
                        self.ctx.slow_agent_ids
                        if seqlen == 1
                        else [a for a in self.ctx.slow_agent_ids for _ in range(seqlen)]
                    )
                    self.pager.forward_slot_add_(
                        sub_y,
                        sub_x,
                        slow_agents,
                        slot_id=self.slot_id,
                        scale=self.ctx.scale,
                        resolved_slots=slow_slots,
                    )
                    flat_y.index_copy_(0, idx_t, sub_y)

            return flat_y.view(orig_shape)

        if mode == "train":
            a_p = self.ctx.a_params[self.slot_id].to(x.dtype)
            b_p = self.ctx.b_params[self.slot_id].to(x.dtype)
            out = y + self.ctx.scale * ((x @ a_p.T) @ b_p)
            if self.ctx.frozen_a:
                fa = self.ctx.frozen_a[self.slot_id]
                fb = self.ctx.frozen_b[self.slot_id]
                out = out + self.ctx.scale * ((x @ fa.T) @ fb)
            return out

        raise RuntimeError(f"Unknown PagedLinear mode: {mode}")


def _find_target_linears(
    model: nn.Module, target_modules: tuple[str, ...]
) -> list[tuple[nn.Module, str, nn.Linear]]:
    """Discover all matching square `nn.Linear` modules in deterministic traversal order."""
    matches: list[tuple[nn.Module, str, nn.Linear]] = []
    for parent in model.modules():
        for child_name, child in parent.named_children():
            if child_name in target_modules and isinstance(child, nn.Linear):
                matches.append((parent, child_name, child))
    if not matches:
        raise ValueError(
            f"No nn.Linear modules matching {target_modules} found in {type(model).__name__}."
        )
    d_in = matches[0][2].in_features
    d_out = matches[0][2].out_features
    for _, name, mod in matches:
        if mod.in_features != d_in or mod.out_features != d_out:
            raise ValueError(
                f"Target module '{name}' has shape ({mod.in_features}, {mod.out_features}), "
                f"expected uniform ({d_in}, {d_out}). Use uniform-shape targets such as "
                f"('q_proj', 'o_proj')."
            )
    return matches


class HFDeltaEngine:
    """Single-GPU mutable-weight runtime wrapping a frozen HuggingFace CausalLM."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "o_proj"),
        hbm_agent_capacity: int = 32,
        host_agent_capacity: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        nvme_dir: str | Path | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.target_modules = target_modules
        self.tokenizer = tokenizer

        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = model.to(device=self.device, dtype=dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        targets = _find_target_linears(self.model, target_modules)
        self.slots_per_agent = len(targets)
        self.d_in = targets[0][2].in_features
        self.d_out = targets[0][2].out_features

        self.pager = TieredWeightPager(
            slots_per_agent=self.slots_per_agent,
            hbm_capacity_slots=hbm_agent_capacity * self.slots_per_agent,
            host_capacity_slots=host_agent_capacity * self.slots_per_agent,
            d_in=self.d_in,
            d_out=self.d_out,
            rank=rank,
            dtype=dtype,
            device=self.device,
            nvme_dir=nvme_dir,
        )
        self._ctx = _ForwardContext(scale=self.scale, dtype=dtype)
        # Optional lazy Slow-timescale companion delta per logical agent (`fast_id -> slow_id`).
        self._slow_companion: dict[int, int] = {}

        for slot_id, (parent, child_name, linear) in enumerate(targets):
            setattr(parent, child_name, PagedLinear(linear, slot_id, self.pager, self._ctx))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "o_proj"),
        hbm_agent_capacity: int = 32,
        host_agent_capacity: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        nvme_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> HFDeltaEngine:
        """Load a frozen HuggingFace CausalLM and attach DeltaVM's tiered weight pager."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            local_files_only=local_files_only,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            rank=rank,
            alpha=alpha,
            target_modules=target_modules,
            hbm_agent_capacity=hbm_agent_capacity,
            host_agent_capacity=host_agent_capacity,
            dtype=dtype,
            device=device,
            nvme_dir=nvme_dir,
        )

    def close(self) -> None:
        self.pager.close()

    def _init_zero_delta(self, agent_id: int) -> None:
        """Initialize an agent's slots to Kaiming A, zero B (exact identity delta)."""
        std = 1.0 / (self.d_in**0.5)
        for s in range(self.slots_per_agent):
            self.pager.mutate_slot(
                agent_id,
                s,
                lambda a, b, s_val=std: (a.normal_(0.0, s_val), b.zero_()),
            )

    def create_agent(self, timescale: str = "fast") -> int:
        """Allocate a new agent initialized to an exact zero delta (Kaiming A, zero B)."""
        agent_id = self.pager.create_agent(timescale)
        self._init_zero_delta(agent_id)
        return agent_id

    def has_slow_weights(self, agent_id: int) -> bool:
        """Return True if `agent_id` has a consolidated Slow-timescale delta stack."""
        return agent_id in self._slow_companion

    def fork_agent(self, parent_id: int) -> int:
        """O(slots) copy-on-write fork of both Fast and (if present) Slow delta stacks."""
        child_id = self.pager.fork_agent(parent_id)
        if parent_id in self._slow_companion:
            self._slow_companion[child_id] = self.pager.fork_agent(self._slow_companion[parent_id])
        return child_id

    def snapshot_agent(self, agent_id: int) -> list[int]:
        """Mark agent pages (Fast + optional Slow) immutable and flush raw bytes to L2 NVMe."""
        pages = self.pager.snapshot_agent(agent_id)
        if agent_id in self._slow_companion:
            pages.extend(self.pager.snapshot_agent(self._slow_companion[agent_id]))
        return pages

    def drop_agent(self, agent_id: int) -> int:
        freed = self.pager.drop_agent(agent_id)
        slow_id = self._slow_companion.pop(agent_id, None)
        if slow_id is not None:
            freed += self.pager.drop_agent(slow_id)
        return freed

    def save_agent(self, agent_id: int, path: str | Path) -> Path:
        """Export one agent's Fast (and optional Slow) deltas to a safe `.safetensors` file."""
        from safetensors.torch import save_file

        ids_to_fetch = [agent_id]
        slow_id = self._slow_companion.get(agent_id)
        if slow_id is not None:
            ids_to_fetch.append(slow_id)

        resolved_all = self.pager.prepare_batch(ids_to_fetch)
        self.pager.synchronize()

        tensors: dict[str, torch.Tensor] = {}
        for s, hbm_slot in enumerate(resolved_all[0]):
            tensors[f"slot_{s}.a"] = self.pager.a_hbm[hbm_slot].detach().cpu().contiguous()
            tensors[f"slot_{s}.b"] = self.pager.b_hbm[hbm_slot].detach().cpu().contiguous()

        if slow_id is not None:
            for s, hbm_slot in enumerate(resolved_all[1]):
                tensors[f"slow_slot_{s}.a"] = (
                    self.pager.a_hbm[hbm_slot].detach().cpu().contiguous()
                )
                tensors[f"slow_slot_{s}.b"] = (
                    self.pager.b_hbm[hbm_slot].detach().cpu().contiguous()
                )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            tensors,
            str(out_path),
            metadata={
                "slots_per_agent": str(self.slots_per_agent),
                "rank": str(self.rank),
                "d_in": str(self.d_in),
                "d_out": str(self.d_out),
                "has_slow": "1" if slow_id is not None else "0",
            },
        )
        return out_path

    def load_agent(self, path: str | Path, timescale: str = "slow") -> int:
        """Create a new agent populated from a `.safetensors` fast-weight checkpoint."""
        from safetensors.torch import load_file

        tensors = load_file(str(path), device=str(self.device))
        agent_id = self.pager.create_agent(timescale)
        for s in range(self.slots_per_agent):
            a_src = tensors[f"slot_{s}.a"].to(device=self.device, dtype=self.dtype)
            b_src = tensors[f"slot_{s}.b"].to(device=self.device, dtype=self.dtype)
            self.pager.mutate_slot(
                agent_id,
                s,
                lambda a, b, sa=a_src, sb=b_src: (a.copy_(sa), b.copy_(sb)),
            )

        if "slow_slot_0.a" in tensors:
            slow_id = self.pager.create_agent("slow")
            for s in range(self.slots_per_agent):
                a_src = tensors[f"slow_slot_{s}.a"].to(device=self.device, dtype=self.dtype)
                b_src = tensors[f"slow_slot_{s}.b"].to(device=self.device, dtype=self.dtype)
                self.pager.mutate_slot(
                    slow_id,
                    s,
                    lambda a, b, sa=a_src, sb=b_src: (a.copy_(sa), b.copy_(sb)),
                )
            self._slow_companion[agent_id] = slow_id

        return agent_id

    def _prepare_paged_context(self, agent_ids: list[int]) -> None:
        """Pin and resolve all Fast + Slow companion slots in one atomic `prepare_batch` call."""
        unique_ids: list[int] = []
        seen: set[int] = set()
        for aid in agent_ids:
            if aid not in seen:
                seen.add(aid)
                unique_ids.append(aid)
            slow_id = self._slow_companion.get(aid)
            if slow_id is not None and slow_id not in seen:
                seen.add(slow_id)
                unique_ids.append(slow_id)

        resolved_unique = self.pager.prepare_batch(unique_ids)
        slot_map = dict(zip(unique_ids, resolved_unique, strict=True))

        self._ctx.mode = "paged"
        self._ctx.agent_ids = list(agent_ids)
        self._ctx.resolved_slots = [slot_map[aid] for aid in agent_ids]

        slow_b_idx: list[int] = []
        slow_aids: list[int] = []
        slow_slots: list[list[int]] = []
        for idx, aid in enumerate(agent_ids):
            slow_id = self._slow_companion.get(aid)
            if slow_id is not None:
                slow_b_idx.append(idx)
                slow_aids.append(slow_id)
                slow_slots.append(slot_map[slow_id])

        self._ctx.slow_batch_indices = slow_b_idx
        self._ctx.slow_agent_ids = slow_aids
        self._ctx.slow_resolved_slots = slow_slots

    def _clear_context(self) -> None:
        self._ctx.mode = "bypass"
        self._ctx.agent_ids = []
        self._ctx.resolved_slots = []
        self._ctx.slow_batch_indices = []
        self._ctx.slow_agent_ids = []
        self._ctx.slow_resolved_slots = []
        self._ctx.a_params = []
        self._ctx.b_params = []
        self._ctx.frozen_a = []
        self._ctx.frozen_b = []

    @torch.no_grad()
    def forward_agent(self, agent_id: int, input_ids: torch.Tensor) -> Any:
        """Run a single-agent forward pass through `Fast` (+ optional `Slow`) deltas."""
        self._prepare_paged_context([agent_id])
        try:
            return self.model(input_ids=input_ids.to(self.device), use_cache=False)
        finally:
            self._clear_context()

    def learn(
        self,
        agent_id: int,
        texts: str | list[str],
        lr: float = 2e-3,
        steps: int = 12,
        max_grad_norm: float = 1.0,
    ) -> tuple[float, float]:
        """Online session learning into `agent_id`'s `Fast` delta pages (CoW-isolated).

        If `agent_id` has a `Slow` consolidated delta, `Slow` stays frozen and active
        as a residual base so session updates never overwrite long-term memory.
        """
        text_list = [texts] if isinstance(texts, str) else list(texts)
        encoded = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        if input_ids.shape[1] < 2:
            raise ValueError("Learning text must tokenize to at least 2 tokens.")

        # Pin Slow (if present) and Fast together, then CoW-isolate Fast slots.
        slow_id = self._slow_companion.get(agent_id)
        batch_pin = [agent_id, slow_id] if slow_id is not None else [agent_id]
        resolved = self.pager.prepare_batch(batch_pin)

        frozen_a: list[torch.Tensor] = []
        frozen_b: list[torch.Tensor] = []
        if slow_id is not None:
            for s in resolved[1]:
                frozen_a.append(self.pager.a_hbm[s].detach().clone())
                frozen_b.append(self.pager.b_hbm[s].detach().clone())

        hbm_slots: list[int] = []
        for s in range(self.slots_per_agent):
            slot_idx, _ = self.pager.prepare_write_slot(agent_id, s)
            hbm_slots.append(slot_idx)

        a_params = [
            self.pager.a_hbm[s].detach().float().clone().requires_grad_(True) for s in hbm_slots
        ]
        b_params = [
            self.pager.b_hbm[s].detach().float().clone().requires_grad_(True) for s in hbm_slots
        ]
        opt = torch.optim.AdamW(a_params + b_params, lr=lr, weight_decay=0.0)

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        self._ctx.mode = "train"
        self._ctx.a_params = a_params
        self._ctx.b_params = b_params
        self._ctx.frozen_a = frozen_a
        self._ctx.frozen_b = frozen_b
        loss_before = 0.0
        try:
            with torch.enable_grad():
                for step_idx in range(steps):
                    opt.zero_grad(set_to_none=True)
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    shift_logits = out.logits[:, :-1, :].float()
                    shift_labels = labels[:, 1:]
                    loss = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                    )
                    if step_idx == 0:
                        loss_before = float(loss.item())
                    loss.backward()
                    if max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(a_params + b_params, max_grad_norm)
                    opt.step()

            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = labels[:, 1:]
                loss_after = float(
                    F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                    ).item()
                )
                for i, hbm_slot in enumerate(hbm_slots):
                    self.pager.a_hbm[hbm_slot].copy_(a_params[i].to(self.dtype))
                    self.pager.b_hbm[hbm_slot].copy_(b_params[i].to(self.dtype))
        finally:
            self._clear_context()

        return loss_before, loss_after

    def sleep_consolidate(
        self,
        agent_id: int,
        replay_texts: list[str],
        anchor_texts: list[str] | None = None,
        lr: float = 5e-4,
        steps: int = 16,
        kl_weight: float = 1.0,
        mini_batch_size: int = 16,
        max_grad_norm: float = 1.0,
    ) -> tuple[float, float]:
        """Consolidate episodic memories into `agent_id`'s `Slow` delta and reset `Fast` to zero.

        When `anchor_texts` are provided, computes frozen-base reference distributions and
        adds a KL penalty (`kl_weight * KL(p_base || p_slow)`) to preserve general capability.
        """
        if not replay_texts:
            raise ValueError("replay_texts must be non-empty.")

        # Lazily create Slow companion delta if first consolidation; otherwise CoW-isolate it.
        slow_id = self._slow_companion.get(agent_id)
        if slow_id is None:
            slow_id = self.create_agent("slow")
            self._slow_companion[agent_id] = slow_id

        self.pager.prepare_batch([slow_id])
        slow_slots: list[int] = []
        for s in range(self.slots_per_agent):
            slot_idx, _ = self.pager.prepare_write_slot(slow_id, s)
            slow_slots.append(slot_idx)

        # Precompute frozen base reference probabilities on anchor texts (zero delta).
        anchor_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if anchor_texts and kl_weight > 0.0:
            anc_enc = self.tokenizer(
                anchor_texts, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            anc_ids = anc_enc["input_ids"].to(self.device)
            anc_mask = anc_enc["attention_mask"].to(self.device)
            self._ctx.mode = "bypass"
            with torch.no_grad():
                base_logits = self.model(
                    input_ids=anc_ids, attention_mask=anc_mask, use_cache=False
                ).logits.float()
                base_probs = F.softmax(base_logits, dim=-1)
            anchor_batch = (anc_ids, anc_mask, base_probs)

        # Tokenize replay corpus once.
        rep_enc = self.tokenizer(
            replay_texts, return_tensors="pt", padding=True, truncation=True, max_length=256
        )
        rep_ids = rep_enc["input_ids"].to(self.device)
        rep_mask = rep_enc["attention_mask"].to(self.device)
        rep_labels = rep_ids.clone()
        rep_labels[rep_mask == 0] = -100
        num_replay = rep_ids.shape[0]

        a_params = [
            self.pager.a_hbm[s].detach().float().clone().requires_grad_(True) for s in slow_slots
        ]
        b_params = [
            self.pager.b_hbm[s].detach().float().clone().requires_grad_(True) for s in slow_slots
        ]
        opt = torch.optim.AdamW(a_params + b_params, lr=lr, weight_decay=0.0)

        self._ctx.mode = "train"
        self._ctx.a_params = a_params
        self._ctx.b_params = b_params
        self._ctx.frozen_a = []
        self._ctx.frozen_b = []
        loss_before = 0.0
        loss_after = 0.0
        try:
            with torch.enable_grad():
                for step_idx in range(steps):
                    opt.zero_grad(set_to_none=True)
                    if num_replay <= mini_batch_size:
                        mb_ids, mb_mask, mb_labels = rep_ids, rep_mask, rep_labels
                    else:
                        perm = torch.randperm(num_replay, device=self.device)[:mini_batch_size]
                        mb_ids = rep_ids.index_select(0, perm)
                        mb_mask = rep_mask.index_select(0, perm)
                        mb_labels = rep_labels.index_select(0, perm)

                    out = self.model(input_ids=mb_ids, attention_mask=mb_mask, use_cache=False)
                    shift_logits = out.logits[:, :-1, :].float()
                    shift_labels = mb_labels[:, 1:]
                    ce_loss = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                    )

                    total_loss = ce_loss
                    if anchor_batch is not None:
                        anc_ids, anc_mask, base_probs = anchor_batch
                        anc_logits = self.model(
                            input_ids=anc_ids, attention_mask=anc_mask, use_cache=False
                        ).logits.float()
                        anc_log_probs = F.log_softmax(anc_logits, dim=-1)
                        # Masked token-mean KL(p_base || p_slow)
                        kl_tok = F.kl_div(anc_log_probs, base_probs, reduction="none").sum(dim=-1)
                        valid = anc_mask.float()
                        kl_loss = (kl_tok * valid).sum() / valid.sum().clamp_min(1.0)
                        total_loss = ce_loss + kl_weight * kl_loss

                    if step_idx == 0:
                        loss_before = float(ce_loss.item())
                    loss_after = float(ce_loss.item())
                    total_loss.backward()
                    if max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(a_params + b_params, max_grad_norm)
                    opt.step()

            with torch.no_grad():
                for i, hbm_slot in enumerate(slow_slots):
                    self.pager.a_hbm[hbm_slot].copy_(a_params[i].to(self.dtype))
                    self.pager.b_hbm[hbm_slot].copy_(b_params[i].to(self.dtype))
        finally:
            self._clear_context()

        # Reset Fast session delta back to exact zero (CoW-isolated) after consolidation.
        self._init_zero_delta(agent_id)
        return loss_before, loss_after

    def apply_consolidated_slow_delta(
        self,
        agent_id: int,
        new_slow_a: torch.Tensor,
        new_slow_b: torch.Tensor,
        reset_fast: bool = True,
    ) -> None:
        """Atomically install externally consolidated Slow weights (e.g., from CUDA IPC worker).

        Preserves any CoW-forked siblings sharing `agent_id`'s previous Slow pages.
        """
        slow_id = self._slow_companion.get(agent_id)
        if slow_id is None:
            slow_id = self.pager.create_agent("slow")
            self._slow_companion[agent_id] = slow_id
        self.pager.commit_external_delta(slow_id, new_slow_a, new_slow_b, timescale="slow")
        if reset_fast:
            self._init_zero_delta(agent_id)

    def export_slow_tensors(self, agent_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Export `agent_id`'s current Slow (or zero-initialized) `(A, B)` GPU tensors."""
        slow_id = self._slow_companion.get(agent_id)
        if slow_id is None:
            std = 1.0 / (self.d_in**0.5)
            a = torch.empty(
                (self.slots_per_agent, self.rank, self.d_in),
                dtype=self.dtype,
                device=self.device,
            ).normal_(0.0, std)
            b = torch.zeros(
                (self.slots_per_agent, self.rank, self.d_out),
                dtype=self.dtype,
                device=self.device,
            )
            return a, b
        return self.pager.export_agent_tensors(slow_id)

    @torch.no_grad()
    def generate_batch(
        self,
        agent_ids: list[int],
        prompts: list[str],
        max_new_tokens: int = 48,
        do_sample: bool = False,
    ) -> list[str]:
        """Run KV-cached autoregressive generation across distinct stateful agents in one batch."""
        if len(agent_ids) != len(prompts):
            raise ValueError("agent_ids and prompts must have the same length.")

        self._prepare_paged_context(agent_ids)
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        try:
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        finally:
            self._clear_context()

        new_tokens = generated[:, prompt_len:]
        return [
            self.tokenizer.decode(row, skip_special_tokens=True).strip()
            for row in new_tokens
        ]

    def generate(
        self,
        agent_id: int,
        prompt: str,
        max_new_tokens: int = 48,
        do_sample: bool = False,
    ) -> str:
        """Generate a response for a single stateful agent."""
        return self.generate_batch(
            [agent_id], [prompt], max_new_tokens=max_new_tokens, do_sample=do_sample
        )[0]
