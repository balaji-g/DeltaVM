# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace CausalLM adapter for DeltaVM (`PagedLinear` + `HFDeltaEngine`).

Wraps targeted square linear projections (default: `q_proj`, `o_proj`) of any
frozen HuggingFace causal Transformer (Qwen2/2.5/3, Llama, Mistral, Gemma) with
`TieredWeightPager` and Triton `paged_lora_add_`, enabling:

    * Real KV-cached batched generation (`generate_batch`) across distinct agents
    * Online / sleep fast-weight learning (`learn`) strictly on per-agent `(A, B)` pages
    * O(slots) CoW `fork_agent()` with bit-exact isolation between parent and branches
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
    # Paged inference fields
    agent_ids: list[int] = field(default_factory=list)
    resolved_slots: list[list[int]] = field(default_factory=list)
    # Differentiable training fields (FP32 master params)
    a_params: list[torch.Tensor] = field(default_factory=list)
    b_params: list[torch.Tensor] = field(default_factory=list)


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
            return flat_y.view(orig_shape)

        if mode == "train":
            a_p = self.ctx.a_params[self.slot_id].to(x.dtype)
            b_p = self.ctx.b_params[self.slot_id].to(x.dtype)
            return y + self.ctx.scale * ((x @ a_p.T) @ b_p)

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

    def create_agent(self, timescale: str = "fast") -> int:
        """Allocate a new agent initialized to an exact zero delta (Kaiming A, zero B)."""
        agent_id = self.pager.create_agent(timescale)
        std = 1.0 / (self.d_in**0.5)
        for s in range(self.slots_per_agent):
            self.pager.mutate_slot(
                agent_id,
                s,
                lambda a, b, s_val=std: (a.normal_(0.0, s_val), b.zero_()),
            )
        return agent_id

    def fork_agent(self, parent_id: int) -> int:
        """O(slots) copy-on-write fork of an agent's live fast weights."""
        return self.pager.fork_agent(parent_id)

    def snapshot_agent(self, agent_id: int) -> list[int]:
        """Mark agent pages immutable and flush raw tensor bytes to L2 NVMe."""
        return self.pager.snapshot_agent(agent_id)

    def drop_agent(self, agent_id: int) -> int:
        return self.pager.drop_agent(agent_id)

    def save_agent(self, agent_id: int, path: str | Path) -> Path:
        """Export one agent's fast-weight deltas to a safe `.safetensors` file."""
        from safetensors.torch import save_file

        resolved = self.pager.prepare_batch([agent_id])[0]
        self.pager.synchronize()
        tensors: dict[str, torch.Tensor] = {}
        for s, hbm_slot in enumerate(resolved):
            tensors[f"slot_{s}.a"] = self.pager.a_hbm[hbm_slot].detach().cpu().contiguous()
            tensors[f"slot_{s}.b"] = self.pager.b_hbm[hbm_slot].detach().cpu().contiguous()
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
        return agent_id

    def learn(
        self,
        agent_id: int,
        texts: str | list[str],
        lr: float = 2e-3,
        steps: int = 12,
    ) -> tuple[float, float]:
        """Consolidate text into `agent_id`'s fast-weight delta pages via next-token loss.

        Automatically triggers CoW page faults on any shared/snapshotted slots so
        parent and sibling agents remain bit-exact untouched.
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

        # Promote agent hot into HBM and CoW-isolate all slots before updating.
        self.pager.prepare_batch([agent_id])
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
            self._ctx.mode = "bypass"
            self._ctx.a_params = []
            self._ctx.b_params = []

        return loss_before, loss_after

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

        resolved = self.pager.prepare_batch(agent_ids)
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        self._ctx.mode = "paged"
        self._ctx.agent_ids = agent_ids
        self._ctx.resolved_slots = resolved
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
            self._ctx.mode = "bypass"
            self._ctx.agent_ids = []
            self._ctx.resolved_slots = []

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
