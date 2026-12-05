# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 `latentsock`: Zero-text GPU-to-GPU tensor transport, cross-model projection, and guards.

Provides three minimal, composable primitives for intra-node multi-agent tensor handoffs
(extensible to inter-node UCX / NCCL / GPUDirect RDMA):

    1. `PacketMetadata` — lightweight header (payload kind, model fingerprint, shape, dtype)
       paired with zero-copy CUDA IPC tensor handles across OS processes.
    2. `LatentGuard` — target-side sanitizer rejecting NaN/Inf and bounding per-token/page
       L2 norms before foreign latent or delta tensors enter a receiver model.
    3. `CrossModelProjector` — lightweight learned linear/hub projection mapping source
       model latent/KV dimension `d_src` into target dimension `d_dst` (`2N` hub scaling).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import nn


class PacketKind(IntEnum):
    """Payload classification for zero-text `latentsock` transfers."""

    DELTA_WEIGHTS = 1
    KV_SLICE = 2
    LATENT_STATES = 3


@dataclass(frozen=True)
class PacketMetadata:
    """Explicit wire metadata accompanying a zero-copy GPU tensor handoff."""

    kind: PacketKind
    source_model_id: str
    model_fingerprint: str
    shape: tuple[int, ...]
    dtype: str


def make_metadata(
    tensor: torch.Tensor,
    kind: PacketKind,
    source_model_id: str,
) -> PacketMetadata:
    """Create canonical `PacketMetadata` for an outbound GPU tensor."""
    fp = hashlib.sha256(source_model_id.encode("utf-8")).hexdigest()[:16]
    return PacketMetadata(
        kind=kind,
        source_model_id=source_model_id,
        model_fingerprint=fp,
        shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
    )


class LatentGuardError(ValueError):
    """Raised when an inbound latent/delta tensor violates safety invariants."""


class LatentGuard(nn.Module):
    """Target-side sanitizer for foreign latent, KV, or fast-weight delta tensors.

    Guards against numerical corruption and out-of-distribution latent injections
    by rejecting NaN/Inf values and clamping row-wise L2 norms to `max_norm`.
    """

    def __init__(self, max_norm: float = 20.0, reject_non_finite: bool = True) -> None:
        super().__init__()
        if max_norm <= 0.0:
            raise ValueError("max_norm must be positive.")
        self.max_norm = max_norm
        self.reject_non_finite = reject_non_finite

    @torch.no_grad()
    def sanitize(self, tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Validate and norm-clamp `tensor` along its last dimension.

        Returns ``(sanitized_tensor, was_clamped)``.
        """
        if self.reject_non_finite and not torch.isfinite(tensor).all():
            raise LatentGuardError("Inbound tensor contains NaN or Inf values.")

        norms = tensor.float().norm(dim=-1, keepdim=True)
        needs_clamp = bool((norms > self.max_norm).any().item())
        if not needs_clamp:
            return tensor, False

        scale = torch.clamp(self.max_norm / (norms + 1e-6), max=1.0).to(tensor.dtype)
        return tensor * scale, True


class CrossModelProjector(nn.Module):
    """Cross-model latent/KV adapter with optional shared hub (`N^2 -> 2N` scaling).

    When `hub_dim` is set, maps ``d_src -> hub_dim -> d_dst`` so heterogeneous models
    only require one encoder and one decoder into a shared latent hub.
    """

    def __init__(
        self,
        d_src: int,
        d_dst: int,
        hub_dim: int | None = None,
        guard_max_norm: float = 20.0,
    ) -> None:
        super().__init__()
        self.d_src = d_src
        self.d_dst = d_dst
        self.hub_dim = hub_dim
        self.guard = LatentGuard(max_norm=guard_max_norm)

        if hub_dim is None:
            self.proj: nn.Module = nn.Linear(d_src, d_dst, bias=False)
        else:
            self.proj = nn.Sequential(
                nn.Linear(d_src, hub_dim, bias=False),
                nn.RMSNorm(hub_dim),
                nn.Linear(hub_dim, d_dst, bias=False),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Sanitize inbound source tensor `x` and project into target hidden space."""
        clean_x, clamped = self.guard.sanitize(x)
        return self.proj(clean_x), clamped
