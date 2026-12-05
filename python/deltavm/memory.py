# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Memory footprint and paging math for per-agent mutable fast-weight deltas."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DeltaFootprint:
    """Computed byte footprint for a single agent's low-rank fast-weight delta."""

    bytes_per_projection: int
    bytes_per_layer: int
    total_bytes: int

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024 * 1024)

    def agents_in_budget(self, budget_bytes: int) -> int:
        if self.total_bytes <= 0:
            return 0
        return budget_bytes // self.total_bytes


def estimate_lora_delta_footprint(
    num_layers: int,
    hidden_size: int,
    rank: int,
    projections_per_layer: int = 4,
    dtype_bytes: int = 2,
) -> DeltaFootprint:
    """Estimate memory required for one agent's (A, B) low-rank weight delta.

    Assumes square projections of shape ``(hidden_size, hidden_size)`` decomposed
    into ``A: (hidden_size, rank)`` and ``B: (rank, hidden_size)``.
    """
    if num_layers <= 0 or hidden_size <= 0 or rank <= 0 or projections_per_layer <= 0:
        raise ValueError("All architectural dimensions must be positive integers.")
    if dtype_bytes <= 0:
        raise ValueError("dtype_bytes must be positive.")

    bytes_per_projection = 2 * hidden_size * rank * dtype_bytes
    bytes_per_layer = bytes_per_projection * projections_per_layer
    total_bytes = bytes_per_layer * num_layers
    return DeltaFootprint(
        bytes_per_projection=bytes_per_projection,
        bytes_per_layer=bytes_per_layer,
        total_bytes=total_bytes,
    )
