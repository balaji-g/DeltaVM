# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Tiered GPU weight pager bridging Rust's `SlabPager` to CUDA HBM, Pinned Host DRAM, and NVMe.

Architecture:
    * Control plane (`deltavm._core.SlabPager`, Rust): owns virtual page tables,
      CoW refcounting, O(log N) LRU eviction, and batch pinning. Emits pure integer
      `DmaOp` and `CowCopyOp` plans with zero raw GPU pointers.
    * Data plane (`TieredWeightPager`, Python/CUDA): pre-allocates contiguous L0 VRAM
      and L1 pinned host DRAM slabs, executes async H2D/D2H transfers on a dedicated
      `dma_stream`, synchronizes `compute_stream` via `cudaEvent`, and persists L2 cold
      pages atomically to NVMe as raw binary tensors (no pickle).
"""

from __future__ import annotations

import ctypes
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch

from deltavm._core import CowCopyOp, DmaOp, SlabPager, SlabStats
from deltavm.kernels.sgmv import paged_lora_add_


class TieredWeightPager:
    """Three-tier (L0 HBM <-> L1 Pinned Host DRAM <-> L2 NVMe) mutable weight pager."""

    def __init__(
        self,
        slots_per_agent: int,
        hbm_capacity_slots: int,
        host_capacity_slots: int,
        d_in: int,
        d_out: int,
        rank: int,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        nvme_dir: str | Path | None = None,
    ) -> None:
        self.slots_per_agent = slots_per_agent
        self.hbm_capacity_slots = hbm_capacity_slots
        self.host_capacity_slots = host_capacity_slots
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.dtype = dtype
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("TieredWeightPager requires a CUDA device.")

        self._pager = SlabPager(slots_per_agent, hbm_capacity_slots, host_capacity_slots)

        self._owns_nvme_dir = nvme_dir is None
        if nvme_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="deltavm_nvme_")
            self.nvme_dir = Path(self._tmp_dir.name)
        else:
            self._tmp_dir = None
            self.nvme_dir = Path(nvme_dir)
            self.nvme_dir.mkdir(parents=True, exist_ok=True)

        # L0 VRAM hot slabs (coalesced on wide dimensions for Triton SGMV).
        self.a_hbm = torch.zeros(
            (hbm_capacity_slots, rank, d_in), dtype=dtype, device=self.device
        )
        self.b_hbm = torch.zeros(
            (hbm_capacity_slots, rank, d_out), dtype=dtype, device=self.device
        )

        # L1 pinned host DRAM warm slabs (DMA-capable page-locked memory).
        self.a_host = torch.zeros(
            (host_capacity_slots, rank, d_in), dtype=dtype, pin_memory=True
        )
        self.b_host = torch.zeros(
            (host_capacity_slots, rank, d_out), dtype=dtype, pin_memory=True
        )

        self.dma_stream = torch.cuda.Stream(device=self.device)

        # Runtime counters for observability and benchmarks.
        self.dma_evict_hbm_to_host = 0
        self.dma_evict_host_to_nvme = 0
        self.dma_load_host_to_hbm = 0
        self.dma_load_nvme_to_hbm = 0
        self.cow_copies = 0

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def stats(self) -> SlabStats:
        return self._pager.stats()

    def slot_tier(self, agent_id: int, slot_id: int) -> str:
        return self._pager.slot_tier(agent_id, slot_id)

    def create_agent(self, timescale: str = "fast") -> int:
        """Allocate a new agent with zero-initialized fast-weight slots in L0 HBM."""
        agent_id, dma_ops, hbm_slots = self._pager.create_agent(timescale)
        self._execute_dma_ops(dma_ops)
        for s in hbm_slots:
            self.a_hbm[s].zero_()
            self.b_hbm[s].zero_()
        return agent_id

    def fork_agent(self, parent_id: int) -> int:
        """O(slots) copy-on-write fork of an agent's live neural weights (zero bytes copied)."""
        return self._pager.fork_agent(parent_id)

    def snapshot_agent(self, agent_id: int) -> list[int]:
        """Mark agent pages immutable and persist their raw tensors atomically to L2 NVMe."""
        locs = self._pager.snapshot_agent(agent_id)
        # Ensure all prior GPU writes and DMA copies are visible before reading snapshot bytes.
        torch.cuda.current_stream(self.device).synchronize()
        self.dma_stream.synchronize()

        page_ids: list[int] = []
        for loc in locs:
            page_ids.append(loc.page_id)
            path = self._nvme_path(loc.page_id)
            if path.exists():
                continue
            if loc.tier == "hbm" and loc.hbm_slot is not None:
                a_cpu = self.a_hbm[loc.hbm_slot].cpu()
                b_cpu = self.b_hbm[loc.hbm_slot].cpu()
                self._write_nvme_raw(loc.page_id, a_cpu, b_cpu)
            elif loc.tier == "pinned_host" and loc.host_slot is not None:
                self._write_nvme_raw(
                    loc.page_id, self.a_host[loc.host_slot], self.b_host[loc.host_slot]
                )
        return page_ids

    def drop_agent(self, agent_id: int) -> int:
        """Drop an agent and reclaim any unreferenced HBM, pinned host, and NVMe pages."""
        freed_pages, nvme_to_delete = self._pager.drop_agent(agent_id)
        for page_id in nvme_to_delete:
            path = self._nvme_path(page_id)
            if path.exists():
                path.unlink()
        return len(freed_pages)

    def commit_external_delta(
        self,
        agent_id: int,
        new_a: torch.Tensor,
        new_b: torch.Tensor,
        timescale: str = "slow",
    ) -> list[int]:
        """Atomically swap `agent_id`'s pages to externally consolidated GPU tensors.

        Used when a background consolidation worker delivers updated weights via
        `latentsock` (CUDA IPC / NCCL). Any CoW-forked children referencing old pages
        stay completely untouched; uniquely owned old pages are reclaimed immediately.
        """
        expected_a = (self.slots_per_agent, self.rank, self.d_in)
        expected_b = (self.slots_per_agent, self.rank, self.d_out)
        if tuple(new_a.shape) != expected_a or tuple(new_b.shape) != expected_b:
            raise ValueError(
                f"External delta shape mismatch: got {tuple(new_a.shape)} / {tuple(new_b.shape)}, "
                f"expected {expected_a} / {expected_b}"
            )

        plan = self._pager.replace_agent_pages(agent_id, timescale)
        self._execute_dma_ops(plan.dma_ops)

        # Copy incoming GPU delta tensors D2D into the freshly allocated HBM slab slots.
        a_src = new_a.to(device=self.device, dtype=self.dtype, non_blocking=True)
        b_src = new_b.to(device=self.device, dtype=self.dtype, non_blocking=True)
        for slot_idx, hbm_slot in enumerate(plan.new_hbm_slots):
            self.a_hbm[hbm_slot].copy_(a_src[slot_idx], non_blocking=True)
            self.b_hbm[hbm_slot].copy_(b_src[slot_idx], non_blocking=True)

        for page_id in plan.nvme_pages_to_delete:
            path = self._nvme_path(page_id)
            if path.exists():
                path.unlink()

        return list(plan.new_hbm_slots)

    def export_agent_tensors(self, agent_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather an agent's current `(A, B)` pages into contiguous GPU tensors for IPC."""
        resolved = self.prepare_batch([agent_id])[0]
        idx_t = torch.tensor(resolved, dtype=torch.long, device=self.device)
        return (
            self.a_hbm.index_select(0, idx_t).contiguous(),
            self.b_hbm.index_select(0, idx_t).contiguous(),
        )

    def prepare_write_slot(self, agent_id: int, slot_id: int) -> tuple[int, bool]:
        """Prepare a single logical slot in HBM for mutation (performing CoW D2D copy if shared).

        Returns ``(target_hbm_slot, did_cow)``.
        """
        plan = self._pager.prepare_write(agent_id, slot_id)
        self._execute_dma_ops(plan.dma_ops)
        did_cow = plan.cow_copy is not None
        if plan.cow_copy is not None:
            self._execute_cow_copy(plan.cow_copy)
        return plan.target_hbm_slot, did_cow

    def mutate_slot(
        self,
        agent_id: int,
        slot_id: int,
        mutate_fn: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> bool:
        """Mutate one logical slot of an agent in HBM, executing a CoW D2D copy first if shared.

        Returns ``True`` if a Copy-on-Write fault occurred, ``False`` if mutated in place.
        """
        target, did_cow = self.prepare_write_slot(agent_id, slot_id)
        mutate_fn(self.a_hbm[target], self.b_hbm[target])
        return did_cow

    def prepare_batch(self, agent_ids: list[int]) -> list[list[int]]:
        """Prefetch all slots for `agent_ids` into L0 HBM and sync caller stream via event.

        Returns per-agent resolved HBM slot lists: ``agent_idx -> slot_idx -> hbm_slot``.
        """
        plan = self._pager.prepare_batch(agent_ids)
        self._execute_dma_ops(plan.dma_ops)
        return plan.agent_hbm_slots

    def forward_slot_add_(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        agent_ids: list[int],
        slot_id: int,
        scale: float = 1.0,
        resolved_slots: list[list[int]] | None = None,
    ) -> torch.Tensor:
        """Apply paged per-agent low-rank delta for logical `slot_id` into `y` in place."""
        slots = self.prepare_batch(agent_ids) if resolved_slots is None else resolved_slots
        page_indices = torch.tensor(
            [agent_slots[slot_id] for agent_slots in slots],
            dtype=torch.int32,
            device=self.device,
        )
        paged_lora_add_(y, x, self.a_hbm, self.b_hbm, page_indices, scale=scale)
        return y

    def synchronize(self) -> None:
        self.dma_stream.synchronize()
        torch.cuda.current_stream(self.device).synchronize()

    def _execute_cow_copy(self, op: CowCopyOp) -> None:
        # Runs on the caller's CUDA stream after any prerequisite DMA ops have synced.
        self.a_hbm[op.dst_hbm_slot].copy_(self.a_hbm[op.src_hbm_slot], non_blocking=True)
        self.b_hbm[op.dst_hbm_slot].copy_(self.b_hbm[op.src_hbm_slot], non_blocking=True)
        self.cow_copies += 1

    def _execute_dma_ops(self, ops: list[DmaOp]) -> None:
        if not ops:
            return

        caller_stream = torch.cuda.current_stream(self.device)
        # Ensure DMA never overwrites or evicts an HBM slot still read by `caller_stream`.
        self.dma_stream.wait_stream(caller_stream)

        for op in ops:
            kind = op.kind
            if kind == "evict_hbm_to_host":
                assert op.hbm_slot is not None and op.host_slot is not None
                with torch.cuda.stream(self.dma_stream):
                    self.a_host[op.host_slot].copy_(self.a_hbm[op.hbm_slot], non_blocking=True)
                    self.b_host[op.host_slot].copy_(self.b_hbm[op.hbm_slot], non_blocking=True)
                self.dma_evict_hbm_to_host += 1

            elif kind == "evict_host_to_nvme":
                assert op.host_slot is not None
                # Wait for any prior async D2H into `host_slot` before CPU writes NVMe file.
                self.dma_stream.synchronize()
                self._write_nvme_raw(
                    op.page_id, self.a_host[op.host_slot], self.b_host[op.host_slot]
                )
                self.dma_evict_host_to_nvme += 1

            elif kind == "load_host_to_hbm":
                assert op.host_slot is not None and op.hbm_slot is not None
                with torch.cuda.stream(self.dma_stream):
                    self.a_hbm[op.hbm_slot].copy_(self.a_host[op.host_slot], non_blocking=True)
                    self.b_hbm[op.hbm_slot].copy_(self.b_host[op.host_slot], non_blocking=True)
                self.dma_load_host_to_hbm += 1

            elif kind == "load_nvme_to_hbm":
                assert op.host_slot is not None and op.hbm_slot is not None
                # Wait before CPU overwrites the pinned staging slot with cold NVMe bytes.
                self.dma_stream.synchronize()
                self._read_nvme_raw(
                    op.page_id, self.a_host[op.host_slot], self.b_host[op.host_slot]
                )
                with torch.cuda.stream(self.dma_stream):
                    self.a_hbm[op.hbm_slot].copy_(self.a_host[op.host_slot], non_blocking=True)
                    self.b_hbm[op.hbm_slot].copy_(self.b_host[op.host_slot], non_blocking=True)
                # Ensure staging host slot is safe for immediate reuse by subsequent ops.
                self.dma_stream.synchronize()
                self.dma_load_nvme_to_hbm += 1

            else:
                raise RuntimeError(f"Unknown DmaOp kind: {kind}")

        # Non-blocking event handoff so `caller_stream` waits on `dma_stream` without CPU stall.
        ready_evt = torch.cuda.Event()
        ready_evt.record(self.dma_stream)
        caller_stream.wait_event(ready_evt)

    def _nvme_path(self, page_id: int) -> Path:
        return self.nvme_dir / f"page_{page_id:016x}.dvm"

    def _write_nvme_raw(self, page_id: int, a_cpu: torch.Tensor, b_cpu: torch.Tensor) -> None:
        path = self._nvme_path(page_id)
        tmp_path = path.with_suffix(".dvm.tmp")
        a_c = a_cpu.contiguous()
        b_c = b_cpu.contiguous()
        a_bytes = ctypes.string_at(a_c.data_ptr(), a_c.numel() * a_c.element_size())
        b_bytes = ctypes.string_at(b_c.data_ptr(), b_c.numel() * b_c.element_size())
        with open(tmp_path, "wb") as f:
            f.write(a_bytes)
            f.write(b_bytes)
        os.replace(tmp_path, path)

    def _read_nvme_raw(self, page_id: int, a_dst: torch.Tensor, b_dst: torch.Tensor) -> None:
        assert a_dst.is_contiguous() and b_dst.is_contiguous()
        path = self._nvme_path(page_id)
        raw = path.read_bytes()
        a_nbytes = a_dst.numel() * a_dst.element_size()
        b_nbytes = b_dst.numel() * b_dst.element_size()
        if len(raw) != a_nbytes + b_nbytes:
            raise RuntimeError(
                f"Corrupt NVMe page {page_id}: expected {a_nbytes + b_nbytes} bytes, got {len(raw)}"
            )
        ctypes.memmove(a_dst.data_ptr(), raw[:a_nbytes], a_nbytes)
        ctypes.memmove(b_dst.data_ptr(), raw[a_nbytes:], b_nbytes)
