# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest
from deltavm.memory import estimate_lora_delta_footprint


def test_rfc001_3b_footprint_matches_spec() -> None:
    # RFC-001 example: 36 layers, hidden=2048, rank=8, 4 projections, BF16 (2B) -> 9.0 MiB
    fp = estimate_lora_delta_footprint(
        num_layers=36,
        hidden_size=2048,
        rank=8,
        projections_per_layer=4,
        dtype_bytes=2,
    )
    assert fp.bytes_per_projection == 64 * 1024
    assert fp.bytes_per_layer == 256 * 1024
    assert fp.total_mib == pytest.approx(9.0)
    assert fp.agents_in_budget(2 * 1024**3) == 227


def test_invalid_dimensions_raise() -> None:
    with pytest.raises(ValueError):
        estimate_lora_delta_footprint(num_layers=0, hidden_size=2048, rank=8)
