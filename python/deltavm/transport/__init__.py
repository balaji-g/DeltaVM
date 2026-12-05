# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 zero-text tensor transport (`latentsock`) for DeltaVM."""

from deltavm.transport.latentsock import (
    CrossModelProjector,
    LatentGuard,
    LatentGuardError,
    PacketKind,
    PacketMetadata,
    make_metadata,
)

__all__ = [
    "CrossModelProjector",
    "LatentGuard",
    "LatentGuardError",
    "PacketKind",
    "PacketMetadata",
    "make_metadata",
]
