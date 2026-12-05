# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""DeltaVM Python/Triton/CUDA execution plane."""

from deltavm.memory import DeltaFootprint, estimate_lora_delta_footprint

__all__ = ["DeltaFootprint", "estimate_lora_delta_footprint"]
__version__ = "0.1.0-dev"
