#!/usr/bin/env bash
# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MISSING=0

while IFS= read -r -d '' file; do
    head_block="$(head -n 5 "$file")"
    if [[ "$head_block" != *"Copyright 2026 balaji-g"* ]] || \
       [[ "$head_block" != *"SPDX-License-Identifier: Apache-2.0"* ]]; then
        echo "MISSING HEADER: ${file#"$ROOT_DIR"/}"
        MISSING=1
    fi
done < <(find "$ROOT_DIR" \
    -path "$ROOT_DIR/.git" -prune -o \
    -path "$ROOT_DIR/target" -prune -o \
    -path "$ROOT_DIR/.venv" -prune -o \
    -type f \( -name "*.rs" -o -name "*.py" -o -name "*.cu" -o -name "*.cuh" -o -name "*.sh" \) \
    -print0)

if [[ "$MISSING" -ne 0 ]]; then
    echo "Header check failed."
    exit 1
fi

echo "All source files have valid Copyright and SPDX-License-Identifier headers."
