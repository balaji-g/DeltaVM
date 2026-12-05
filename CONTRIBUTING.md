# Contributing to DeltaVM

Thank you for your interest in contributing to **DeltaVM**!

## License & Copyright Headers

DeltaVM is licensed under the **Apache License, Version 2.0** (`Apache-2.0`).
By submitting a pull request, you agree that your contributions are licensed
under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).

Every new source file (`.rs`, `.py`, `.cu`, `.cuh`, `.sh`) must begin with the
SPDX header:

```text
// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0
```

(using `#` comments for Python/shell files). Run `./scripts/check_headers.sh`
before opening a PR.

## Public-Repository Hygiene

* **Never commit secrets**, API tokens, `.env` files, or model checkpoints.
* **No machine-specific paths or hostnames** in source code, scripts, or docs.
* **Reproducible benchmarks:** any performance number added to documentation
  must reference a runnable script in `bench/` and note exact hardware/software
  versions.

## Development Checks

```bash
# License header check
./scripts/check_headers.sh

# Rust control plane
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Python / Triton execution plane
uv run pytest
```
