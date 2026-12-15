#!/usr/bin/env bash
# CPU checks that reuse a release build. upload_packs_runs needs a live CUDA device.
set -euo pipefail
cargo test --release --locked -p quench6k-engine --lib -- --skip loader::tests::upload_packs_runs --test-threads=1
cargo test --release --locked -p quench6k-cli --test gate
python3 -m unittest tools/test_ab.py
