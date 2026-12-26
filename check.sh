#!/usr/bin/env bash
# Looks for the fault that made a training go wrong: ./check.sh [name=night] [matches=500]
set -euo pipefail
cd "$(dirname "$0")"
export CARGO_HOME=$PWD/.tools/cargo RUSTUP_HOME=$PWD/.tools/rustup
RUSTFLAGS="-C target-cpu=native" "$CARGO_HOME/bin/cargo" build --release --quiet --bin check
target/release/check "runs/${1:-night}" "${2:-500}"
