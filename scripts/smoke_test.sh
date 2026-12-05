#!/bin/sh
# Lenspeak M6 smoke test: headless cinema-master run on a generated noisy
# 720p clip + noisy speech WAV, ffprobe-verified (codecs, frames, A/V
# duration match, ~-14 LUFS). Exits non-zero on any failure.
# Usage: ./scripts/smoke_test.sh [--release]
set -eu
MODE=""
if [ "${1:-}" = "--release" ]; then
    MODE="--release"
fi
# shellcheck disable=SC2086
cargo run -p app-ui $MODE -- --smoke-test
