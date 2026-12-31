#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${root}"
bash scripts/ci-setup.sh
mkdir -p build tests/generated
bash scripts/rattle-build.sh gld_kilngen_rattle build/gld-kilngen-rattle src/main.rs
./build/gld-kilngen-rattle --schema testdata/schema/point.json --out tests/generated
./build/gld-kilngen-rattle --schema testdata/schema/message.json --out tests/generated
