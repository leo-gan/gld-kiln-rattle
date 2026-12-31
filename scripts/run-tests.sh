#!/usr/bin/env bash
# Build the suite with the pinned Rattle compiler and run it from the repo root.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${root}"
export RATTLE_DEBUG=1
bash scripts/ci-setup.sh
mkdir -p build
python3 scripts/oracle_cases.py testdata/reference > build/oracle-bytes.json
bash scripts/rattle-build.sh kiln_tests build/kiln-tests tests/driver.rs
./build/kiln-tests
bash scripts/rattle-build.sh gld_kilngen_rattle build/gld-kilngen-rattle src/main.rs
bash scripts/check-generated.sh
bash scripts/rattle-build.sh point_roundtrip build/point-roundtrip examples/point_roundtrip.rs
./build/point-roundtrip
