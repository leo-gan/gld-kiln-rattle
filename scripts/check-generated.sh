#!/usr/bin/env bash
# Regenerate the schema structs and fail if they differ from tests/generated.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${root}"
if [[ ! -x build/gld-kilngen-rattle ]]; then
  bash scripts/ci-setup.sh
  mkdir -p build
  bash scripts/rattle-build.sh gld_kilngen_rattle build/gld-kilngen-rattle src/main.rs
fi
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
./build/gld-kilngen-rattle --schema testdata/schema/point.json --out "${tmp}"
./build/gld-kilngen-rattle --schema testdata/schema/message.json --out "${tmp}"
diff -u tests/generated/Point.rs "${tmp}/Point.rs"
diff -u tests/generated/Message.rs "${tmp}/Message.rs"
