#!/usr/bin/env bash
# Build one Rattle crate with the pinned unofficial compiler.
# Usage: scripts/rattle-build.sh CRATE_NAME OUTPUT ROOT_RS DEP...
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo "usage: rattle-build.sh CRATE OUTPUT ROOT.rs [dep...]" >&2
  exit 2
fi
crate="$1"
output="$2"
root="$3"
shift 3
deps=("$@")
prefix="${RATTLE_PREFIX:-${HOME}/.local/rattle}"
lib="${prefix}/lib"
bin="${prefix}/bin/rattle"
if [[ ! -x "${bin}" ]]; then
  echo "rattle is not at ${bin}. Run scripts/ci-setup.sh." >&2
  exit 1
fi
args=(
  build --unproved --threads "${RATTLE_THREADS:-8}"
)
# Debug assertions make encode walk the value twice and compare lengths.
# Tests set RATTLE_DEBUG=1 so that check stays on. A normal build writes once.
if [[ "${RATTLE_DEBUG:-}" != "1" ]]; then
  args+=(--no-debug-assertions "${crate}" --no-debug-assertions kiln)
  if [[ "${RATTLE_EXTRA:-}" != *"-O3"* && "${RATTLE_EXTRA:-}" != *"--baseline"* ]]; then
    args+=(-O3 --whole-program)
  fi
fi
if [[ -n "${RATTLE_EXTRA:-}" ]]; then
  # shellcheck disable=SC2206
  extra=(${RATTLE_EXTRA})
  args+=("${extra[@]}")
fi
args+=(
  --crate-name "${crate}"
  --output "${output}"
  --library-crates core,os,access,heap,global,alloc,std
  "core=${lib}/core.rti"
  "os=${lib}/os.rti"
  "access=${lib}/access.rti"
  "heap=${lib}/heap.rti"
  "global=${lib}/global.rti"
  "alloc=${lib}/alloc.rti"
  "std=${lib}/std.rti"
)
dep_names=()
for dep in "${deps[@]}"; do
  dep_names+=("${dep}")
done
# The standard library was built against core. Every crate lists core.
joined="core,std"
if [[ ${#dep_names[@]} -gt 0 ]]; then
  joined+=",$(IFS=,; echo "${dep_names[*]}")"
fi
args+=("kiln=${PWD}/src/lib.rs,core,std")
if [[ "${crate}" != "kiln" ]]; then
  args+=("${crate}=${root},${joined},kiln")
fi
"${bin}" "${args[@]}"
echo "note: this executable was built with --unproved. No AnTT theorem covers it."
