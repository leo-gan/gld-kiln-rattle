#!/usr/bin/env bash
# Install the pinned unofficial Rattle compiler if this machine does not have it.
# The pin is oh-meh/rattle-unofficial-build 3237c14-1, built from
# anthropics/rattle 3237c1496bb7566637d2bacf51c67d8c984d4e56.
# It is not an Anthropic release.
set -euo pipefail
prefix="${RATTLE_PREFIX:-${HOME}/.local/rattle}"
archive_sha=4d1c2af7b9edb14b70ed5a2db8db6e2b75b8c9723425e0686201b0b14277f7ad
binary_sha=f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0
url=https://github.com/oh-meh/rattle-unofficial-build/releases/download/3237c14-1/rattle-3237c14-x86_64-linux.tar.gz
if [[ -x "${prefix}/bin/rattle" ]]; then
  got="$(sha256sum "${prefix}/bin/rattle" | awk '{print $1}')"
  if [[ "${got}" == "${binary_sha}" ]]; then
    echo "rattle ${binary_sha:0:12} already installed at ${prefix}"
    exit 0
  fi
  echo "replacing rattle at ${prefix}; binary sha was ${got}" >&2
fi
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
curl -fL --retry 3 -o "${tmp}/rattle.tar.gz" "${url}"
echo "${archive_sha}  ${tmp}/rattle.tar.gz" | sha256sum -c -
mkdir -p "$(dirname "${prefix}")"
rm -rf "${prefix}"
tar -xzf "${tmp}/rattle.tar.gz" -C "$(dirname "${prefix}")"
got="$(sha256sum "${prefix}/bin/rattle" | awk '{print $1}')"
if [[ "${got}" != "${binary_sha}" ]]; then
  echo "bin/rattle sha ${got} does not match ${binary_sha}" >&2
  exit 1
fi
echo "installed rattle at ${prefix}"
