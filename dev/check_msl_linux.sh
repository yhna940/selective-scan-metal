#!/usr/bin/env bash
# C++ syntax/type check of selective_scan.metal against dev/msl_shim (no Metal
# toolchain needed). Catches typos, wrong types and bad template instantiations;
# the real check is compiling on a Mac (dev/build_local.py or kernel-builder).
# dev/cpu_ops.py goes further and runs the kernels on the CPU.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../selective-scan-metal/selective_scan.metal"
tmp="$(mktemp -d)"
# Explicit instantiations carry [[host_name]], which plain C++ rejects there, and
# [[threadgroup(0)]] does not survive the shim's address-space macros.
sed -E -e 's/\[\[host_name\([^]]*\)\]\]//' -e 's/\[\[threadgroup\(0\)\]\]//' "$src" > "$tmp/selective_scan.cpp"
clang++ -std=c++20 -fsyntax-only -Wall -Wno-unknown-attributes -Wno-unused-variable \
  -I "$here/msl_shim" "$tmp/selective_scan.cpp"
echo "MSL shim check passed"
