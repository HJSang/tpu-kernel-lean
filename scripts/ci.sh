#!/usr/bin/env bash
set -euo pipefail

# 1. Independent kernel re-check of every module under TpuKernelLean/ before the axiom gate.
mapfile -t tkl_modules < <(
  find TpuKernelLean -name '*.lean' -type f | LC_ALL=C sort | sed 's/\.lean$//; s|/|.|g'
)
# The root module is not passed to leanchecker: a name that is also a directory prefix makes it
# replay every module below it in parallel (about 182 GB for the whole library, against about
# 3.5 GB for one module), which gets the job killed on a CI runner. So the root must hold nothing
# to replay: imports only.
if grep -vE '^(import TpuKernelLean\.[A-Za-z0-9_.]+)?$' TpuKernelLean.lean; then
  echo "FAIL: TpuKernelLean.lean must contain only 'import TpuKernelLean.*' lines." >&2
  exit 1
fi
# One module per process, for the same reason.
for tkl_module in "${tkl_modules[@]}"; do
  lake env leanchecker "${tkl_module}"
done
echo "OK: leanchecker replayed ${#tkl_modules[@]} modules."

# 2. Two-phase axiom/syntax/statement gate (source scan BEFORE loading library with initializers).
lake env lean --run scripts/CheckAxioms.lean --scan-only
lake env lean --run scripts/CheckAxioms.lean --check-env
bash scripts/test-gate.sh

# 3. Ledger, README registry, manifest checks, and fixture suites.
bash scripts/check-ledger.sh
bash scripts/check-readme.sh
bash scripts/check-manifest.sh --offline
bash scripts/test-checks.sh
bash scripts/test-attacks.sh
