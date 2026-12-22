#!/usr/bin/env bash
# Pełne sprawdzenie przed commitem i w CI (PLAN.md część 4).
# Użycie: scripts/check.sh [--heavy]
#   --heavy  dodatkowo ciężkie testy (#[ignore]) poza szkieletami `todo_*`.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== fmt";    cargo fmt --all -- --check
echo "== clippy"; cargo clippy --locked --workspace --all-targets -- -D warnings
echo "== test";   cargo test --locked --workspace --quiet
if [[ "${1:-}" == "--heavy" ]]; then
  echo "== test --ignored (bez todo_)"
  cargo test --locked --workspace --quiet -- --ignored --skip todo_
fi

echo "== bench"
# The Bench line is measured with the default net (siec.txt) built in.
evalfile=$(scripts/pobierz_siec.sh)
POTATOZERO_EVALFILE=$evalfile cargo build --locked --release --quiet -p uci
actual=$(./target/release/potatozero bench | awk '/ nodes / {print $1}')
expected=$( { git log -1 --format=%B 2>/dev/null || true; } | sed -n 's/^Bench: \([0-9]\+\).*/\1/p' | tail -1)
echo "bench: $actual węzłów (ostatni commit: ${expected:-brak})"
if [[ -n "$expected" ]]; then
  if [[ "$actual" != "$expected" ]]; then
    echo "BŁĄD: bench ($actual) różni się od ostatniego commita ($expected). Zmiana funkcjonalna => SPRT i nowy 'Bench: $actual'." >&2
    exit 1
  fi
else
  echo "UWAGA: brak 'Bench:' w ostatnim commicie." >&2
fi
echo "OK"
