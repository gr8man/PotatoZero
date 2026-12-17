#!/usr/bin/env bash
# Buduje silnik z siecią z siec.txt (pobraną z release na GitHubie) i wypisuje na stdout
# ścieżkę do binarki; komunikaty na stderr. SIEC=brak = bez sieci (ocena PSQT).
set -euo pipefail
cd "$(dirname "$0")/.."
SIEC=${SIEC:-$(grep -vE '^\s*(#|$)' siec.txt | head -n1 | cut -d' ' -f1)}
EVAL=
if [ "$SIEC" != brak ]; then
  EVAL=$(scripts/pobierz_siec.sh)
fi
echo "Budowanie silnika (sieć: $SIEC)..." >&2
POTATOZERO_EVALFILE=$EVAL RUSTFLAGS="-C target-cpu=native" cargo build --release -q -p uci >&2
BIN=$(realpath "${CARGO_TARGET_DIR:-target}")/release/potatozero
"$BIN" bench >&2
echo "$BIN"
