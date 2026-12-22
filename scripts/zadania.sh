#!/usr/bin/env bash
# Test zadań taktycznych: ile z 30 000 zadań Lichessa (books/zadania.csv) silnik rozwiązuje
# przy limicie węzłów (albo czasu) na ruch. Wypisuje wynik ogółem i w przedziałach rankingu, zapisuje
# wynik każdego zadania i porównuje z poprzednim przebiegiem tego samego silnika.
#
#   scripts/zadania.sh              # aktualny v3 z tego katalogu (z siecią z siec.txt)
#   scripts/zadania.sh v2           # chess_v2 (najnowsza data/bin/chess_v2-*)
#   scripts/zadania.sh ŚCIEŻKA      # dowolna binarka UCI
#   LIMIT=3000 scripts/zadania.sh   # szybki przegląd: 3000 zadań z całego zakresu trudności
#   CZAS=100 scripts/zadania.sh     # limit czasu zamiast węzłów (ms na ruch)
#
# Zmienne: WEZLY (węzłów na ruch, domyślnie 50000 jak w .github/workflows/zadania.yml),
# CZAS (ms na ruch; ustawiony = limit czasu zamiast węzłów), WATKI (domyślnie liczba rdzeni - 1),
# LIMIT. Wyniki: data/zadania/<silnik>[-<N>n|-<T>ms]-<data>.csv (porównanie z najnowszym
# wcześniejszym plikiem tego silnika i tego limitu). Limit węzłów daje wynik powtarzalny,
# niezależny od obciążenia i maszyny, ale nie widzi szybkości (nps); limit czasu ją widzi,
# lecz zależy od obciążenia: wtedy porównywać przebiegi na wolnej maszynie.
set -euo pipefail
cd "$(dirname "$0")/.."

WEZLY=${WEZLY:-50000}
CZAS=${CZAS:-}
WATKI=${WATKI:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
cel=${1:-v3}

# Polecenie `zadania` pochodzi z aktualnego v3 (budowa z siecią z siec.txt).
BIN=$(scripts/zbuduj_silnik.sh 2> /dev/null)

silnik=()
case $cel in
  v3)
    nazwa=v3-$(git rev-parse --short HEAD)
    git diff --quiet HEAD -- crates || nazwa=$nazwa-zmiany
    ;;
  v2)
    sciezka=$(ls -t data/bin/chess_v2-* 2> /dev/null | head -n1 || true)
    [ -n "$sciezka" ] || { echo "brak binarki chess_v2 w data/bin/" >&2; exit 1; }
    silnik=(--silnik "$sciezka")
    nazwa=$(basename "$sciezka")
    ;;
  *)
    [ -x "$cel" ] || { echo "nie ma takiej binarki: $cel" >&2; exit 1; }
    silnik=(--silnik "$cel")
    nazwa=$(basename "$cel")
    ;;
esac
[ -n "${LIMIT:-}" ] && nazwa=$nazwa-l$LIMIT
if [ -n "$CZAS" ]; then
  tryb=(--czas "$CZAS"); nazwa=$nazwa-${CZAS}ms
else
  tryb=(--nodes "$WEZLY"); nazwa=$nazwa-${WEZLY}n
fi

mkdir -p data/zadania
poprzedni=$(ls -t data/zadania/"$nazwa"-2*.csv 2> /dev/null | head -n1 || true)
wynik=data/zadania/$nazwa-$(date +%Y%m%d-%H%M).csv
porownaj=()
[ -n "$poprzedni" ] && porownaj=(--porownaj "$poprzedni")
limit=()
[ -n "${LIMIT:-}" ] && limit=(--limit "$LIMIT")

"$BIN" zadania "${tryb[@]}" --threads "$WATKI" "${silnik[@]}" "${limit[@]}" \
  --wynik "$wynik" "${porownaj[@]}"
