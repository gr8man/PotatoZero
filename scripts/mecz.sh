#!/usr/bin/env bash
# Wspólne uruchamianie meczów fastchess. KAŻDY mecz (SPRT, kotwice, mecze ręczne) idzie
# przez ten skrypt, więc zawsze:
#   - zapisuje wszystkie partie do <katalog>/partie.pgn (z węzłami, seldepth i nps),
#   - pisze strumień zdarzeń <katalog>/zdarzenia.ndjson dla podglądu na żywo
#     (scripts/podglad.py, strona http://127.0.0.1:8765),
#   - zapisuje wyjście fastchess do <katalog>/wynik.txt, log do fastchess.log
#     i stan do wznowienia do stan.json,
#   - pilnuje wspólnego limitu: wszystkie mecze razem grają najwyżej CPU - 1 partii naraz.
#
# Użycie: scripts/mecz.sh <nazwa> <argumenty fastchess bez -pgnout/-events/-log/-config>
# Katalog: OUT albo data/mecze/<data>-<nazwa>.
set -euo pipefail
cd "$(dirname "$0")/.."

name=${1:?podaj nazwę meczu}; shift

# Wspólny limit dla wszystkich meczów: łącznie najwyżej (CPU - 1) partii naraz
# (LIMIT_PARTII nadpisuje). Mecz dostaje tyle, ile zostało wolnych miejsc; gdy nie ma
# ani jednego, czeka. Działające mecze sprawdzamy po argumencie -concurrency ich fastchess.
limit=${LIMIT_PARTII:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
args=("$@")
want=1; ci=-1
for i in "${!args[@]}"; do
  if [[ ${args[$i]} == -concurrency ]]; then ci=$((i + 1)); want=${args[$ci]}; fi
done
busy() {
  # `|| true`: bez działającego fastchess pgrep/grep zwracają 1, a pipefail + set -e
  # zakończyłyby cały skrypt bez komunikatu.
  { pgrep -a -f '(^|/)fastchess ' || true; } | { grep -oE -- '-concurrency [0-9]+' || true; } |
    awk '{s += $2} END {print s + 0}'
}
mkdir -p data/mecze
exec 9> data/mecze/.blokada-limitu
flock 9
waited=0
while (( limit - $(busy) < 1 )); do
  (( waited )) || echo "Wszystkie miejsca zajęte ($limit partii naraz) — czekam na koniec innego meczu..."
  waited=1; sleep 10
done
free=$(( limit - $(busy) ))
conc=$(( want < free ? want : free ))
(( conc < want )) && echo "Równoległość $want -> $conc (limit $limit partii naraz, zajęte $(busy))"
if (( ci >= 0 )); then args[$ci]=$conc; else args+=(-concurrency "$conc"); fi

out=${OUT:-data/mecze/$(date +%Y%m%d-%H%M%S)-$name}
mkdir -p "$out"
printf '%s\n' "$name" > "$out/nazwa.txt"
echo "Mecz '$name' -> $out ($conc partii naraz; podgląd: scripts/podglad.py)"

# `9>&-`: fastchess i tee nie mogą odziedziczyć deskryptora blokady (inaczej trzymałyby
# ją przez cały mecz i kolejne mecze czekałyby mimo wolnych miejsc).
{
  tools/fastchess/fastchess "${args[@]}" \
    -pgnout file="$out/partie.pgn" nodes=true seldepth=true nps=true \
    -events file="$out/zdarzenia.ndjson" info=true interval=1000 \
    -log file="$out/fastchess.log" level=warn \
    -config outname="$out/stan.json" \
    2>&1 | tee "$out/wynik.txt"
} 9>&- &
# Blokada trwa, aż fastchess będzie widoczny dla kolejnych meczów.
for _ in $(seq 50); do pgrep -f -- "outname=$out/stan.json" > /dev/null && break; sleep 0.1; done
exec 9>&-
wait
