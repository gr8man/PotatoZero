#!/usr/bin/env bash
# Pobiera domyślną sieć z siec.txt (release na GitHubie) do data/siec/, sprawdza SHA-256
# i wypisuje ścieżkę do pliku (na stdout; komunikaty na stderr).
#
#   scripts/pobierz_siec.sh            # sieć z siec.txt
#   scripts/pobierz_siec.sh pz002 SUMA # konkretna sieć
#
# Gdy plik już jest i suma się zgadza, nic nie pobiera. Najpierw zwykły link do pliku release,
# potem (gdy nie działa) API GitHuba — oba bez logowania, repo jest publiczne.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_GH=${REPO_GH:-gr8man/PotatoZero}

if [ $# -ge 2 ]; then
  nazwa=$1; suma=$2
else
  read -r nazwa suma < <(grep -vE '^\s*(#|$)' siec.txt | head -n1)
fi
plik=data/siec/$nazwa.nnue
mkdir -p data/siec

zgodna() { [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$suma" ]; }

if ! zgodna "$plik"; then
  echo "Pobieram sieć $nazwa..." >&2
  tmp=$(mktemp "data/siec/.$nazwa.XXXXXX")
  trap 'rm -f "$tmp"' EXIT
  if ! curl -fsSL -o "$tmp" "https://github.com/$REPO_GH/releases/download/$nazwa/$nazwa.nnue" 2> /dev/null; then
    id=$(curl -fsSL "https://api.github.com/repos/$REPO_GH/releases/tags/$nazwa" | tr -d ' \n' |
      grep -oE '"id":[0-9]+,"node_id":"RA_' | grep -oE '[0-9]+' | head -n1 || true)
    [ -n "$id" ] || { echo "Brak release $nazwa w $REPO_GH" >&2; exit 1; }
    curl -fsSL -H 'Accept: application/octet-stream' -o "$tmp" \
      "https://api.github.com/repos/$REPO_GH/releases/assets/$id"
  fi
  zgodna "$tmp" || { echo "Zła suma SHA-256 sieci $nazwa" >&2; exit 1; }
  mv "$tmp" "$plik"
  trap - EXIT
fi
realpath "$plik"
