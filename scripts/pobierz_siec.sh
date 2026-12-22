#!/usr/bin/env bash
# Pobiera domyślną sieć z siec.txt (release na GitHubie) do data/siec/, sprawdza SHA-256
# i wypisuje ścieżkę do pliku (na stdout; komunikaty na stderr).
#
#   scripts/pobierz_siec.sh            # sieć z siec.txt
#   scripts/pobierz_siec.sh pz002 SUMA # konkretna sieć
#
# Gdy plik już jest i suma się zgadza, nic nie pobiera. Najpierw zwykły link do pliku release,
# potem (gdy nie działa) API GitHuba — oba bez logowania, repo jest publiczne.
# A net not released publicly yet is taken from the private repo's release (REPO_GH_DEV),
# with the token the repo was cloned with (GH_TOKEN, origin URL, git credentials, gh).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_GH=${REPO_GH:-gr8man/PotatoZero}
REPO_GH_DEV=${REPO_GH_DEV:-gr8man/PotatoZero-dev}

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
  # Asset id of <nazwa>.nnue in a repo's release <nazwa>; extra curl arguments (auth) after the repo.
  asset() {
    local repo=$1; shift
    curl -fsSL "$@" "https://api.github.com/repos/$repo/releases/tags/$nazwa" 2> /dev/null | tr -d ' \n' |
      grep -oE '"id":[0-9]+,"node_id":"RA_' | grep -oE '[0-9]+' | head -n1 || true
  }
  if ! curl -fsSL -o "$tmp" "https://github.com/$REPO_GH/releases/download/$nazwa/$nazwa.nnue" 2> /dev/null; then
    id=$(asset "$REPO_GH")
    if [ -n "$id" ]; then
      curl -fsSL -H 'Accept: application/octet-stream' -o "$tmp" \
        "https://api.github.com/repos/$REPO_GH/releases/assets/$id"
    else
      # The token the repo was cloned with: GH_TOKEN, the origin URL, git's stored
      # credentials (Pi), or the gh CLI login.
      token=${GH_TOKEN:-}
      [ -n "$token" ] || token=$(git remote get-url origin 2> /dev/null |
        sed -n 's#^https://[^:/@]*:\([^@]*\)@github\.com/.*#\1#p')
      [ -n "$token" ] || token=$(printf 'protocol=https\nhost=github.com\n\n' |
        GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=true timeout 10 git credential fill 2> /dev/null |
        sed -n 's/^password=//p' || true)
      [ -n "$token" ] || token=$(gh auth token 2> /dev/null || true)
      [ -n "$token" ] ||
        { echo "Brak release $nazwa w $REPO_GH, a bez tokenu (GH_TOKEN) nie sprawdzę $REPO_GH_DEV" >&2; exit 1; }
      id=$(asset "$REPO_GH_DEV" -H "Authorization: Bearer $token")
      [ -n "$id" ] || { echo "Brak release $nazwa w $REPO_GH ani w $REPO_GH_DEV" >&2; exit 1; }
      echo "Sieć $nazwa z prywatnego release ($REPO_GH_DEV)" >&2
      curl -fsSL -H "Authorization: Bearer $token" -H 'Accept: application/octet-stream' -o "$tmp" \
        "https://api.github.com/repos/$REPO_GH_DEV/releases/assets/$id"
    fi
  fi
  zgodna "$tmp" || { echo "Zła suma SHA-256 sieci $nazwa" >&2; exit 1; }
  mv "$tmp" "$plik"
  trap - EXIT
fi
realpath "$plik"
