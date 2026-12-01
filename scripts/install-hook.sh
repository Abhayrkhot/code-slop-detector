#!/usr/bin/env bash
# Install or remove the slopdet pre-commit hook in git repositories.
#   scripts/install-hook.sh REPO...              install (rerun to update)
#   scripts/install-hook.sh --uninstall REPO...  remove
# The hook is a copy of src/slopdet/client.py (standard library only). A pre-commit hook that is
# already there is kept as pre-commit.local and still runs first.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)/src/slopdet/client.py"
mode=install
if [ "${1:-}" = "--uninstall" ]; then mode=uninstall; shift; fi
[ $# -gt 0 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
for repo in "$@"; do
  hooks=$(git -C "$repo" rev-parse --path-format=absolute --git-path hooks)
  hook="$hooks/pre-commit"
  ours=false
  [ -f "$hook" ] && grep -q "slopdet pre-commit hook" "$hook" && ours=true
  if [ "$mode" = install ]; then
    mkdir -p "$hooks"
    if [ -e "$hook" ] && [ "$ours" = false ]; then
      if [ -e "$hook.local" ]; then echo "$repo: pre-commit and pre-commit.local both exist; skipped" >&2; continue; fi
      mv "$hook" "$hook.local"
      echo "$repo: kept the existing hook as pre-commit.local"
    fi
    install -m 0755 "$src" "$hook"
    echo "$repo: installed"
  elif [ "$ours" = true ]; then
    rm "$hook"
    [ ! -e "$hook.local" ] || mv "$hook.local" "$hook"
    echo "$repo: removed"
  else
    echo "$repo: no slopdet hook"
  fi
done
