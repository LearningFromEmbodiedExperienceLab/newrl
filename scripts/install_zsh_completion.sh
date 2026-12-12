#!/bin/sh
# Install zsh completion for NewRL commands and config presets.
# Each installed project is queried with its own Python interpreter.
# Source this script from zsh to enable completion in the current shell:
#   source scripts/install_zsh_completion.sh

# Zsh sets ZSH_EVAL_CONTEXT to *file* when this file is sourced. A subshell
# ``return`` is not a valid sourced-script test under bash.
_newrl_sourced=0
case ${ZSH_EVAL_CONTEXT:-} in
  *:file*) _newrl_sourced=1 ;;
esac

_newrl_fail() {
  echo "$*" >&2
  if [ "$_newrl_sourced" = 1 ]; then
    return 1
  fi
  exit 1
}

root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd) || _newrl_fail "Cannot resolve NewRL checkout" || return 1
zshrc=${ZSHRC:-"$HOME/.zshrc"}
dest=${NEWRL_COMPLETION:-"$HOME/.local/share/newrl/newrl-completion.zsh"}

python="$root/.venv/bin/python"
if [ ! -x "$python" ]; then
  _newrl_fail "Run uv sync in the NewRL checkout first." || return 1
fi
if ! "$python" "$root/scripts/generate_zsh_completion.py" "$dest"; then
  _newrl_fail "Failed to generate zsh completion" || return 1
fi

marker="# newrl-completion"
quoted=$(printf "%s" "$dest" | sed "s/'/'\\\\''/g")
source_line="$marker
source '$quoted'"
if [ -f "$zshrc" ] && grep -q "$marker" "$zshrc"; then
  echo "Already installed in $zshrc"
else
  touch "$zshrc"
  printf '\n%s\n' "$source_line" >> "$zshrc"
  echo "Added completion to $zshrc"
fi
echo "Wrote $dest"

if [ "$_newrl_sourced" = 1 ]; then
  # Enable in this zsh without re-running ~/.zshrc.
  # shellcheck disable=SC1090
  . "$dest"
  echo "Completion enabled in this shell."
else
  echo "New zsh sessions load it automatically."
  echo "Enable in this shell with: source '$dest'"
fi
