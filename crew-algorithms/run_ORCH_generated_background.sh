#!/usr/bin/env bash
# Start a generated-hierarchy ORCH batch detached from the terminal (tmux).
# Never restarts an existing run. Settings come from a config file and keys from
# the keys file named in it (see orch_generated.conf and api_keys.example.txt).
#
#   bash run_ORCH_generated_background.sh [config-file]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# tmux servers retain their own environment. Consume a private one-use file so
# credentials reach this session without putting them in command-line arguments.
if [[ "${1:-}" == "--run" ]]; then
  KEY_FILE="${2:?Missing credential handoff file}"
  CONFIG_FILE="${3:?Missing config file}"
  RUNNER_NAME="${4:-run_ORCH_generated.sh}"
  if ! ORCH_API_KEYS="$(cat -- "$KEY_FILE")" || [[ -z "$ORCH_API_KEYS" ]]; then
    rm -f -- "$KEY_FILE"
    echo "Could not read the API keys for this background session." >&2
    exit 2
  fi
  rm -f -- "$KEY_FILE"
  export ORCH_API_KEYS
  exec bash "$SCRIPT_DIR/$RUNNER_NAME" "$CONFIG_FILE"
fi

CONFIG_FILE="${1:-$SCRIPT_DIR/orch_generated.conf}"
[[ "$CONFIG_FILE" == /* ]] || CONFIG_FILE="$PWD/$CONFIG_FILE"
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Config file not found: $CONFIG_FILE" >&2
  exit 2
fi

# Defaults, overridden by the config file.
KEYS_FILE="api_keys.txt"
ORCH_LLM_RPM=40
NO_GRAPHICS=true
ORCH_PYTHON=""
TMUX_SESSION="orch_gen"
# Which runner script to start: run_ORCH_generated.sh (default) or run_ORCH_preset_check.sh.
RUNNER="run_ORCH_generated.sh"
set -a
# shellcheck disable=SC1090
source <(tr -d '\r' < "$CONFIG_FILE")
set +a
SESSION="$TMUX_SESSION"

command -v tmux >/dev/null || { echo "Install tmux in WSL before using this launcher." >&2; exit 1; }
if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "A $SESSION background session already exists. View it with: tmux attach -t $SESSION"
  exit 0
fi

PYTHON_BIN="${ORCH_PYTHON:-}"
if [[ -z "$PYTHON_BIN" && -n "${CONDA_PREFIX:-}" ]]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"
fi
if [[ -z "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$HOME/anaconda3/envs/crew/bin/python"
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Set ORCH_PYTHON in $CONFIG_FILE to the Linux Python executable in your ORCH environment." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys, openai; assert sys.platform == "linux", "Use a Linux Python environment"'

KEYS_PATH="$KEYS_FILE"
[[ "$KEYS_PATH" == /* ]] || KEYS_PATH="$SCRIPT_DIR/$KEYS_PATH"

read_keys_file () {
  local line
  [[ -f "$1" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    printf '%s\n' "$line"
  done < "$1"
}

API_KEYS="$(read_keys_file "$KEYS_PATH" | awk '!seen[$0]++')"
if [[ -z "$API_KEYS" && -t 0 ]]; then
  read -r -s -p "No keys in $KEYS_PATH. NVIDIA API key (hidden; used only for this run): " ONE_KEY
  printf '\n'
  API_KEYS="$ONE_KEY"
fi
if [[ -z "$API_KEYS" || "$API_KEYS" == "EMPTY" ]]; then
  echo "No NVIDIA API key found. Put one key per line in: $KEYS_PATH" >&2
  echo "(copy api_keys.example.txt to api_keys.txt first)" >&2
  exit 2
fi
if printf '%s\n' "$API_KEYS" | grep -qE '[[:space:]]|^Bearer'; then
  echo "A key has spaces or a Bearer prefix. Paste only the key value." >&2
  exit 2
fi

umask 077
KEY_FILE="$(mktemp /tmp/orch-key.XXXXXXXXXX)"
trap 'rm -f -- "$KEY_FILE"' EXIT
printf '%s\n' "$API_KEYS" > "$KEY_FILE"
tmux new-session -d -s "$SESSION" -c "$SCRIPT_DIR" \
  env "ORCH_PYTHON=$PYTHON_BIN" "ORCH_LLM_RPM=$ORCH_LLM_RPM" \
  "NO_GRAPHICS=$NO_GRAPHICS" bash "$SCRIPT_DIR/run_ORCH_generated_background.sh" --run "$KEY_FILE" "$CONFIG_FILE" "$RUNNER"
# The child removes the file immediately after reading it.
trap - EXIT
echo "Started the ORCH batch ($RUNNER) in the background ($(printf '%s\n' "$API_KEYS" | grep -c .) key(s)). Logs remain in experiment_logs/."
echo "View: tmux attach -t $SESSION"
echo "Detach while keeping it running: press Ctrl+B, then D."
