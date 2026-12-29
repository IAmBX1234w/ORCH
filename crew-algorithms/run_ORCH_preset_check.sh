#!/usr/bin/env bash
# PRESET BASELINE: same launcher, config and key files as run_ORCH_generated.sh, but with the
# HAND-WRITTEN hierarchy for each level, read straight from run_ORCH.sh (TEAM_CONFIGS).
# Use it for the preset arm and for repeating runs to measure run-to-run variation:
# list a seed more than once in SEEDS_OVERRIDE. Each run keeps its own console log.
#
# Originally copied from:
# ORCH with an LLM-GENERATED team hierarchy (no hand-written TEAM_CONFIGS).
# The generator proposes a hierarchy from the mission and worker counts, and the
# existing structure critic reviews it (up to 5 attempts) unless CRITIC=false.
#
# All settings live in a config file, all API keys in a keys file:
#   orch_generated.conf   experiment + model settings (edit this)
#   api_keys.txt          one NVIDIA key per line (copy api_keys.example.txt)
#
# Foreground:  bash run_ORCH_generated.sh [config-file]
# Background:  bash run_ORCH_generated_background.sh [config-file]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${1:-$SCRIPT_DIR/orch_generated.conf}"
[[ "$CONFIG_FILE" == /* ]] || CONFIG_FILE="$PWD/$CONFIG_FILE"

# Defaults, overridden by the config file.
CRITIC=true
MANAGER_TYPE=both
RESTRUCTURE=none
RESTRUCTURE_APPLY=approved   # critic mode: approved = only critic-approved structures | last = also the last proposal (ORCH's own startup behaviour)
CRITIC_VERSION=original   # critic prompt version: original | capability | rubric (see utils.CRITIC_VERSIONS)
LEVELS="Transport_Helicopter_Down Suppress_Fire_Extinguish_Rapid_Growth"
SEEDS_OVERRIDE=""
MODEL="nvidia/nemotron-3.5-super-vl-120b-a12b"
URL="https://integrate.api.nvidia.com/v1"
KEYS_FILE="api_keys.txt"
ORCH_LLM_RPM=40
NO_GRAPHICS=true
ORCH_PYTHON=""

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Config file not found: $CONFIG_FILE" >&2
  exit 2
fi
# tr strips Windows line endings so files saved in Notepad still work.
set -a
# shellcheck disable=SC1090
source <(tr -d '\r' < "$CONFIG_FILE")
set +a

case "$CRITIC" in
  true|false) ;;
  *) echo "CRITIC must be true or false (got: $CRITIC)" >&2; exit 2 ;;
esac
case "$RESTRUCTURE" in
  none|stranded_carrier|balanced_carrier|critic) ;;
  *) echo "RESTRUCTURE must be none, stranded_carrier, balanced_carrier or critic (got: $RESTRUCTURE)" >&2; exit 2 ;;
esac
case "$RESTRUCTURE_APPLY" in
  approved|last) ;;
  *) echo "RESTRUCTURE_APPLY must be approved or last (got: $RESTRUCTURE_APPLY)" >&2; exit 2 ;;
esac
case "$CRITIC_VERSION" in
  original|capability|rubric) ;;
  *) echo "CRITIC_VERSION must be original, capability or rubric (got: $CRITIC_VERSION)" >&2; exit 2 ;;
esac
case "$MANAGER_TYPE" in
  both|horizontal|full) ;;
  *) echo "MANAGER_TYPE must be both, horizontal or full (got: $MANAGER_TYPE)" >&2; exit 2 ;;
esac

read -r -a PRESETS <<< "$LEVELS"

# Hand-written hierarchy for a level, taken from the TEAM_CONFIGS line in run_ORCH.sh.
# Only that one line is read; nothing else in run_ORCH.sh (including its key) is used.
preset_team_config () {
  local line value
  line="$(grep -m1 -F "TEAM_CONFIGS[\"$1\"]=" "$SCRIPT_DIR/run_ORCH.sh" | tr -d '\r')"
  [[ -n "$line" && "$line" != \#* ]] || return 1
  value="${line#*=\'}"
  printf '%s' "${value%\'}"
}

declare -A SEEDS
SEEDS["Cut_Trees_Sparse_small"]="375 483 43 6370 9964"
SEEDS["Cut_Trees_Sparse_large"]="212 981 1530 5382 9405"
SEEDS["Cut_Trees_Lines_small"]="9259 4881 8456 59497 66768"
SEEDS["Cut_Trees_Lines_large"]="820 5406 6503 7328 2747"
SEEDS["Scout_Fire_small"]="4651 6841 7593 1012 8528"
SEEDS["Scout_Fire_large"]="5324 3603 8592 43126 70576"
SEEDS["Transport_Firefighters_small"]="283 2461 2478 7622 7647"
SEEDS["Transport_Firefighters_large"]="741 7305 9528 8079 6232"
SEEDS["Rescue_Civilians_Known_Location_small"]="9502 3972 6545 5884 8491"
SEEDS["Rescue_Civilians_Known_Location_large"]="7979 1539 2269 7152 5226"
SEEDS["Suppress_Fire_Contain"]="3761 3207 1841 2943 425"
SEEDS["Suppress_Fire_Extinguish"]="1975 4936 6216 2817 6628"
SEEDS["Rescue_Civilians_Search_and_Rescue"]="966 7377 7285 6505 1286"
SEEDS["Suppress_Fire_Locate_and_Suppress"]="5280 2142 2628 2276 524"
SEEDS["Suppress_Fire_Locate_Deploy_Suppress"]="6309 3821 6117 8747 2397"
SEEDS["Rescue_Civilians_Search_Rescue_Transport"]="8208 150 2577 7419 2318"
SEEDS["Full_Game"]="6434 9424 9500 8378 6543"
SEEDS["Scout_Fire_Drone_Lost"]="42 137 256 8362 8503"
SEEDS["Transport_Helicopter_Down"]="42 137 256 6272 8510"
SEEDS["Transport_Helicopter_Down_Early"]="42 137 256 6272 8510"
SEEDS["Transport_Helicopter_Down_Multi"]="42 137 256 6272 8510"
SEEDS["Rescue_Civilians_Surprise"]="42 137 256 5478 4792"
SEEDS["Suppress_Fire_Extinguish_Second_Fire"]="42 8778 4977 6979 1167"
SEEDS["Suppress_Fire_Contain_Water_Source"]="6124 1393 5217 8643 4977"
SEEDS["Suppress_Fire_Extinguish_Rapid_Growth"]="42 137 256 1960 3429"
SEEDS["Scale_Level_Simple"]="42 137 256 503 819"
SEEDS["Scale_Level_Complex"]="42 137 256 503 819"

# ---- API keys: read from the keys file, never from this script -----------------
# The background launcher hands keys over in ORCH_API_KEYS (private, one-use file);
# in that case the keys file is not read again.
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

if [[ -z "${ORCH_API_KEYS:-}" ]]; then
  ORCH_API_KEYS="$(read_keys_file "$KEYS_PATH" | awk '!seen[$0]++')"
fi
ORCH_API_KEY="$(printf '%s\n' "$ORCH_API_KEYS" | head -n 1)"
KEY_COUNT="$(printf '%s\n' "$ORCH_API_KEYS" | grep -c . || true)"

if [[ "$URL" == "https://integrate.api.nvidia.com/v1" && ( -z "$ORCH_API_KEY" || "$ORCH_API_KEY" == "EMPTY" ) ]]; then
  echo "No NVIDIA API key found. Put one key per line in: $KEYS_PATH" >&2
  echo "(copy api_keys.example.txt to api_keys.txt first)" >&2
  exit 2
fi
if printf '%s\n' "$ORCH_API_KEYS" | grep -qE '[[:space:]]|^Bearer'; then
  echo "A key in $KEYS_PATH has spaces or a Bearer prefix. Paste only the key value." >&2
  exit 2
fi

export ORCH_API_KEY ORCH_API_KEYS
MODEL_FAMILY="custom"
[[ "$URL" == https://api.openai.com/* ]] && MODEL_FAMILY="gpt"
MODEL_LOG_NAME="${MODEL##*/}"
GPU_IDS=(0)  # This machine has one CUDA GPU.
NUM_GPUS=${#GPU_IDS[@]}
ALGOS=("ORCH")
MAX_JOBS=1

# Per-key request budget (the client caps NVIDIA at 40 per key).
export ORCH_LLM_RPM

# Separate folder per condition so preset logs are never overwritten.
COND="preset_check"
[[ "$RESTRUCTURE" != "none" ]] && COND="${COND}_restructure"
[[ "$RESTRUCTURE" == "critic" ]] && COND="${COND}_${CRITIC_VERSION}_apply${RESTRUCTURE_APPLY}"
LOG_DIR="$SCRIPT_DIR/experiment_logs/${MODEL_LOG_NAME}"

mkdir -p "$LOG_DIR"
echo "Logging experiments to: $LOG_DIR (condition: ${COND})"
echo "Config: $CONFIG_FILE | API keys loaded: $KEY_COUNT"

run_job () {
  local preset=$1
  local seed=$2
  local algo=$3
  local gpu_id=$4
  local log_file="$LOG_DIR/${algo}_${COND}/${preset}/seed${seed}_$(date +%m%d-%H%M%S).log"
  local team_cfg
  if ! team_cfg="$(preset_team_config "$preset")"; then
    echo "No preset TEAM_CONFIGS entry for $preset in run_ORCH.sh; skipping." >&2
    return 1
  fi
  local status

  mkdir -p "$(dirname "$log_file")"

  echo "Starting: $algo | $preset | seed=$seed | GPU=$gpu_id | cond=$COND | log=$log_file"

  {
    echo "Starting: $algo | $preset | seed=$seed | GPU=$gpu_id"
    echo "Log file: $log_file"
    echo "Team config: PRESET (hand-written, from run_ORCH.sh) | $team_cfg"
    echo "LLM request budget: $ORCH_LLM_RPM/min per key, $KEY_COUNT key(s) (NVIDIA capped at 40/min per key)"
    echo

    # No ++envs.team_config here: that would force a preset hierarchy.
    # ++ adds keys that are absent from the base config (graph, manager_type).
    CUDA_VISIBLE_DEVICES="$gpu_id" "${ORCH_PYTHON:-python}" -u -m crew_algorithms.wildfire_alg.algorithms.${algo} \
      envs.level=$preset \
      envs.seed=$seed \
      envs.collaboration_mode=ai_control \
      envs.llm_model="$MODEL_FAMILY" \
      envs.model_name="$MODEL" \
      envs.llm_url="$URL" \
      envs.no_graphics="$NO_GRAPHICS" \
      "$team_cfg" \
      ++envs.restructure="$RESTRUCTURE" \
      ++envs.manager_type="$MANAGER_TYPE" \
      ++llms.use_structure_critic="$CRITIC" \
      ++llms.critic_version="$CRITIC_VERSION" \
      ++envs.restructure_apply="$RESTRUCTURE_APPLY"

    status=$?
    echo
    if (( status == 0 )); then
      echo "Finished: $algo | $preset | seed=$seed"
    else
      echo "Failed: $algo | $preset | seed=$seed | exit=$status"
    fi
  } > "$log_file" 2>&1

  return "$status"
}

job_count=0
job_id=0

for preset in "${PRESETS[@]}"; do
  if [[ -z "${SEEDS[$preset]:-}" ]]; then
    echo "Unknown level '$preset' (no seeds defined); skipping." >&2
    continue
  fi
  for algo in "${ALGOS[@]}"; do
    for seed in ${SEEDS_OVERRIDE:-${SEEDS[$preset]}}; do

      gpu_id=${GPU_IDS[$(( job_id % NUM_GPUS ))]}
      ((job_id++))

      run_job "$preset" "$seed" "$algo" "$gpu_id" &

      ((job_count++))

      sleep 5

      # Wait when MAX_JOBS are running
      if (( job_count >= MAX_JOBS )); then
        wait -n
        ((job_count--))
      fi

    done
  done
done

# Wait for all remaining jobs
wait

echo "All experiments completed."
