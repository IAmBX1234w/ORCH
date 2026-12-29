#!/usr/bin/env bash
# Preset vs generated hierarchies on Scale_Level_Complex (first 60 steps).
# Preset runs already exist (5 seeds), so only the three generated arms run here.
# Interleaved by seed (seed 42: none/critic/rubric, then seed 137, ...) so API-speed drift
# is spread across arms. Edit SEEDS to change the seeds; ARMS to drop an arm.
#   tmux new -d -s orch_complex 'cd /mnt/c/Users/iamaw/Downloads/ORCH/crew-algorithms && bash run_complex_study.sh'
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
SEEDS="${SEEDS:-42 137 256}"
ARMS="${ARMS:-orch_complex_nocritic.conf orch_complex_critic.conf orch_complex_rubric.conf}"
for seed in $SEEDS; do
  for conf in $ARMS; do
    tmp="$(mktemp --suffix=.conf)"
    sed "s/^SEEDS_OVERRIDE=.*/SEEDS_OVERRIDE=\"$seed\"/" "$conf" > "$tmp"
    echo "=== $(date '+%F %T') seed $seed: $conf ==="
    bash run_ORCH_generated.sh "$tmp"
    rm -f "$tmp"
  done
done
echo "=== $(date '+%F %T') complex study complete ==="
