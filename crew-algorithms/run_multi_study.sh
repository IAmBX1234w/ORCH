#!/usr/bin/env bash
# Ceiling test on the four-team, two-helicopters-down level.
# Arms are interleaved (A B C A B C) so slow drift in API speed hits all three evenly.
#   tmux new -d -s orch_multi 'cd /mnt/c/Users/iamaw/Downloads/ORCH/crew-algorithms && bash run_multi_study.sh'
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
for pass in 1 2; do
  for conf in orch_multi_baseline.conf orch_multi_naive.conf orch_multi_balanced.conf; do
    echo "=== $(date '+%F %T') pass $pass: $conf ==="
    bash run_ORCH_preset_check.sh "$conf"
  done
done
echo "=== $(date '+%F %T') multi study complete ==="
