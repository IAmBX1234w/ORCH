#!/usr/bin/env bash
# Runs the four study batches one after another (one Unity + one rate-limit budget at a time).
# Order alternates baseline / restructure so slow drift in API speed hits both arms.
#   tmux new -d -s study 'cd ~/path/to/crew-algorithms && bash run_helidown_study.sh'
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
for conf in orch_early_preset.conf orch_early_restructure.conf orch_more_preset.conf orch_more_restructure.conf; do
  echo "=== $(date '+%F %T') starting $conf ==="
  bash run_ORCH_preset_check.sh "$conf"
done
echo "=== $(date '+%F %T') study complete ==="
