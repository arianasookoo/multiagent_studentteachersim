#!/usr/bin/env bash
# Runs the three setups for each seed and logs progress to runs/grid_log.txt.
# A setup whose result file already exists is skipped, and replies are cached,
# so this can be stopped and started again without losing work.
#
#   bash run_grid.sh            # seeds 0, 1 and 2
#   bash run_grid.sh 2          # only seed 2
#   EXTRA="" bash run_grid.sh   # on a machine where Ollama can use the whole GPU
cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
SEEDS="${*:-0 1 2}"
EXTRA="${EXTRA---gpu-layers 6}"
ARGS="--backend ollama $EXTRA --n-practice 6 --n-test 20"
mkdir -p runs

for s in $SEEDS; do
  for cfg in "--rounds 2" "--rounds 2 --no-critic" "--rounds 0"; do
    case "$cfg" in
      "--rounds 2") f=r2_critic ;;
      "--rounds 2 --no-critic") f=r2_nocritic ;;
      *) f=r0_critic ;;
    esac
    # Each run is saved in its own dated folder under runs/.
    if grep -qs '"n_test": 20' runs/*/"run_algebra_${f}_shared_s${s}.json"; then
      echo "=== $(date +%H:%M:%S) seed $s $cfg already done, skipped" | tee -a runs/grid_log.txt
      continue
    fi
    echo "=== $(date +%H:%M:%S) seed $s $cfg" | tee -a runs/grid_log.txt
    python simulator.py $ARGS --seed "$s" $cfg || echo "!!! failed: seed $s $cfg" | tee -a runs/grid_log.txt
    echo "=== $(date +%H:%M:%S) finished seed $s $cfg" >> runs/grid_log.txt
  done
done
echo "=== $(date +%H:%M:%S) grid done" | tee -a runs/grid_log.txt
