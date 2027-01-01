#!/bin/bash
# Train detectors or segmentors with ViF one after another, test them and print the results.
#
#     scripts/downstream.sh detection                         # all configs of detection/configs/vif
#     scripts/downstream.sh segmentation upernet_vif_tiny     # only the named ones
#
# GPUS is the number of GPUs (8). <task>/work_dirs/<config> gets the checkpoints and the logs. The
# same command goes on with a training that was stopped and skips a config that is finished.

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." || exit 1
task=$1
gpus=${GPUS:-8}
if [ "$task" != detection ] && [ "$task" != segmentation ]; then
    echo "usage: $0 <detection|segmentation> [config ...]" >&2
    exit 1
fi
shift
cd "$task" || exit 1
names=("$@")
if [ $# = 0 ]; then
    for path in configs/vif/*_vif_*.py; do
        names+=("$(basename "$path" .py)")
    done
fi

# Size and cost, training, and the tests of the best checkpoint; segmentors also with many scales.
run() {
    local config=configs/vif/$1.py
    local out=work_dirs/$1
    local best
    python ../scripts/complexity.py "$config" > "$out/complexity.log" 2>&1
    bash tools/dist_train.sh "$config" "$gpus" --resume >> "$out/train.log" 2>&1 || return 1
    best=$(ls -t "$out"/best_*.pth | head -1)
    [ -n "$best" ] || return 1
    bash tools/dist_test.sh "$config" "$best" "$gpus" > "$out/test.log" 2>&1 || return 1
    if [ "$task" = segmentation ]; then
        bash tools/dist_test.sh "$config" "$best" "$gpus" --tta > "$out/test_ms.log" 2>&1 || return 1
    fi
    touch "$out/done"
}

failed=0
for name in "${names[@]}"; do
    mkdir -p "work_dirs/$name"
    if [ -f "work_dirs/$name/done" ]; then
        echo "$name is finished"
        continue
    fi
    echo "$(date '+%F %T') $name"
    if ! run "$name"; then
        echo "$name failed, see $task/work_dirs/$name" >&2
        failed=1
    fi
done
python ../scripts/collect.py work_dirs
exit "$failed"
