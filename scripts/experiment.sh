set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_dir="${SNN_RUNTIME_DIR:-$HOME/snn-ckks-runtime}"
dataset="${2:-all}"
export PYTHONDONTWRITEBYTECODE=1

case "$dataset" in
    all) datasets=(mnist fashion-mnist cifar10) ;;
    mnist|fashion-mnist|cifar10) datasets=("$dataset") ;;
    *) printf 'Unknown dataset %s\n' "$dataset" >&2; exit 2 ;;
esac

case "${1:-}" in
    train)
        "$runtime_dir/.venv/bin/python" -u "$project_dir/training/train.py" \
            --dataset "$dataset" --config "$project_dir/config/experiment.json" \
            --data "$runtime_dir/data" --results "$project_dir/results"
        ;;
    build)
        cmake -S "$project_dir/inference" -B "$runtime_dir/inference-build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$runtime_dir/openfhe"
        cmake --build "$runtime_dir/inference-build" --parallel "${SNN_BUILD_JOBS:-4}"
        ;;
    infer)
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
        for name in "${datasets[@]}"; do
            record="$project_dir/results/$name"
            "$runtime_dir/inference-build/snn_ckks" "$record/model.txt" "$record/samples.txt" \
                "$record" "${SNN_LANES:-32}" "${SNN_LIMIT:-100}" "${SNN_DEPTH:-18}"
        done
        ;;
    report)
        "$runtime_dir/.venv/bin/python" "$project_dir/scripts/report.py" "$project_dir/results"
        ;;
    latency)
        "$runtime_dir/.venv/bin/python" "$project_dir/scripts/latency.py" \
            --binary "$runtime_dir/inference-build/snn_ckks" --threads "${OMP_NUM_THREADS:-8}" \
            --depth "${SNN_DEPTH:-18}"
        ;;
    *)
        printf 'Usage: bash scripts/experiment.sh {train|build|infer|report|latency} [all|mnist|fashion-mnist|cifar10]\n' >&2
        exit 2
        ;;
esac
