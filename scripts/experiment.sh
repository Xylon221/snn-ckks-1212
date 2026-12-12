set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_dir="${SNN_RUNTIME_DIR:-$HOME/snn-ckks-runtime}"
config_path="${SNN_CONFIG:-$project_dir/config/experiment.json}"
results_dir="${SNN_RESULTS_DIR:-$project_dir/results}"
dataset="${2:-all}"
export PYTHONDONTWRITEBYTECODE=1

case "$dataset" in
    all) datasets=(mnist fashion-mnist cifar10) ;;
    mnist|fashion-mnist|cifar10) datasets=("$dataset") ;;
    *) printf 'Unknown dataset %s\n' "$dataset" >&2; exit 2 ;;
esac

read_ckks_param() {
    "$runtime_dir/.venv/bin/python" -c "import json; print(json.load(open('$config_path'))['ckks']['$1'])"
}

case "${1:-}" in
    train)
        "$runtime_dir/.venv/bin/python" -u "$project_dir/training/train.py" \
            --dataset "$dataset" --config "$config_path" \
            --data "$runtime_dir/data" --results "$results_dir"
        ;;
    build)
        cmake -S "$project_dir/inference" -B "$runtime_dir/inference-build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$runtime_dir/openfhe"
        cmake --build "$runtime_dir/inference-build" --parallel "${SNN_BUILD_JOBS:-4}"
        ;;
    infer)
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
        lanes="${SNN_LANES:-$(read_ckks_param lanes)}"
        depth="${SNN_DEPTH:-$(read_ckks_param depth)}"
        first_mod="${SNN_FIRST_MOD:-$(read_ckks_param first_mod_bits)}"
        scaling_mod="${SNN_SCALING_MOD:-$(read_ckks_param scaling_mod_bits)}"
        for name in "${datasets[@]}"; do
            record="$results_dir/$name"
            "$runtime_dir/inference-build/snn_ckks" "$record/model.txt" "$record/samples.txt" \
                "$record" "$lanes" "${SNN_LIMIT:-100}" "$depth" "$first_mod" "$scaling_mod"
        done
        ;;
    report)
        "$runtime_dir/.venv/bin/python" "$project_dir/scripts/report.py" "$results_dir"
        ;;
    prune-mnist)
        baseline="$project_dir/results/n8192/mnist"
        output="$project_dir/results/mnist-pruning"
        profile="$project_dir/config/experiment_n8192.json"
        "$runtime_dir/.venv/bin/python" -u "$project_dir/training/prune_mnist.py" \
            --config "$profile" --data "$runtime_dir/data" --baseline "$baseline" --output "$output"
        "$runtime_dir/.venv/bin/python" -u "$project_dir/scripts/benchmark_mnist_pruning.py" \
            --config "$profile" --binary "$runtime_dir/inference-build/snn_ckks" \
            --baseline "$baseline" --output "$output"
        ;;
    *)
        printf 'Usage: bash scripts/experiment.sh {train|build|infer|report|prune-mnist} [all|mnist|fashion-mnist|cifar10]\n' >&2
        exit 2
        ;;
esac
