set -euo pipefail

runtime_dir="${SNN_RUNTIME_DIR:-$HOME/snn-ckks-runtime}"
uv_command="${UV_COMMAND:-$(command -v uv || printf '%s' "$HOME/.local/bin/uv")}"
for command in git cmake ninja g++ "$uv_command"; do
    command -v "$command" >/dev/null || { printf 'Missing command %s\n' "$command" >&2; exit 1; }
done

mkdir -p "$runtime_dir"
if [[ ! -x "$runtime_dir/.venv/bin/python" ]]; then
    "$uv_command" venv --python 3.12 "$runtime_dir/.venv"
fi
"$uv_command" pip install --python "$runtime_dir/.venv/bin/python" \
    torch==2.10.0 torchvision==0.25.0 --index https://download.pytorch.org/whl/cu128

if [[ ! -d "$runtime_dir/openfhe-src/.git" ]]; then
    git clone --depth 1 --branch v1.6.1 \
        https://github.com/openfheorg/openfhe-development.git "$runtime_dir/openfhe-src"
fi
git -C "$runtime_dir/openfhe-src" submodule update --init --depth 1 third-party/cereal
cmake -S "$runtime_dir/openfhe-src" -B "$runtime_dir/openfhe-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$runtime_dir/openfhe" \
    -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
    -DGIT_SUBMOD_AUTO=OFF -DWITH_NATIVEOPT=ON
cmake --build "$runtime_dir/openfhe-build" --parallel "${SNN_BUILD_JOBS:-4}"
cmake --install "$runtime_dir/openfhe-build"
