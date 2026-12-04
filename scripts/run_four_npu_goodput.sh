#!/usr/bin/env bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python="${LMETRIC_PYTHON:-$root/.venv/bin/python}"
bins="${LMETRIC_FOUR_NPU_BINS:-$root/results/four_npu_cpu_20261201/bins}"
bins="$(realpath -m -- "$bins")"
stage="${1:-}"
if [ -n "$stage" ]; then shift; fi
case "$stage" in
  build)
    mkdir -p "$bins"
    cd "$root/blitz-router"
    for pair in lmetric-q:lmetric lmetric-m2:lmetric-m2; do
      feature="${pair%:*}"
      policy="${pair#*:}"
      features="vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,reqwest/native-tls-vendored,$feature"
      cargo +1.88.0 build --release --locked --offline -p router -j 6 --no-default-features --features "$features" 2>&1 | tee "$bins/$policy-build.log"
      install -m 755 target/release/router "$bins/$policy"
      cargo +1.88.0 test --locked --offline -p router -j 6 --no-default-features --features "$features" 2>&1 | tee "$bins/$policy-test.log"
    done
    ;;
  smoke|matrix)
    source "${LMETRIC_CANN_SET_ENV:-/usr/local/Ascend/cann/set_env.sh}"
    exec "$python" "$root/scripts/run_four_npu_goodput.py" "$stage" --bins "$bins" "$@"
    ;;
  mock|plan)
    exec "$python" "$root/scripts/run_four_npu_goodput.py" "$stage" --bins "$bins" "$@"
    ;;
  *)
    printf 'Usage: %s {build|mock|plan|smoke|matrix} [options]\n' "$0" >&2
    exit 2
    ;;
esac
