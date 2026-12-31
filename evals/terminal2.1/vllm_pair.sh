#!/usr/bin/env bash
# One direct decoder, one producer/consumer pair, or both.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
refill=$(realpath -e "${REFILL:?set REFILL to the refresh checkout}")
harbor=${HARBOR_PYTHON:?set HARBOR_PYTHON to the Harbor environment python}
python="$refill/serving/.venv-vllm-dev/bin/python"
decoder=$(realpath -e "${1:?pass the dequantized decoder directory}")
stage=$(realpath -e "${2:?pass the final refresh stage directory}")
out=$(realpath -m "${3:?pass a fresh output directory}")
library=$(realpath -e "${4:?pass the compiled Q8_1 library}")
IFS=, read -ra gpus <<< "${GPUS:?set GPUS to producer,consumer,control device indices}"
mode=${MODE:-both}
case "$mode" in
    both) roles=(producer consumer control); offsets=(1 2 3) ;;
    nixl) roles=(producer consumer); offsets=(1 2) ;;
    decoder) roles=(control); offsets=(3) ;;
    *) echo "Invalid MODE" >&2; exit 1 ;;
esac
test "${#gpus[@]}" = "${#roles[@]}"
declare -A used
for gpu in "${gpus[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ && ! -v used[$gpu] ]]
    used[$gpu]=1
    test "$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
done
port=${GATEWAY_PORT:-19750}
[[ "$port" =~ ^[1-9][0-9]{3,4}$ && "$port" -lt 65433 ]]
mkdir "$out"
export PYTHONUNBUFFERED=1
args=(--mode "$mode" --reserve-gib "${RESERVE_GIB:-0}" --port "$port" --consumer "$((port + 2))" --parallel "${PARALLEL:-6}" --out "$out/eval")
if [[ -n ${SHARD:-} ]]; then args+=(--shard "$SHARD"); fi
if [[ ${PROBE:-0} == 1 ]]; then test "$mode" = both; fi
"$harbor" "$here/run_vllm.py" "${args[@]}" --dry-run
"$harbor" "$here/verify_pair.py" --decoder "$decoder" --stage "$stage" > "$out/weights.json"
cat "$out/weights.json"
CUDA_VISIBLE_DEVICES=${gpus[0]} ODP_Q8_LIB="$library" "$python" "$here/ggml_q8.py"

pids=()
stop() {
    local pid
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for i in "${!roles[@]}"; do
    role=${roles[i]}
    "$python" "$here/serve_vllm.py" --refill "$refill" --q8 "$library" --gpu "${gpus[i]}" \
        --port "$((port + offsets[i]))" --role "$role" --decoder "$decoder" \
        --prefiller "$stage/checkpoints/prefill-nvfp4" > "$out/$role.log" 2>&1 &
    pids+=("$!")
done
"$python" "$here/pd_gateway.py" --port "$port" --producer "$((port + 1))" \
    --consumer "$((port + 2))" --control "$((port + 3))" --log "$out/requests.jsonl" > "$out/gateway.log" 2>&1 &
pids+=("$!")
for i in "${!roles[@]}"; do
    until curl --noproxy '*' -fs "http://127.0.0.1:$((port + offsets[i]))/health" >/dev/null; do
        for pid in "${pids[@]}"; do kill -0 "$pid"; done
        sleep 3
    done
    grep -F 'ODP activation audit:' "$out/${roles[i]}.log"
done
for pid in "${pids[@]}"; do kill -0 "$pid"; done
if [[ ${PROBE:-0} == 1 ]]; then
    "$harbor" "$here/run_vllm.py" "${args[@]}" --probe
    exit 0
fi
"$harbor" "$here/run_vllm.py" "${args[@]}"
"$harbor" "$here/report.py" "$out/eval" | tee "$out/report.txt"
