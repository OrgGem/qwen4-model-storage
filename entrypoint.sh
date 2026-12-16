#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "[ERROR] Model file not found: ${MODEL_PATH}" >&2
    echo "        Run scripts/setup-g4dn-xlarge.sh and mount /mnt/nvme/models/Qwen4-35B-A3B to /models" >&2
    exit 1
fi

ARGS=(
    -m "${MODEL_PATH}"
    --load-mode mmap
    --lazy-mode "${LAZY_MODE}"
    -ot "per_layer_token_embd=CPU"
    -ngl 99
    -fa on
    -ctk "${CACHE_TYPE_K}"
    -ctv "${CACHE_TYPE_V}"
    -c "${CTX_SIZE}"
    -np "${PARALLEL}"
    --cache-ram 0
    -b "${BATCH_SIZE}"
    -ub "${UBATCH_SIZE}"
    --fit off
    --temp "${TEMP}"
    --top-p "${TOP_P}"
    --min-p "${MIN_P}"
    --host "${LLAMA_HOST}"
    --port "${LLAMA_PORT}"
    --metrics
)

if [[ -n "${THREADS}" ]]; then
    ARGS+=(-t "${THREADS}")
fi

if [[ -n "${THREADS_BATCH}" ]]; then
    ARGS+=(-tb "${THREADS_BATCH}")
fi

if [[ -n "${MMPROJ_PATH}" && "${MMPROJ_PATH}" != "none" ]]; then
    if [[ ! -f "${MMPROJ_PATH}" ]]; then
        echo "[ERROR] mmproj file not found: ${MMPROJ_PATH}" >&2
        exit 1
    fi
    ARGS+=(--mmproj "${MMPROJ_PATH}" --image-max-tokens "${IMAGE_MAX_TOKENS}")
fi

if [[ -n "${LLAMA_API_KEY}" ]]; then
    ARGS+=(--api-key "${LLAMA_API_KEY}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_ARGS})
    ARGS+=("${EXTRA_ARR[@]}")
fi

echo "[INFO] Starting llama-server for g4dn.xlarge (T4 sm_75)"
echo "[INFO] Model=${MODEL_PATH} | mmproj=${MMPROJ_PATH} | lazy=${LAZY_MODE} | ctx=${CTX_SIZE} | np=${PARALLEL}"

# Production API-only mode: run llama-server directly as PID 1
if [[ "${ENABLE_JEV_UI}" != "1" ]]; then
    exec /app/bin/llama-server "${ARGS[@]}"
fi

# Studio test mode: run llama-server + jev_ui.py in the same network namespace
/app/bin/llama-server "${ARGS[@]}" &
LLAMA_PID=$!

python3 /app/jev/jev_ui.py --host 0.0.0.0 --port "${JEV_UI_PORT}" &
UI_PID=$!

cleanup() {
    kill -TERM "${UI_PID}" "${LLAMA_PID}" 2>/dev/null || true
    wait "${UI_PID}" "${LLAMA_PID}" 2>/dev/null || true
}
trap cleanup SIGTERM SIGINT

wait -n "${LLAMA_PID}" "${UI_PID}"
EXIT_CODE=$?
cleanup
exit "${EXIT_CODE}"
