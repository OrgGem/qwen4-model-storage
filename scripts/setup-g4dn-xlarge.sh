#!/usr/bin/env bash
# Chuẩn bị host AWS EC2 g4dn.xlarge:
#   1. Tự nhận diện & mount ổ local NVMe 125 GB (Instance Store) vào /mnt/nvme
#   2. Tạo swapfile 8 GB trên NVMe (vùng đệm an toàn cho 16 GiB RAM)
#   3. Tải model Qwen4-35B-A3B + mmproj-F16.gguf từ S3 (nếu truyền S3_MODEL_URI) hoặc HuggingFace
#
# Cách dùng:
#   sudo ./scripts/setup-g4dn-xlarge.sh
#   sudo QUANT=UD-IQ1_S ./scripts/setup-g4dn-xlarge.sh
#   sudo S3_MODEL_URI=s3://my-bucket/models/Qwen4-35B-A3B ./scripts/setup-g4dn-xlarge.sh

set -euo pipefail

MOUNT_DIR="${MOUNT_DIR:-/mnt/nvme}"
MODEL_DIR="${MOUNT_DIR}/models/Qwen4-35B-A3B"
QUANT="${QUANT:-UD-IQ2_XS}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-F16.gguf}"
HF_REPO="${HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
S3_MODEL_URI="${S3_MODEL_URI:-}"
SWAP_GB="${SWAP_GB:-8}"
TARGET_USER="${SUDO_USER:-$USER}"

echo "=== [1/3] Detecting AWS EC2 NVMe Instance Store ==="
NVME_DEV="$(lsblk -dnpo NAME,MODEL | awk '/Amazon EC2 NVMe Instance Storage/ {print $1; exit}')"

if [[ -z "${NVME_DEV}" ]]; then
    echo "[ERROR] Không tìm thấy ổ 'Amazon EC2 NVMe Instance Storage' (kiểm tra lsblk)." >&2
    exit 1
fi
echo "[INFO] Found NVMe instance store: ${NVME_DEV}"

if ! mountpoint -q "${MOUNT_DIR}"; then
    if ! blkid "${NVME_DEV}" >/dev/null 2>&1; then
        echo "[INFO] Formatting ${NVME_DEV} as ext4..."
        mkfs.ext4 -F -m 0 "${NVME_DEV}"
    fi
    mkdir -p "${MOUNT_DIR}"
    mount -o noatime "${NVME_DEV}" "${MOUNT_DIR}"
    echo "[INFO] Mounted ${NVME_DEV} -> ${MOUNT_DIR}"
else
    echo "[INFO] ${MOUNT_DIR} is already mounted."
fi

mkdir -p "${MODEL_DIR}"
chown -R "${TARGET_USER}:${TARGET_USER}" "${MOUNT_DIR}"

echo "=== [2/3] Configuring ${SWAP_GB} GiB NVMe swap safety net (for 16 GiB RAM) ==="
SWAP_FILE="${MOUNT_DIR}/swapfile"
if [[ "${SWAP_GB}" -gt 0 ]] && ! swapon --show=NAME | grep -qx "${SWAP_FILE}"; then
    if [[ ! -f "${SWAP_FILE}" ]]; then
        fallocate -l "${SWAP_GB}G" "${SWAP_FILE}"
        chmod 600 "${SWAP_FILE}"
        mkswap "${SWAP_FILE}"
    fi
    swapon "${SWAP_FILE}"
    sysctl -w vm.swappiness=10 >/dev/null
    echo "[INFO] Enabled ${SWAP_GB} GiB swap at ${SWAP_FILE} (vm.swappiness=10)"
else
    echo "[INFO] Swap already active or disabled (SWAP_GB=${SWAP_GB})."
fi

echo "=== [3/3] Fetching Qwen4-35B-A3B (${QUANT} + ${MMPROJ_FILE}) ==="
if [[ -n "${S3_MODEL_URI}" ]]; then
    echo "[INFO] Syncing from S3: ${S3_MODEL_URI} -> ${MODEL_DIR}"
    sudo -u "${TARGET_USER}" aws s3 sync "${S3_MODEL_URI}" "${MODEL_DIR}" --only-show-errors
else
    echo "[INFO] Downloading from HuggingFace: ${HF_REPO} (${QUANT}/*, ${MMPROJ_FILE})"
    HF_VENV="${MOUNT_DIR}/.hf-venv"
    if [[ ! -x "${HF_VENV}/bin/hf" ]]; then
        sudo -u "${TARGET_USER}" python3 -m venv "${HF_VENV}"
        sudo -u "${TARGET_USER}" "${HF_VENV}/bin/pip" install -q -U "huggingface_hub[cli]" hf_transfer
    fi
    sudo -u "${TARGET_USER}" env HF_HUB_ENABLE_HF_TRANSFER=1 \
        "${HF_VENV}/bin/hf" download "${HF_REPO}" \
        --include "${QUANT}/*" "${MMPROJ_FILE}" \
        --local-dir "${MODEL_DIR}"
fi

echo ""
echo "=== DONE ==="
echo "Models ready in: ${MODEL_DIR}"
ls -lh "${MODEL_DIR}/${QUANT}" "${MODEL_DIR}/${MMPROJ_FILE}" 2>/dev/null || ls -lh "${MODEL_DIR}"
