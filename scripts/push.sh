#!/usr/bin/env bash
# 通过 Wi-Fi 将编译产物 akars 和/或 akars.toml 远程推送到板端 /root/（无需插拔 SD 卡）。
#
# 前置：板端已连上 Wi-Fi（默认热点 PicoClaw-Car，板端 IP 192.168.50.1），
# 且板端已运行：
#   cd /root && ./akars serve --no-hw --dir /root --listen 0.0.0.0:8080
# （首次还没更新到带 --dir/--no-hw 的新版 akars 时，请先用 ./scripts/pull.sh 从板端 wget 拉取一次。）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AKARS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_PATH="${AKARS_DIR}/target/riscv64gc-unknown-linux-musl/release/akars"
CFG_PATH="${AKARS_DIR}/akars.toml"

HOST="${AKARS_BOARD:-192.168.50.1:8080}"
DO_BUILD=0
PUSH_BIN=1
PUSH_CFG=1
EXTRA_FILES=()

usage() {
    cat <<'EOF'
Usage: ./scripts/push.sh [OPTIONS] [FILE ...]

Options:
  --build           推送前先执行 ./scripts/build.sh 交叉编译
  --host HOST:PORT  板端地址（默认 192.168.50.1:8080，也可用环境变量 AKARS_BOARD）
  --bin-only        只推送 akars 二进制
  --config-only     只推送 akars.toml 配置
  -h, --help        显示帮助

Examples:
  ./scripts/push.sh --build             # 编译并推送 akars + akars.toml
  ./scripts/push.sh --config-only       # 只改了参数时快速同步 akars.toml
  ./scripts/push.sh my-extra.txt        # 额外推送指定文件到 /root/
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build) DO_BUILD=1; shift ;;
        --host) HOST="$2"; shift 2 ;;
        --bin-only) PUSH_BIN=1; PUSH_CFG=0; shift ;;
        --config-only) PUSH_BIN=0; PUSH_CFG=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; usage; exit 2 ;;
        *) EXTRA_FILES+=("$1"); shift ;;
    esac
done

if [[ ${DO_BUILD} -eq 1 ]]; then
    "${SCRIPT_DIR}/build.sh"
fi

upload_one() {
    local src="$1"
    local name="$2"
    if [[ ! -f "${src}" ]]; then
        echo "[push] missing local file: ${src}" >&2
        exit 1
    fi
    local size
    size="$(wc -c < "${src}" | tr -d ' ')"
    echo "[push] uploading ${name} (${size} bytes) -> http://${HOST}/api/files/${name}"
    curl --fail --silent --show-error --connect-timeout 5 --max-time 60 \
        -X PUT --data-binary "@${src}" \
        "http://${HOST}/api/files/${name}"
    echo
}

if [[ ${PUSH_BIN} -eq 1 ]]; then
    upload_one "${BIN_PATH}" "akars"
fi
if [[ ${PUSH_CFG} -eq 1 ]]; then
    upload_one "${CFG_PATH}" "akars.toml"
fi
for f in "${EXTRA_FILES[@]}"; do
    upload_one "${f}" "$(basename "${f}")"
done

echo "[push] done (atomic write + sync completed on board)."
