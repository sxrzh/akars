#!/usr/bin/env bash
# 宿主机起一个临时 HTTP 文件服务，供板端通过 Wi-Fi 用 wget 拉取 akars / akars.toml。
# 特别适合：刚刷完带 Wi-Fi 的 starryos.uimg 后，板端旧版 akars 还没有 --dir 上传功能时的首次同步。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AKARS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PORT="${1:-8000}"
HOST_IP="${2:-192.168.50.2}"

echo "[pull] serving ${AKARS_DIR} on http://${HOST_IP}:${PORT}/"
echo
echo "在板端串口执行以下命令即可原子更新 akars 与 akars.toml："
cat <<EOF
  killall akars 2>/dev/null || true
  wget -O /root/akars.new http://${HOST_IP}:${PORT}/target/riscv64gc-unknown-linux-musl/release/akars && chmod +x /root/akars.new && mv /root/akars.new /root/akars
  wget -O /root/akars.toml.new http://${HOST_IP}:${PORT}/akars.toml && mv /root/akars.toml.new /root/akars.toml
  sync
EOF
echo
echo "按 Ctrl+C 停止服务。"
cd "${AKARS_DIR}"
exec python3 -m http.server "${PORT}" --bind 0.0.0.0
