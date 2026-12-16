#!/usr/bin/env bash
# 板端辅助脚本：停止正在跑的追球程序，开启 Wi-Fi 接收模式（供宿主机 ./scripts/push.sh 推送）。
# 推完后按 Ctrl+C 退出接收模式，再重新运行 ./akars 即可。
set -euo pipefail

cd /root
killall akars 2>/dev/null || true
echo "[ota] starting akars file receiver on http://0.0.0.0:8080 (dir=/root)"
echo "[ota] 宿主机连上 Wi-Fi 'PicoClaw-Car' 后运行: ./scripts/push.sh --build"
echo "[ota] 推完后按 Ctrl+C 退出，再手动启动 ./akars yolov8n_tennis_v4.cvimodel --motor /dev/ttyS1 --arm /dev/ttyS2"
exec ./akars serve --no-hw --dir /root --listen 0.0.0.0:8080
