#!/bin/bash
# ============================================================
# 安装并配置 ptp4l 与 phc2sys 系统服务
# 适用于 Ubuntu 22.04
# Author: ChatGPT
# ============================================================

set -e

INTERFACE="ens4f1"

echo ">>> 创建 /etc/systemd/system/ptp4l.service ..."
sudo tee /etc/systemd/system/ptp4l.service > /dev/null <<EOF
[Unit]
Description=PTP IEEE 1588 Precision Time Protocol daemon (ptp4l)
After=network.target ntp.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/ptp4l -i ${INTERFACE} -l 6 -m -S
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF

echo ">>> 创建 /etc/systemd/system/phc2sys.service ..."
sudo tee /etc/systemd/system/phc2sys.service > /dev/null <<EOF
[Unit]
Description=Synchronize PTP Hardware Clock and System Time (phc2sys)
After=network.target ptp4l.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/phc2sys -c ${INTERFACE} -s CLOCK_REALTIME -O 0
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF

echo ">>> 重新加载 systemd ..."
sudo systemctl daemon-reload

echo ">>> 启用并启动 ptp4l.service ..."
sudo systemctl enable ptp4l.service
sudo systemctl start ptp4l.service

echo ">>> 启用并启动 phc2sys.service ..."
sudo systemctl enable phc2sys.service
sudo systemctl start phc2sys.service

echo ">>> 检查运行状态："
sudo systemctl --no-pager --full status ptp4l.service phc2sys.service