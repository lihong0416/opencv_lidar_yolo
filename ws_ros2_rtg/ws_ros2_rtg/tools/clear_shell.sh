#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLEAR_SCRIPT="$SCRIPT_DIR/vscode_tool/clear_all_service.sh"

# 内存使用率阈值，超过该值则执行清理脚本
THRESHOLD=60

# 时间区间设置，时间区间内执行有条件的清理脚本（24小时制，包含起止小时）
START_HOUR=8
END_HOUR=23

if [[ ! -x "$CLEAR_SCRIPT" ]]; then
	echo "clear_all_service.sh not found or not executable: $CLEAR_SCRIPT" >&2
	exit 1
fi

mem_percent=$(free -m | awk 'NR==2 { if ($2==0) {print 0} else {printf "%d", ( ($2-$7) * 100 ) / $2 } }')

echo "Current memory usage: ${mem_percent}%"

if (( mem_percent > THRESHOLD )); then
	current_hour=$(date +%H)
	current_hour=${current_hour#0}
	current_hour=${current_hour:-0}

	if (( START_HOUR <= END_HOUR )); then
		in_window=$(( current_hour >= START_HOUR && current_hour <= END_HOUR ))
	else
		# 跨午夜区间，例如 22-6
		in_window=$(( current_hour >= START_HOUR || current_hour <= END_HOUR ))
	fi

	if (( in_window )); then
		"$CLEAR_SCRIPT" 3G
		echo "Memory usage exceeded ${THRESHOLD}%, executed clear_all_service.sh with 3G threshold."
	else
		"$CLEAR_SCRIPT"
		echo "Memory usage exceeded ${THRESHOLD}%, executed clear_all_service.sh with default threshold."
	fi
fi
