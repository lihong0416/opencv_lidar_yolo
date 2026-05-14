#!/bin/bash
set -euo pipefail

# 脚本名称：clean-vscode-remote-node.sh
# 功能：清理宿主机上所有远程VSCode相关的Node.js服务进程及残留文件
# 优化点：完整输出待清理进程的PID和CMD（命令行）信息

# 定义远程VSCode进程特征关键词
VSCODE_REMOTE_KEYWORDS=(
    "vscode-server"
    "code-server"
    "remote-ssh"
    "remote-containers"
    ".vscode-server/bin"
    ".cursor-server"
)

# 颜色输出函数（增强可读性）
red() { echo -e "\033[31m$1\033[0m"; }
green() { echo -e "\033[32m$1\033[0m"; }
yellow() { echo -e "\033[33m$1\033[0m"; }
blue() { echo -e "\033[34m$1\033[0m"; } # 新增蓝色用于标注CMD

# 可选参数：RES占用阈值（默认单位KB，可带K/M/G后缀），仅终止大于阈值的进程
THRESHOLD_ARG="${1:-}"
THRESHOLD_KB=""
if [ -n "$THRESHOLD_ARG" ]; then
    if [[ "$THRESHOLD_ARG" =~ ^[0-9]+$ ]]; then
        THRESHOLD_KB="$THRESHOLD_ARG"
    elif [[ "$THRESHOLD_ARG" =~ ^([0-9]+)([KkMmGg])$ ]]; then
        NUM="${BASH_REMATCH[1]}"
        UNIT="${BASH_REMATCH[2]}"
        case "$UNIT" in
            K|k) THRESHOLD_KB="$NUM" ;;
            M|m) THRESHOLD_KB=$((NUM * 1024)) ;;
            G|g) THRESHOLD_KB=$((NUM * 1024 * 1024)) ;;
        esac
    else
        red "参数格式错误：$THRESHOLD_ARG"
        yellow "用法：$0 [RES阈值]  (例如：$0 500000 或 $0 512M)"
        exit 1
    fi
fi

# 检查是否为root用户（避免权限不足）
# if [ "$(id -u)" -ne 0 ]; then
#     yellow "警告：建议使用root权限运行，否则可能无法清理其他用户的VSCode远程进程"
#     read -p "是否继续以当前用户运行？(y/n) " -n 1 -r
#     echo
#     if [[ ! $REPLY =~ ^[Yy]$ ]]; then
#         exit 1
#     fi
# fi

# 步骤1：查找并列出相关进程（包含PID和完整CMD）
green "===== 步骤1：查找远程VSCode相关Node.js进程 ====="
# 组合关键词为grep过滤条件
FILTER=$(IFS="|"; echo "${VSCODE_REMOTE_KEYWORDS[*]}")

# 查找进程：提取PID、RES(KB)和完整CMD，排除grep自身进程，只保留node相关
# 用awk将PID、RES和CMD拼接（使用TAB分隔，避免CMD含空格导致拆分）
PROCESS_LIST=$(ps -eo pid=,rss=,cmd= | awk -v re="$FILTER" 'BEGIN{IGNORECASE=1} $0 ~ re && $0 ~ /node/ {pid=$1; rss=$2; $1=$2=""; cmd=$0; sub(/^ +/, "", cmd); print pid "\t" rss "\t" cmd}')

if [ -z "$PROCESS_LIST" ]; then
    green "未找到任何远程VSCode相关的Node.js进程"
else
    yellow "找到以下相关进程："
    echo "----------------------------------------"
    # 遍历进程列表，拆分PID、RES和CMD并展示
    while IFS=$'\t' read -r PID RSS_KB CMD; do
        if ! [[ "$RSS_KB" =~ ^[0-9]+$ ]]; then
            blue "PID: $PID | RES: ?KB | CMD: $CMD"
            continue
        fi
        if [ -n "$THRESHOLD_KB" ] && [ "$RSS_KB" -le "$THRESHOLD_KB" ]; then
            blue "PID: $PID | RES: ${RSS_KB}KB | CMD: $CMD | 跳过（低于阈值）"
        else
            blue "PID: $PID | RES: ${RSS_KB}KB | CMD: $CMD"
        fi
    done <<< "$PROCESS_LIST"
    echo "----------------------------------------"

    # 步骤2：终止进程
    green "\n===== 步骤2：终止相关进程 ====="
    # 再次遍历进程列表，处理终止逻辑
    while IFS=$'\t' read -r PID RSS_KB CMD; do
        if ! [[ "$RSS_KB" =~ ^[0-9]+$ ]]; then
            yellow "跳过进程：PID=$PID | RES读取失败 | CMD=$CMD"
            continue
        fi
        if [ -n "$THRESHOLD_KB" ] && [ "$RSS_KB" -le "$THRESHOLD_KB" ]; then
            yellow "跳过进程：PID=$PID | RES=${RSS_KB}KB | CMD=$CMD"
            continue
        fi
        yellow "处理进程：PID=$PID | RES=${RSS_KB}KB | CMD=$CMD"
        # 先尝试优雅终止（SIGTERM）
        if kill -15 "$PID" 2>/dev/null; then
            # 等待1秒，检查进程是否已终止
            sleep 1
            if ! ps -p "$PID" >/dev/null; then
                green "✅ 进程 $PID 已优雅终止"
            else
                # 优雅终止失败，强制终止（SIGKILL）
                kill -9 "$PID" 2>/dev/null && green "✅ 进程 $PID 已强制终止" || red "❌ 进程 $PID 终止失败"
            fi
        else
            red "❌ 进程 $PID 终止失败（可能已不存在）"
        fi
    done <<< "$PROCESS_LIST"
fi

# 步骤3：清理残留的VSCode Server临时文件（可选）
# green "\n===== 步骤3：清理VSCode Server残留文件 ====="
# # 常见的VSCode Server目录（你可根据实际情况调整）
# VSCODE_SERVER_DIRS=(
#     "/home/dnt/.vscode-server"
# )

# for DIR in "${VSCODE_SERVER_DIRS[@]}"; do
#     if ls "$DIR" 1>/dev/null 2>&1; then
#         yellow "清理目录：$DIR"
#         rm -rf "$DIR" 2>/dev/null && green "✅ 目录 $DIR 清理完成" || red "❌ 目录 $DIR 清理失败（权限不足？）"
#     else
#         green "ℹ️ 目录 $DIR 不存在，跳过"
#     fi
# done

green "\n===== 清理完成 ====="
green "已完成所有远程VSCode Node.js服务的清理操作"