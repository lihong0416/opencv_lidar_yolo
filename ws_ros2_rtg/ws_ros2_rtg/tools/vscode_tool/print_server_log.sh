#!/bin/bash
set -euo pipefail

green() { echo -e "\033[32m$1\033[0m"; }

OUT_FILE=${OUT_FILE:-"$HOME/ws_ros2_rtg/tools/vscode_tool/print_out.log"}

# VS Code server 的 Node.js 进程统计（只统计根进程，子进程合并到根）
ps -eo pid=,ppid=,rss=,vsz=,cmd= \
| awk '
function is_node(cmd) {
    return cmd ~ /(^|\/)node(js)?([[:space:]]|$)/
}
function is_vscode_server(cmd) {
    return cmd ~ /vscode-server/ || cmd ~ /\.vscode-server/
}
function find_root(pid,    cur, parent) {
    cur = pid
    while (cur in all_ppid) {
        parent = all_ppid[cur]
        if (!(parent in node_set)) break
        cur = parent
    }
    return cur
}
{
    pid=$1
    ppid=$2
    rss=$3
    vsz=$4
    cmd=substr($0, index($0,$5))

    all_ppid[pid]=ppid
    all_cmd[pid]=cmd

    if (!is_node(cmd) || !is_vscode_server(cmd)) next

    node_set[pid]=1
    node_rss[pid]=rss
    node_vsz[pid]=vsz
    node_cmd[pid]=cmd
}
END {
    for (pid in node_set) {
        root = find_root(pid)
        root_rss[root] += node_rss[pid]
        root_vsz[root] += node_vsz[pid]
        if (root_pids[root] == "") {
            root_pids[root] = pid
        } else {
            root_pids[root] = root_pids[root] " " pid
        }
    }

    total_rss = 0
    total_vsz = 0
    root_cnt = 0

    for (root in root_pids) {
        root_cnt++
        total_rss += root_rss[root]
        total_vsz += root_vsz[root]

        printf "=== 根进程PID: %-6d ===\n", root
        printf "包含进程PID: %s\n", root_pids[root]
        printf "总物理内存: %.2f MB | 总虚拟内存: %.2f MB\n", root_rss[root]/1024, root_vsz[root]/1024
        printf "核心命令路径: %s\n\n", node_cmd[root]
    }

    printf "VS Code Server Node.js 根进程 - 数量:%d | RSS: %.2f MB | VSZ: %.2f MB\n", root_cnt, total_rss/1024, total_vsz/1024
}' | tee "$OUT_FILE"

green "已完成，日志已保存到 $OUT_FILE"