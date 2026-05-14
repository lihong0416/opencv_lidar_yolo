#!/bin/bash

# RTG节点tmux管理脚本
# 管理ROS2节点的tmux会话，支持启动和关闭所有会话
# v2.0 - 2026/03/13 - 新增模型推理中心节点，大车防撞、电气房内外侧

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 工作目录
WORKSPACE_DIR="/home/dnt/ws_ros2_rtg"

# 节点启动顺序（按顺序启动，确保依赖关系正确）
#只有在node_order配置的节点才会启动
NODE_ORDER=(
    "rtg_rtk"
    "rtg_plc"
    "rtg_imu"
    "livox_driver2"
    "livox_driver1"
    "pavo2"
    "gantry_collision_v2"
    "gantry_collision_truck_v2"
    "gantry_position"
    "person_gantry_v2"
    "person_spreader_v2"
    "truck_detect"
    "truck_ocr"
    # "20ft_side_safety"
    # "40ft_side_safety"
    "side_safety_v2"
    "board_smash_side_safety"
    "cpp_data_sync"
    "cpp_stream_center"
    "spreader_position"
    "spreader_collision"
    "stack_scan"
    "stack_land_detect"
    "stack_laser"
    "rtg_vi_main"
    "rtg_ct_main"
)

# 节点配置：会话名 -> 启动命令
declare -A NODES=(
    ["rtg_rtk"]="ros2 run rtg_rtk_package rtg_rtk_node"
    ["rtg_plc"]="ros2 run rtg_plc_package rtg_plc_node"
    ["rtg_imu"]="ros2 run rtg_imu_package rtg_imu_node"
    ["livox_driver2"]="ros2 launch /home/dnt/ws_ros2_rtg/cpp_install/share/livox_ros_driver2/launch/msg_HAP_${rtg_code}_launch.py"
    ["livox_driver1"]="ros2 launch /home/dnt/ws_ros2_rtg/cpp_install/share/livox_ros2_driver/launch/livox_lidar_msg_launch.py"
    ["pavo2"]="ros2 launch pavo2_ros2 rtg_pavo2_pcd2.launch.py"
    
    ["gantry_collision_v2"]="ros2 run algl_gantry_collision_detect_package algl_gantry_collision_detect_node_v2"
    ["gantry_collision_truck_v2"]="ros2 run algl_gantry_collision_detect_package algl_gantry_side_truck_detect_node_v2"
    ["gantry_position"]="ros2 run algl_gantry_position_package algl_gantry_position_node_new"
    ["person_gantry_v2"]="ros2 run algl_person_detect_package algl_person_detect_gantry_node_v2"
    ["person_spreader_v2"]="ros2 run algl_person_detect_package algl_person_detect_spreader_node_v2"
    
    ["truck_detect"]="ros2 run algl_truck_detect_package algl_truck_detect_node_v1_1"
    ["truck_ocr"]="ros2 run algl_truck_ocr_package algl_truck_ocr_node_v1.1"
    # ["20ft_side_safety"]="ros2 run algl_side_safety_package side_20ft_detect_node"
    # ["40ft_side_safety"]="ros2 run algl_side_safety_package side_40ft_detect_node"
    ["side_safety_v2"]="ros2 run algl_side_safety_package algl_side_safety_node_v2"
    ["board_smash_side_safety"]="ros2 run algl_side_safety_package board_smash_detect_node"

    ["stack_laser"]="ros2 run algl_stack_land_detect_package  algl_stack_land_laser_detect_node "
    ["stack_land_detect"]="ros2 run algl_stack_land_detect_package  algl_stack_land_detect_3m_node  "
    ["cpp_data_sync"]="ros2 run cpp_data_sync_package cpp_data_sync_node"
    ["cpp_stream_center"]="ros2 run cpp_stream_center_package cpp_stream_center_package"
    ["stack_scan"]="ros2 run algl_stack_scan_package algl_stack_scan_node"
    ["spreader_position"]="ros2 run cpp_algl_spreader_position_package cpp_algl_spreader_position_node"
    ["spreader_collision"]="ros2 run algl_spreader_collision_detect_package algl_spreader_collision_detect_node "
    
    ["rtg_vi_main"]="ros2 run rtg_main_package rtg_vi_node"
    ["rtg_ct_main"]="ros2 run rtg_main_package rtg_ct_node"
)

# 打印消息
print_msg() {
    echo -e "${1}${2}${NC}"
}

# 检查tmux是否安装
check_tmux() {
    if ! command -v tmux &> /dev/null; then
        print_msg $RED "错误: tmux未安装"
        exit 1
    fi
}

# 检查会话是否存在
session_exists() {
    tmux has-session -t "$1" 2>/dev/null
}

# 尽可能清理会话中的进程树，避免残留后台进程
cleanup_session_processes() {
    local session_name=$1
    local pane_targets pane_pids pane_pid child_pids

    # 递归获取某个PID的所有子孙进程（不包含自身）
    get_descendant_pids() {
        local root_pid=$1
        local children child

        children=$(pgrep -P "$root_pid" 2>/dev/null)
        for child in $children; do
            echo "$child"
            get_descendant_pids "$child"
        done
    }

    pane_targets=$(tmux list-panes -t "$session_name" -F "#{session_name}:#{window_index}.#{pane_index}" 2>/dev/null)
    pane_pids=$(tmux list-panes -t "$session_name" -F "#{pane_pid}" 2>/dev/null | awk 'NF')

    # 先发送 Ctrl+C，给 ROS2 节点一次优雅退出机会
    if [ -n "$pane_targets" ]; then
        while IFS= read -r pane_target; do
            [ -n "$pane_target" ] && tmux send-keys -t "$pane_target" C-c 2>/dev/null
        done <<< "$pane_targets"
        sleep 0.3
    fi

    # 只清理 pane 下的子孙进程，不终止 pane 自身（会话由 kill-session 统一关闭）
    for pane_pid in $pane_pids; do
        if kill -0 "$pane_pid" 2>/dev/null && command -v pgrep >/dev/null 2>&1; then
            child_pids=$(get_descendant_pids "$pane_pid" | awk 'NF' | sort -u)
            [ -n "$child_pids" ] && kill -TERM $child_pids 2>/dev/null
        fi
    done

    sleep 0.8

    for pane_pid in $pane_pids; do
        if kill -0 "$pane_pid" 2>/dev/null && command -v pgrep >/dev/null 2>&1; then
            child_pids=$(get_descendant_pids "$pane_pid" | awk 'NF' | sort -u)
            [ -n "$child_pids" ] && kill -KILL $child_pids 2>/dev/null
        fi
    done
}

# 关闭所有会话
kill_all_sessions() {
    print_msg $YELLOW "正在关闭所有tmux会话..."
    
    local sessions=$(tmux list-sessions 2>/dev/null | awk '{print $1}' | sed 's/://')
    
    if [ -z "$sessions" ]; then
        print_msg $GREEN "没有活动的会话需要关闭"
        return 0
    fi
    
    local count=0
    for session in $sessions; do
        cleanup_session_processes "$session"
        tmux kill-session -t "$session" 2>/dev/null
        if [ $? -eq 0 ]; then
            print_msg $GREEN "  已关闭会话: $session"
            ((count++))
        else
            print_msg $RED "  关闭会话失败: $session"
        fi
    done
    
    print_msg $GREEN "共关闭了 $count 个会话"
    echo
}

# 获取livox HAP启动文件路径
get_livox_driver2_launch_file() {
    local rtg_code="${rtg_code:-}"
    
    if [ -z "$rtg_code" ]; then
        print_msg $RED "错误: 环境变量 rtg_code 未设置"
        return 1
    fi
    
    local launch_file="/home/dnt/ws_ros2_rtg/cpp_install/share/livox_ros_driver2/launch/msg_HAP_${rtg_code}_launch.py"
    
    if [ ! -f "$launch_file" ]; then
        print_msg $YELLOW "警告: 启动文件不存在: $launch_file"
        print_msg $YELLOW "将尝试使用通配符匹配..."
        # 尝试查找匹配的文件
        local matched_file=$(find /home/dnt/ws_ros2_rtg/cpp_install/share/livox_ros_driver2/launch -name "msg_HAP_${rtg_code}_launch.py" 2>/dev/null | head -1)
        if [ -n "$matched_file" ]; then
            echo "$matched_file"
            return 0
        fi
        return 1
    fi
    
    echo "$launch_file"
    return 0
}

# 创建节点会话并启动节点
create_node_session() {
    local session_name=$1
    local command=$2
    
    print_msg $YELLOW "创建会话: $session_name"
    
    # 如果是livox_driver2节点，需要根据rtg_code获取实际文件路径
    if [ "$session_name" == "livox_driver2" ]; then
        local launch_file=$(get_livox_driver2_launch_file)
        if [ $? -ne 0 ] || [ -z "$launch_file" ]; then
            print_msg $RED "错误: 无法找到livox HAP启动文件，跳过会话 $session_name"
            return 1
        fi
        command="ros2 launch $launch_file"
    fi
    
    # 创建会话
    tmux new-session -d -s "$session_name" -c "$WORKSPACE_DIR"
    
    if [ $? -ne 0 ]; then
        print_msg $RED "错误: 创建会话失败: $session_name"
        return 1
    fi
    
    # 设置窗口标题
    tmux rename-window -t "$session_name:0" "$session_name"
    
    # 发送环境设置和启动命令
    tmux send-keys -t "$session_name:0" "source /opt/ros/humble/setup.bash" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "cd $WORKSPACE_DIR" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "source install/setup.bash" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "echo '=== $session_name 节点会话 ==='" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "echo '工作目录: $WORKSPACE_DIR'" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "echo '启动命令: $command'" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "echo '时间: $(date)'" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "echo ''" Enter
    sleep 0.1
    tmux send-keys -t "$session_name:0" "$command" Enter
    
    print_msg $GREEN "会话 '$session_name' 创建成功并已启动节点"
    return 0
}

# 显示会话状态
show_status() {
    local session_name=$1
    
    if session_exists "$session_name"; then
        print_msg $GREEN "✓ $session_name - 运行中"
    else
        print_msg $YELLOW "✗ $session_name - 未运行"
    fi
}

# 启动所有节点
start_all_nodes() {
    print_msg $BLUE "=== 启动所有节点（按顺序启动） ==="
    
    local started_count=0
    local skipped_count=0
    
    # 按照 NODE_ORDER 数组的顺序启动节点
    for session_name in "${NODE_ORDER[@]}"; do
        if session_exists "$session_name"; then
            print_msg $YELLOW "会话 '$session_name' 已存在，跳过"
            ((skipped_count++))
        else
            if [ -n "${NODES[$session_name]}" ]; then
                if create_node_session "$session_name" "${NODES[$session_name]}"; then
                    ((started_count++))
                    print_msg $GREEN "  [$started_count] $session_name 已启动"
                else
                    ((skipped_count++))
                fi
                sleep 0.2  # 短暂延迟，避免创建过快
            else
                print_msg $RED "警告: 节点 '$session_name' 在配置中不存在，跳过"
                ((skipped_count++))
            fi
        fi
    done
    
    echo
    print_msg $GREEN "启动完成: 新启动 $started_count 个节点, 跳过 $skipped_count 个节点"
    echo
}

# 显示所有会话状态
show_all_status() {
    print_msg $BLUE "=== 节点会话状态（按启动顺序） ==="
    for session_name in "${NODE_ORDER[@]}"; do
        if [ -n "${NODES[$session_name]}" ]; then
            show_status "$session_name"
        fi
    done
    echo
}

# 显示连接命令
show_attach_commands() {
    print_msg $BLUE "=== 连接会话命令 ==="
    local has_sessions=false
    for session_name in "${NODE_ORDER[@]}"; do
        if [ -n "${NODES[$session_name]}" ] && session_exists "$session_name"; then
            echo "tmux a -t $session_name    # 连接到 $session_name 节点"
            has_sessions=true
        fi
    done
    
    if [ "$has_sessions" = false ]; then
        print_msg $YELLOW "没有活动的会话"
    fi
    echo
}

# 主函数
main() {
    print_msg $BLUE "=== RTG节点tmux管理器 ==="
    echo
    
    # 检查tmux
    check_tmux
    
    # 解析命令行参数
    local action="start"
    if [ $# -gt 0 ]; then
        case "$1" in
            kill|stop|close)
                action="kill"
                ;;
            status|list)
                action="status"
                ;;
            start|restart)
                action="start"
                ;;
            *)
                print_msg $RED "用法: $0 [start|kill|status]"
                print_msg $YELLOW "  start  - 关闭所有会话并启动所有节点（默认）"
                print_msg $YELLOW "  kill   - 仅关闭所有会话"
                print_msg $YELLOW "  status - 仅显示会话状态"
                exit 1
                ;;
        esac
    fi
    
    case "$action" in
        kill)
            kill_all_sessions
            ;;
        status)
            show_all_status
            show_attach_commands
            ;;
        start)
            kill_all_sessions
            start_all_nodes
            show_all_status
            show_attach_commands
            ;;
    esac
    
    # 显示所有会话
    print_msg $BLUE "=== 当前所有tmux会话 ==="
    tmux list-sessions 2>/dev/null || print_msg $YELLOW "没有活动的tmux会话"
    echo
    
    print_msg $GREEN "完成！"
}

# 运行主函数
main "$@"