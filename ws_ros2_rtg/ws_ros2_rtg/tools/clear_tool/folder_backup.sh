#!/bin/bash

# ===================== 配置项 =====================
# 日志文件路径（可根据需要修改）
LOG_FILE="/home/dnt/ws_ros2_rtg/tools/clear_tool/folder_backup.log"
# 配置文件路径
CONFIG_FILE="/home/dnt/ws_ros2_rtg/tools/clear_tool/backup_config.conf"

# 独立白名单配置（支持多个目录，用空格分隔，路径末尾不加/）
SRC_ALLOWED_PATHS="/home/dnt/ws_ros2_rtg"
BACKUP_ALLOWED_PATHS="/data/rtg_backup"
# ==========================================================

# 日志函数：同时输出到日志文件和控制台
log() {
    local LEVEL=$1
    local MESSAGE=$2
    local TIMESTAMP=$(date +"%Y-%m-%d %H:%M:%S")
    echo -e "[$TIMESTAMP] [$LEVEL] $MESSAGE" | tee -a "$LOG_FILE"
}

# 检查依赖命令
check_dependencies() {
    local DEPENDENCIES=("zip" "find" "date" "rm" "realpath")
    for cmd in "${DEPENDENCIES[@]}"; do
        if ! command -v "$cmd" &> /dev/null; then
            log "ERROR" "缺少必要命令: $cmd，请先安装"
            exit 1
        fi
    done
}

# 通用路径校验函数
# 参数1: 待校验的目录
# 参数2: 允许的路径列表（空格分隔）
# 返回: 0=通过，1=拒绝
validate_path_against_whitelist() {
    local TARGET_DIR=$1
    local ALLOWED_PATHS=$2
    
    # 获取目录的绝对路径（解析符号链接/相对路径，-m确保路径存在也能解析）
    local ABS_DIR=$(realpath -m "$TARGET_DIR")
    
    # 遍历白名单，检查目标路径是否在任一允许的目录下
    local ALLOWED=0
    for ALLOWED_PATH in $ALLOWED_PATHS; do
        if [[ "$ABS_DIR" == "$ALLOWED_PATH" || "$ABS_DIR" == "$ALLOWED_PATH"/* ]]; then
            ALLOWED=1
            break
        fi
    done
    
    if [ $ALLOWED -eq 1 ]; then
        log "INFO" "路径校验通过: $ABS_DIR (符合白名单规则)"
        return 0
    else
        log "CRITICAL" "高危拦截：路径不在允许的白名单内！目标路径: $ABS_DIR | 允许的路径: $ALLOWED_PATHS"
        return 1
    fi
}

# 加载配置文件
load_config() {
    if [ ! -f "$CONFIG_FILE" ]; then
        log "ERROR" "配置文件不存在: $CONFIG_FILE"
        exit 1
    fi
    
    # 读取配置文件，过滤空行和注释行
    BACKUP_ITEMS=$(grep -v '^#' "$CONFIG_FILE" | grep -v '^$' | sed 's/\r$//')
    if [ -z "$BACKUP_ITEMS" ]; then
        log "WARNING" "配置文件中没有有效的配置项"
        exit 0
    fi
    
    log "INFO" "成功加载配置文件，共 $(echo "$BACKUP_ITEMS" | wc -l) 个备份项"
}

# 压缩文件夹（支持排除被占用文件）
compress_folder() {
    local SOURCE_DIR=$1
    local OUTPUT_ZIP=$2
    
    # 检查源目录是否存在
    if [ ! -d "$SOURCE_DIR" ]; then
        log "ERROR" "源文件夹不存在: $SOURCE_DIR"
        return 1
    fi
    
    # 检查源目录是否为空（避免无意义备份）
    if [ -z "$(ls -A "$SOURCE_DIR")" ]; then
        log "WARNING" "源文件夹为空，跳过压缩: $SOURCE_DIR"
        return 2
    fi
    
    # 源目录先做白名单校验
    if ! validate_path_against_whitelist "$SOURCE_DIR" "$SRC_ALLOWED_PATHS"; then
        log "ERROR" "源目录不在白名单内，终止压缩: $SOURCE_DIR"
        return 1
    fi
    
    # 进入源目录的上级目录，避免压缩包包含完整路径
    local SOURCE_PARENT=$(dirname "$SOURCE_DIR")
    local SOURCE_NAME=$(basename "$SOURCE_DIR")
    
    # ========== 新增：检测被占用的文件 ==========
    log "INFO" "检测 $SOURCE_DIR 下被占用的文件..."
    # 1. 用lsof找出目录下被打开的文件（绝对路径），过滤空行，转为相对路径
    local OCCUPIED_FILES
    OCCUPIED_FILES=$(lsof +D "$SOURCE_DIR" 2>/dev/null | awk '{print $9}' | grep -v "^$" | sed "s|^$SOURCE_PARENT/||")
    
    # 2. 处理排除参数（如果有被占用文件则拼接-x参数）
    local EXCLUDE_PARAM=""
    if [ -n "$OCCUPIED_FILES" ]; then
        # 将换行分隔的文件列表转为空格分隔，适配zip的-x参数格式
        EXCLUDE_PARAM=$(echo "$OCCUPIED_FILES" | tr '\n' ' ')
        log "INFO" "检测到被占用的文件，将排除: $OCCUPIED_FILES"
    else
        log "INFO" "未检测到被占用的文件，将压缩全部内容"
    fi
    
    # ========== 执行压缩（带排除参数） ==========
    log "INFO" "开始压缩文件夹: $SOURCE_DIR"
    if (cd "$SOURCE_PARENT" && zip -rq "$OUTPUT_ZIP" "$SOURCE_NAME" $EXCLUDE_PARAM); then
        # 验证压缩包完整性
        if zip -T "$OUTPUT_ZIP" &> /dev/null; then
            log "INFO" "压缩成功且验证通过: $OUTPUT_ZIP"
            # 补充日志：如果有排除文件，提示排除数量
            if [ -n "$OCCUPIED_FILES" ]; then
                local EXCLUDE_COUNT=$(echo "$OCCUPIED_FILES" | wc -l)
                log "INFO" "本次压缩共排除 $EXCLUDE_COUNT 个被占用文件"
            fi
            return 0
        else
            log "ERROR" "压缩包损坏，删除无效文件: $OUTPUT_ZIP"
            rm -f "$OUTPUT_ZIP"
            return 1
        fi
    else
        log "ERROR" "压缩失败: $SOURCE_DIR"
        # 如果生成了空文件，删除它
        [ -f "$OUTPUT_ZIP" ] && rm -f "$OUTPUT_ZIP"
        return 1
    fi
}

clean_source_dir() {
    local SOURCE_DIR=$1
    local LOG_FILE=$2
    local KEEP_DIR_DEPTH=${3:-}

    # ========== 日志文件参数校验 + 兜底 ==========
    if [ -z "$LOG_FILE" ]; then
        LOG_FILE="/tmp/clear_dir_default.log"
        log "WARNING" "LOG_FILE参数为空，使用默认日志文件: $LOG_FILE"
        touch "$LOG_FILE"
    fi
    if [ ! -f "$LOG_FILE" ]; then
        mkdir -p "$(dirname "$LOG_FILE")" && touch "$LOG_FILE"
        log "INFO" "日志文件不存在，已自动创建: $LOG_FILE"
    fi

    # 检查源目录是否存在
    if [ ! -d "$SOURCE_DIR" ]; then
        log "ERROR" "源目录不存在，无法清空: $SOURCE_DIR"
        return 1
    fi

    # 标准化为绝对路径（保留原始路径用于对比）
    local SOURCE_DIR_REAL=$(realpath "$SOURCE_DIR")
    log "INFO" "开始清空多层目录内容: 原始路径=$SOURCE_DIR | 标准化路径=$SOURCE_DIR_REAL"

    # ========== 步骤1：扫描被占用文件（简化逻辑，降低误判） ==========
    log "INFO" "递归检测 $SOURCE_DIR 下所有被占用的文件..."
    local OCCUPIED_FILES
    # 简化lsof逻辑：只提取路径，不过滤文件类型（避免漏判），仅去重
    OCCUPIED_FILES=$(
        lsof +D "$SOURCE_DIR_REAL" 2>/dev/null | awk '{print $9}' | grep -v "^$" | \
        sort | uniq  # 仅基础去重，不做复杂过滤
    )

    # 存储被占用文件列表（同时保留原始路径和标准化路径，适配匹配）
    local OCCUPIED_LIST_FILE=$(mktemp)
    # 生成“原始路径+标准化路径”双列表，避免匹配失效
    (
        echo "$OCCUPIED_FILES"
        echo "$OCCUPIED_FILES" | xargs -r realpath 2>/dev/null
    ) | sort | uniq > "$OCCUPIED_LIST_FILE"
    
    local OCCUPIED_COUNT=$(wc -l < "$OCCUPIED_LIST_FILE")
    if [ "$OCCUPIED_COUNT" -gt 0 ]; then
        log "INFO" "检测到被占用文件（去重后共 $OCCUPIED_COUNT 个）: $(cat "$OCCUPIED_LIST_FILE")"
        # 生成需保护的目录列表（简化：仅被占用文件的直接父目录）
        local OCCUPIED_DIRS=$(cat "$OCCUPIED_LIST_FILE" | xargs -r dirname | sort | uniq)
        echo "$OCCUPIED_DIRS" > "${OCCUPIED_LIST_FILE}.dirs"
        log "INFO" "需保护的目录: $OCCUPIED_DIRS"
    else
        log "INFO" "未检测到被占用文件"
        touch "${OCCUPIED_LIST_FILE}.dirs"
    fi

    # ========== 步骤2：删除未被占用的文件（核心修复：放宽匹配） ==========
    log "INFO" "第一步：删除所有未被占用的文件..."
    local DELETE_FAILED=0
    # 遍历所有文件（-type f：普通文件，去掉软链接过滤，避免漏删），不限制类型
    find "$SOURCE_DIR_REAL" -mindepth 1 -type f -print0 | while IFS= read -r -d '' file; do
        # 调试日志：输出当前遍历的文件
        log "DEBUG" "正在检查文件: $file"
        
        # 简化匹配：只要文件路径在被占用列表中，就跳过（模糊匹配，降低严格度）
        if grep -Fq "$file" "$OCCUPIED_LIST_FILE"; then
            log "INFO" "[跳过] 被占用文件: $file"
            continue
        fi

        # 强制删除（增加-f参数，忽略权限警告，输出详细错误）
        log "DEBUG" "尝试删除文件: $file"
        if ! rm -fv "$file" 2>&1 | tee -a "$LOG_FILE"; then
            log "ERROR" "删除文件失败（权限/被占用）: $file"
            DELETE_FAILED=1
        
        else
            log "INFO" "[删除] 未被占用文件: $file"
        fi
    done

    # 源目录白名单校验
    if ! validate_path_against_whitelist "$SOURCE_DIR" "$SRC_ALLOWED_PATHS"; then
        log "ERROR" "源目录不在白名单内，跳过清理: $SOURCE_DIR"
        return 1
    fi

    # ========== 步骤3：删除空目录（简化校验，避免过度保护） ==========
    log "INFO" "第二步：删除无被占用文件的空目录..."
    # 遍历所有目录，从深到浅
    find "$SOURCE_DIR_REAL" -mindepth 1 -type d -print0 | sort -zr | while IFS= read -r -d '' dir; do
        log "DEBUG" "正在检查目录: $dir"

        # 如果配置了保留层级，则保留指定层级及以上的目录结构
        if [[ "$KEEP_DIR_DEPTH" =~ ^[0-9]+$ ]]; then
            rel_path=${dir#"$SOURCE_DIR_REAL"/}
            depth=$(( $(echo "$rel_path" | tr -cd '/' | wc -c) + 1 ))
            if [ "$depth" -le "$KEEP_DIR_DEPTH" ]; then
                log "INFO" "[跳过] 受保护层级目录: $dir"
                continue
            fi
        fi
        
        # 仅校验：是否是被占用文件的直接父目录 → 跳过
        if grep -Fq "$dir" "${OCCUPIED_LIST_FILE}.dirs"; then
            log "INFO" "[跳过] 包含被占用文件的目录: $dir"
            continue
        fi

        # 检查目录是否为空（简化：忽略隐藏文件，避免误判）
        if ls -A "$dir" 2>/dev/null | grep -q .; then
            log "INFO" "[跳过] 非空目录: $dir"
            continue
        fi

        # 删除空目录
        log "DEBUG" "尝试删除空目录: $dir"
        if ! rm -rfv "$dir" 2>&1 | tee -a "$LOG_FILE"; then
            log "ERROR" "删除空目录失败: $dir"
            DELETE_FAILED=1
        else
            log "INFO" "[删除] 空目录: $dir"
        fi
    done

    # ========== 清理 + 返回结果 ==========
    rm -f "$OCCUPIED_LIST_FILE" "${OCCUPIED_LIST_FILE}.dirs"
    if [ $DELETE_FAILED -eq 0 ]; then
        log "INFO" "目录清空完成：被占用文件保留，未被占用文件/空目录已删除"
        return 0
    else
        log "ERROR" "目录清空完成，但部分文件/目录删除失败（见日志）"
        return 1
    fi
}

# 补充：新增DEBUG级别的log函数（如果你的log函数不支持DEBUG，添加这个）
log() {
    local LEVEL=$1
    local MESSAGE=$2
    local TIMESTAMP=$(date +"%Y-%m-%d %H:%M:%S")
    echo "[$TIMESTAMP] [$LEVEL] $MESSAGE" | tee -a "$LOG_FILE"
}
# 清理过期备份
clean_old_backups() {
    local BACKUP_DIR=$1
    local KEEP_DAYS=$2
    
    # 检查备份目录是否存在
    if [ ! -d "$BACKUP_DIR" ]; then
        log "WARNING" "备份目录不存在，跳过清理: $BACKUP_DIR"
        return 0
    fi
    
    # 备份目录白名单校验
    if ! validate_path_against_whitelist "$BACKUP_DIR" "$BACKUP_ALLOWED_PATHS"; then
        log "ERROR" "备份目录不在白名单内，跳过清理: $BACKUP_DIR"
        return 1
    fi
    
    log "INFO" "开始清理 $BACKUP_DIR 中超过 $KEEP_DAYS 天的备份文件"
    
    # 使用find命令查找并删除过期的zip文件（仅当前目录，不递归）
    DELETED_COUNT=$(find "$BACKUP_DIR" -maxdepth 1 -type f -name "*.zip" -mtime +"$KEEP_DAYS" -print -delete | wc -l)
    
    log "INFO" "清理完成，共删除 $DELETED_COUNT 个过期备份文件"
}

main_backup() {
    # 遍历每个备份项
    while IFS= read -r ITEM; do
        # 解析备份项（处理路径中的空格）
        ITEM=${ITEM%$'\r'}
        eval "set -- $ITEM"
        SOURCE_DIR="$1"
        BACKUP_DIR="$2"
        KEEP_DAYS="$3"
        CLEAN_SOURCE="$4"
        KEEP_DIR_DEPTH="$5"
        
        # 补全默认值（如果第四列未配置，默认不清空）
        if [ -z "$CLEAN_SOURCE" ]; then
            CLEAN_SOURCE="false"
        fi
        
        log "INFO" "\n==================== 开始处理备份项 ===================="
        log "INFO" "源目录: $SOURCE_DIR"
        log "INFO" "备份目录: $BACKUP_DIR"
        log "INFO" "保留天数: $KEEP_DAYS 天"
        log "INFO" "备份后清空源目录: $CLEAN_SOURCE"
        if [[ "$KEEP_DIR_DEPTH" =~ ^[0-9]+$ ]]; then
            log "INFO" "保留源目录层级: $KEEP_DIR_DEPTH"
        fi
        
        # 创建备份目录（如果不存在）
        if [ ! -d "$BACKUP_DIR" ]; then
            mkdir -p "$BACKUP_DIR"
            log "INFO" "创建备份目录: $BACKUP_DIR"
        fi
        
        # 生成带时间戳的压缩包名称
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        SOURCE_NAME=$(basename "$SOURCE_DIR")
        ZIP_FILE="${SOURCE_NAME}_backup_${TIMESTAMP}.zip"
        ZIP_PATH="${BACKUP_DIR}/${ZIP_FILE}"

        # 压缩文件夹
        compress_folder "$SOURCE_DIR" "$ZIP_PATH"
        COMPRESS_RESULT=$?
        
        # 根据压缩结果处理
        if [ $COMPRESS_RESULT -eq 0 ]; then
            # 压缩成功，清理过期备份
            clean_old_backups "$BACKUP_DIR" "$KEEP_DAYS"
            
            # 如果配置了清空源目录，则执行
            if [ "$CLEAN_SOURCE" = "true" ]; then
                clean_source_dir "$SOURCE_DIR" "$LOG_FILE" "$KEEP_DIR_DEPTH"
            fi
        elif [ $COMPRESS_RESULT -eq 2 ]; then
            log "INFO" "源目录为空，跳过清理和清空操作"
        else
            log "ERROR" "压缩失败，跳过后续操作: $SOURCE_DIR"
        fi
        
        log "INFO" "==================== 完成处理备份项 ===================="
    done <<< "$BACKUP_ITEMS"
}

main() {
    # 创建日志文件
    mkdir -p "$(dirname "$LOG_FILE")"
    
    log "INFO" "==================== 开始执行备份脚本 ===================="
    log "INFO" "源目录白名单: $SRC_ALLOWED_PATHS"
    log "INFO" "备份目录白名单: $BACKUP_ALLOWED_PATHS"
    
    check_dependencies

    load_config
    
    main_backup
    
    log "INFO" "==================== 备份脚本执行完成 ====================\n"
}

main