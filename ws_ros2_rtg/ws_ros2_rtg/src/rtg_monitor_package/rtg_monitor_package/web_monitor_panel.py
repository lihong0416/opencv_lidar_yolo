import rclpy
from rclpy.node import Node
from rclpy.timer import Timer
import psutil
import os
import time
import json
import threading
from datetime import datetime

from typing import Dict, List, Optional
import subprocess
import GPUtil
from flask import Flask, render_template, jsonify, request
import math
import re
import glob
import yaml

# 添加ROS2原生API导入
from rclpy.parameter import Parameter
from rcl_interfaces.msg import ParameterDescriptor
import rclpy.executors


# 导入配置工具函数
from algorithms_package.algl_utils.config_util import get_algl_config_for_package

class WebMonitorPanel(Node):
    """
    专业级Web监控面板节点
    功能：
    1. 深色主题专业UI
    2. 实时系统资源监控（CPU、内存、磁盘图表）
    3. GPU资源监控（实时图表）
    4. 自动获取所有ROS2节点状态监控（表格形式）
    5. ROS2话题监控（使用原生API获取信息）
    6. 系统性能趋势分析
    """
    
    def __init__(self):
        super().__init__('web_monitor_panel')
        
        # 加载配置文件 - 使用已有的配置工具函数
        self.monitor_config = get_algl_config_for_package(
            package_name="rtg_monitor_package",
            env_var="rtg_code",
            default_code="653"
        )
        
        # 获取工作空间根目录 - 通过当前文件路径推断
        from pathlib import Path
        current_file = Path(__file__).resolve()
        workspace_root = current_file.parent
        while workspace_root.name != 'src' and workspace_root.parent != workspace_root:
            workspace_root = workspace_root.parent
        if workspace_root.name == 'src':
            self.workspace_root = workspace_root.parent
        else:
            self.workspace_root = Path('/home/dnt/ws_ros2_rtg')
            self.get_logger().warning(f"无法自动检测工作空间路径，使用默认路径: {self.workspace_root}")
        
        # 监控配置
        self.monitor_interval = 5.0  # 监控间隔（秒）

        # action 刷新间隔（秒）
        self.action_monitor_interval = 30.0  # action 刷新间隔（秒）
        # action 采集是否需要“详细信息”（会调用 `ros2 action info <name>`，可能很慢）
        self.enable_action_detail_query = False
        # action 采集线程：避免阻塞ROS timer回调
        self._action_worker_lock = threading.Lock()
        self._action_worker_thread: Optional[threading.Thread] = None
        
        # 监控数据存储
        self.system_stats = {}
        self.node_stats = {}
        self.gpu_stats = {}
        self.topic_stats = {}
        self.action_stats = {}  # ROS2 action监控数据
        self.hardware_stats = {}  # 新增：硬件状态监控数据
        # 缓存话题信息（list[dict]），由 _get_ros2_topics_native() 周期性刷新
        self.topic_info_cache = []
        self.last_topic_update = 0  # 上次话题更新时间
        self.topic_cache_duration = 30  # 话题缓存时间（秒）
        # 订阅策略：订阅所有非 action 话题，用于获取最新消息与Hz
        # （不做 publishers/subscribers 图查询，避免卡顿）
        self.subscribe_all_topics = True
        # 每次topics tick最多新建多少个订阅者（避免一次性订阅过多导致卡顿）
        self.max_new_topic_subscriptions_per_tick = 50
        self._failed_msg_types = set()  # 导入失败的消息类型缓存
        self._last_failed_log_time = 0
        self._cpu_percent_initialized = False  # CPU使用率初始化标志
        # 话题消息缓存：存储每个话题的最后一条消息和频率
        self.topic_message_cache = {}  # {topic_name: {'last_message': {...}, 'message_rate': float, 'last_update': float, 'message_timestamps': list}}
        self.topic_subscriptions = {}  # 存储活跃的话题订阅者，用于实时更新消息缓存
        # 频率计算配置
        self.rate_calculation_window = 5.0  # 计算频率的时间窗口（秒）
        self.timestamp_cleanup_threshold = 7.0  # 清理时间戳的阈值（秒）
        
        # 加载磁盘监控配置
        self.disk_config = self.monitor_config.DISK_MONITOR_CONFIG
        
        # 主控节点列表（已废弃，改用配置文件）
        # self.main_control_nodes = [
        #     'rtg_vi_node',
        #     'rtg_ct_node'
        # ]
        
        # 硬件监控阈值配置
        self.hardware_thresholds = {
            'gpu_memory_min_gb': 2.0,    # GPU显存最小剩余（GB）
            'system_memory_min_gb': 4.0,  # 系统内存最小剩余（GB）
            'data_disk_min_gb': 10.0,     # 数据盘最小剩余（GB）
            'system_disk_min_gb': 5.0,    # 系统盘最小剩余（GB）
            'hardware_topic_timeout': 10.0  # 硬件节点话题消息超时时间（秒）
        }
        
        # ===== 拆分定时器：硬件/节点/话题分别执行，避免混在一个callback里难定位卡点 =====
        self.hardware_timer = self.create_timer(self.monitor_interval, self._hardware_timer_cb)
        self.nodes_timer = self.create_timer(self.monitor_interval, self._nodes_timer_cb)
        self.topics_timer = self.create_timer(self.monitor_interval, self._topics_timer_cb)
        # action监控：独立timer，降频执行，避免阻塞主功能
        self.action_timer = self.create_timer(self.action_monitor_interval, self._action_timer_cb)
        
        # 初始化Web服务器
        self._init_web_server()
        
        # 初始化监控
        self._init_monitoring()
        
        self.get_logger().info("Web监控面板节点已启动")

    def _hardware_timer_cb(self):
        self.get_logger().info(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [TIMER hardware] tick")
        try:
            self._monitor_system_resources()
            self._monitor_gpu_resources()
            self._monitor_hardware_status()
        except Exception as e:
            self.get_logger().error(f"[TIMER hardware] error: {e}")

    def _nodes_timer_cb(self):
        self.get_logger().info(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [TIMER nodes] tick")
        try:
            self._monitor_ros2_nodes()
        except Exception as e:
            self.get_logger().error(f"[TIMER nodes] error: {e}")

    def _topics_timer_cb(self):
        """订阅所有话题：更新topic列表、逐步创建订阅，用于获取最新消息与Hz。"""
        try:
            t0 = time.monotonic()
            topics = self.get_topic_names_and_types()

            topic_info = []
            created = 0

            for topic_name, topic_types in topics:
                topic_type = topic_types[0] if topic_types else 'Unknown'
                if self._is_action(topic_name, topic_type):
                    continue

                topic_info.append({
                    'name': topic_name,
                    'topic_type': topic_type,
                })

                if created < self.max_new_topic_subscriptions_per_tick and topic_name not in self.topic_subscriptions:
                    self._create_topic_subscriber(topic_name, topic_type)
                    if topic_name in self.topic_subscriptions:
                        created += 1

            now_wall = time.time()
            self.topic_info_cache = topic_info
            self.last_topic_update = now_wall
            self.topic_stats = {
                'timestamp': now_wall,
                'total_topics': len(topic_info),
                'subscribed_topics': len(self.topic_subscriptions),
            }

            dt = time.monotonic() - t0
            if created > 0 or dt > 1.0:
                self.get_logger().info(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [TIMER topics] "
                    f"total={len(topic_info)} subscribed={len(self.topic_subscriptions)} created={created} dt={dt:.3f}s"
                )
        except Exception as e:
            self.get_logger().error(f"[TIMER topics] error: {e}")
    
    def _action_timer_cb(self):
        """action监控timer：只负责触发后台采集线程，避免阻塞其它timer。"""
        try:
            with self._action_worker_lock:
                if self._action_worker_thread and self._action_worker_thread.is_alive():
                    # 还在跑就跳过，避免堆积
                    return
                self._action_worker_thread = threading.Thread(
                    target=self._action_worker_once,
                    daemon=True,
                    name="action_worker_once"
                )
                self._action_worker_thread.start()
        except Exception as e:
            self.get_logger().error(f"[TIMER action] trigger error: {e}")

    def _action_worker_once(self):
        """后台线程：执行一次action采集。"""
        t0 = time.monotonic()
        self.get_logger().info(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [ACTION] collect start")
        try:
            self._monitor_ros2_actions()
        except Exception as e:
            self.get_logger().error(f"[ACTION] collect error: {e}")
        finally:
            dt = time.monotonic() - t0
            self.get_logger().info(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [ACTION] collect done dt={dt:.3f}s")
    
    def _init_web_server(self):
        """初始化Web服务器"""
        try:
            # 创建Flask应用 - 使用相对路径
            template_dir = str(self.workspace_root / 'install' / 'rtg_monitor_package' / 'share' / 'rtg_monitor_package' / 'templates')
            if not os.path.exists(template_dir):
                # 如果install目录不存在，尝试使用src目录
                template_dir = str(self.workspace_root / 'src' / 'rtg_monitor_package' / 'rtg_monitor_package' / 'templates')
            self.app = Flask(__name__, template_folder=template_dir)
            self.app.config['SECRET_KEY'] = 'rtg_monitor_secret_key'
            
            # 注册路由
            self._register_routes()
            
            # 启动Web服务器线程
            self.web_thread = threading.Thread(target=self._run_web_server, daemon=True)
            self.web_thread.start()
            
            self.get_logger().info("Web服务器已启动")
            
        except Exception as e:
            self.get_logger().error(f"初始化Web服务器失败: {e}")
    
    def _register_routes(self):
        """注册Web路由"""

        MODEL_CONFIG_DIR = '/home/dnt/ws_ros2_rtg/cpp_install/share/cpp_stream_center_package/config/model'
        MODEL_TEMPLATE_BASENAME = 'onnx_config'

        def _safe_basename(name: str) -> str:
            # 防止目录穿越：只允许 basename
            return os.path.basename(name or '').strip()

        def _scan_model_yml_files() -> List[str]:
            """扫描模型配置目录下的 yml 文件（排除模板 onnx_config）。返回绝对路径列表。"""
            try:
                if not os.path.isdir(MODEL_CONFIG_DIR):
                    return []
                files = []
                for p in glob.glob(os.path.join(MODEL_CONFIG_DIR, '*.yml')) + glob.glob(os.path.join(MODEL_CONFIG_DIR, '*.yaml')):
                    base = os.path.basename(p)
                    stem = os.path.splitext(base)[0]
                    if stem == MODEL_TEMPLATE_BASENAME:
                        continue
                    files.append(p)
                files.sort(key=lambda x: os.path.basename(x).lower())
                return files
            except Exception:
                return []

        def _build_model_items() -> List[Dict]:
            """构建模型列表项（不带状态）。"""
            items: List[Dict] = []
            for fp in _scan_model_yml_files():
                base = os.path.basename(fp)
                stem = os.path.splitext(base)[0]
                items.append({
                    'name': stem,
                    'display_name': stem,
                    'file_name': base,
                    'path': fp,
                })
            return items
        
        def _system_stats_with_disk_partitions():
            """系统统计信息（包含磁盘分区信息），仅从缓存拼装，不触发采集。"""
            result = dict(self.system_stats) if self.system_stats else {}
            if hasattr(self, 'hardware_stats') and self.hardware_stats:
                disk_status = self.hardware_stats.get('disk_status', {})
                if disk_status and 'partitions' in disk_status:
                    disk_partitions = []
                    for partition in disk_status['partitions']:
                        disk_partitions.append({
                            'mountpoint': partition.get('mountpoint', ''),
                            'total': int(partition.get('total_gb', 0) * 1024**3),
                            'used': int(partition.get('used_gb', 0) * 1024**3),
                            'free': int(partition.get('free_gb', 0) * 1024**3),
                            'percent': partition.get('usage_percent', 0),
                            'filesystem': partition.get('filesystem', ''),
                            'display_name': partition.get('display_name', partition.get('mountpoint', ''))
                        })
                    result['disk_partitions'] = disk_partitions
            return result
        
        def _build_categorized_nodes(main_control_page: int,
                                 data_service_page: int,
                                 hardware_page: int,
                                 algorithm_page: int,
                                 per_page: int):
         """构建分类节点数据（与 /api/categorized_nodes 保持一致）。"""
         # 获取所有节点信息
         all_nodes = self.node_stats.get('all_nodes', {}) if self.node_stats else {}
         
         # 从配置文件获取节点列表
         main_control_nodes = [node['name'] for node in self.monitor_config.MAIN_CONTROL_NODES]
         data_service_nodes = list(self.monitor_config.DATA_SERVICE_NODES) if isinstance(self.monitor_config.DATA_SERVICE_NODES, (list, tuple)) else []
         hardware_nodes = list(self.monitor_config.HARDWARE_NODES) if isinstance(self.monitor_config.HARDWARE_NODES, (list, tuple)) else []
         algorithm_nodes = list(self.monitor_config.ALGORITHM_NODES) if isinstance(self.monitor_config.ALGORITHM_NODES, (list, tuple)) else []
         
         main_control_display_map = {
             node['name']: node['display_name'] 
             for node in self.monitor_config.MAIN_CONTROL_NODES
         }
         
         categories = {
             'main_control': {
                 'name': '主控节点',
                 'summary': {'running': 0, 'total': 0},
                 'nodes': []
             },
             'data_service': {
                 'name': '数据服务节点',
                 'summary': {'running': 0, 'total': 0},
                 'nodes': []
             },
             'hardware': {
                 'name': '硬件节点',
                 'summary': {'running': 0, 'total': 0},
                 'nodes': []
             },
             'algorithm': {
                 'name': '算法节点',
                 'summary': {'running': 0, 'total': 0, 'problematic': 0},
                 'nodes': []
             }
         }
         
         for node_name, node_info in all_nodes.items():
             status = 'fully_running' if node_info.get('status') == 'running' else 'not_running'
             
             node_data = {
                 'name': node_name,
                 'display_name': node_name,
                 'status': status,
                 'type': 'unknown',
                 'has_sub_nodes': False
             }
             
             if node_name in main_control_nodes:
                 node_data['display_name'] = main_control_display_map.get(node_name, node_name)
                 categories['main_control']['nodes'].append(node_data)
                 categories['main_control']['summary']['total'] += 1
                 if status == 'fully_running':
                     categories['main_control']['summary']['running'] += 1
             elif node_name in data_service_nodes:
                 if node_name == '/data_sync':
                     node_data['display_name'] = '数据同步节点'
                 elif node_name == '/cpp_stream_center_package':
                     node_data['display_name'] = '数据流中心节点'
                 categories['data_service']['nodes'].append(node_data)
                 categories['data_service']['summary']['total'] += 1
                 if status == 'fully_running':
                     categories['data_service']['summary']['running'] += 1
             elif node_name in hardware_nodes:
                 try:
                     topic_status = self._check_hardware_node_topic_status(node_name)
                     node_data['topic_status'] = topic_status
                 except Exception as e:
                     self.get_logger().debug(f"检查硬件节点 {node_name} 话题状态失败: {e}")
                     node_data['topic_status'] = 'unknown'
                 
                 categories['hardware']['nodes'].append(node_data)
                 categories['hardware']['summary']['total'] += 1
                 if status == 'fully_running':
                     categories['hardware']['summary']['running'] += 1
             elif node_name in algorithm_nodes:
                 categories['algorithm']['nodes'].append(node_data)
                 categories['algorithm']['summary']['total'] += 1
                 if status == 'fully_running':
                     categories['algorithm']['summary']['running'] += 1
                 else:
                     categories['algorithm']['summary']['problematic'] += 1
         
         page_map = {
             'main_control': main_control_page,
             'data_service': data_service_page,
             'hardware': hardware_page,
             'algorithm': algorithm_page
         }
         
         for category_key in categories:
             all_nodes_list = categories[category_key]['nodes']
             total = len(all_nodes_list)
             page = page_map.get(category_key, 1)
             total_pages = (total + per_page - 1) // per_page if total > 0 else 1
             start_idx = (page - 1) * per_page
             end_idx = start_idx + per_page
             paginated_nodes = all_nodes_list[start_idx:end_idx]
             
             categories[category_key]['nodes'] = paginated_nodes
             categories[category_key]['pagination'] = {
                 'page': page,
                 'per_page': per_page,
                 'total': total,
                 'total_pages': total_pages
             }
         
             return {'categories': categories}
        
        @self.app.route('/')
        def index():
            return render_template('monitor_panel.html')
        
        @self.app.route('/api/system_stats')
        def get_system_stats():
            """获取系统统计信息（包含磁盘信息）"""
            return jsonify(_system_stats_with_disk_partitions())
        
        @self.app.route('/api/node_stats')
        def get_node_stats():
            return jsonify(self.node_stats)
        
        @self.app.route('/api/gpu_stats')
        def get_gpu_stats():
            return jsonify(self.gpu_stats)
        
        @self.app.route('/api/topic_stats')
        def get_topic_stats():
            """获取话题统计（只返回topics，不包含actions）"""
            return jsonify(self.topic_stats)
        
        @self.app.route('/api/action_stats')
        def get_action_stats():
            """获取action统计（只返回actions）"""
            return jsonify(self.action_stats)
        
        @self.app.route('/api/topic_and_action_stats')
        def get_topic_and_action_stats():
            """获取话题与action统计（一次请求返回两类缓存数据）"""
            return jsonify({
                'topic_stats': self.topic_stats,
                'action_stats': self.action_stats
            })
        
        @self.app.route('/api/hardware_bundle')
        def get_hardware_bundle():
            """硬件数据bundle：左侧CPU/内存/磁盘 + GPU，一次请求返回，仅读缓存。"""
            return jsonify({
                'timestamp': time.time(),
                'system_stats': _system_stats_with_disk_partitions(),
                'gpu_stats': self.gpu_stats,
                # 预留：如后续左侧需要展示硬件阈值/整体状态，可直接用
                'hardware_stats': self.hardware_stats
            })
        
        def _build_category_summaries_and_main_nodes():
            """
            概要数据：几个主节点状态 + 各类统计（不包含列表明细）。
            """
            all_nodes = self.node_stats.get('all_nodes', {}) if self.node_stats else {}
            main_control_nodes = [node['name'] for node in self.monitor_config.MAIN_CONTROL_NODES]
            data_service_nodes = list(self.monitor_config.DATA_SERVICE_NODES) if isinstance(self.monitor_config.DATA_SERVICE_NODES, (list, tuple)) else []
            hardware_nodes = list(self.monitor_config.HARDWARE_NODES) if isinstance(self.monitor_config.HARDWARE_NODES, (list, tuple)) else []
            algorithm_nodes = list(self.monitor_config.ALGORITHM_NODES) if isinstance(self.monitor_config.ALGORITHM_NODES, (list, tuple)) else []
            main_control_display_map = {
                node['name']: node['display_name']
                for node in self.monitor_config.MAIN_CONTROL_NODES
            }
            def node_status(node_name: str) -> str:
                info = all_nodes.get(node_name, {})
                return 'fully_running' if info.get('status') == 'running' else 'not_running'
            # 主控/数据服务：只返回配置中的几个关键节点（用于按钮展示）
            main_control_list = []
            for node_name in main_control_nodes:
                main_control_list.append({
                    'name': node_name,
                    'display_name': main_control_display_map.get(node_name, node_name),
                    'status': node_status(node_name)
                })
            data_service_list = []
            for node_name in data_service_nodes:
                display_name = node_name
                if node_name == '/data_sync':
                    display_name = '数据同步节点'
                elif node_name == '/cpp_stream_center_package':
                    display_name = '数据流中心节点'
                data_service_list.append({
                    'name': node_name,
                    'display_name': display_name,
                    'status': node_status(node_name)
                })
            # 统计：只算总数与异常数，不返回节点列表
            algorithm_total = len(algorithm_nodes)
            algorithm_running = 0
            algorithm_problematic = 0
            for n in algorithm_nodes:
                if node_status(n) == 'fully_running':
                    algorithm_running += 1
                else:
                    algorithm_problematic += 1
            hardware_total = len(hardware_nodes)
            hardware_running = 0
            for n in hardware_nodes:
                if node_status(n) == 'fully_running':
                    hardware_running += 1
            return {
                'main_control': {
                    'name': '主控节点',
                    'nodes': main_control_list
                },
                'data_service': {
                    'name': '数据服务节点',
                    'nodes': data_service_list
                },
                'summaries': {
                    'algorithm': {
                        'total': algorithm_total,
                        'running': algorithm_running,
                        'problematic': algorithm_problematic
                    },
                    'hardware': {
                        'total': hardware_total,
                        'running': hardware_running,
                        'problematic': max(0, hardware_total - hardware_running)
                    }
                }
            }
        
        @self.app.route('/api/summary_bundle')
        def get_summary_bundle():
            """概要bundle：主节点 + 统计，不包含下方列表明细。"""
            try:
                # 话题列表来自 topic_info_cache；不在这里做全量订阅/全量状态计算（避免卡顿）
                topic_total = len(self.topic_info_cache or [])
                topic_problematic = 0
                action_total = int(self.action_stats.get('total_actions', 0)) if self.action_stats else 0
                action_problematic = int(self.action_stats.get('inactive_actions', 0)) if self.action_stats else 0
                node_part = _build_category_summaries_and_main_nodes()
                return jsonify({
                    'timestamp': time.time(),
                    'main_control': node_part['main_control'],
                    'data_service': node_part['data_service'],
                    'node_summaries': node_part['summaries'],
                    'topic_summary': {
                        'total': topic_total,
                        'problematic': topic_problematic
                    },
                    'action_summary': {
                        'total': action_total,
                        'problematic': action_problematic
                    }
                })
            except Exception as e:
                self.get_logger().error(f"获取概要bundle失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/list_items')
        def get_list_items():
            """
            列表数据：支持查询/分页，避免一次性把全部列表塞进概要接口。
            type: algorithm|hardware|topics|actions
            """
            try:
                list_type = request.args.get('type', 'algorithm', type=str)
                q = request.args.get('q', '', type=str).strip().lower()
                page = request.args.get('page', 1, type=int)
                per_page = request.args.get('per_page', 20, type=int)
                if per_page <= 0:
                    per_page = 20
                if page <= 0:
                    page = 1
                items = []
                if list_type in ('algorithm', 'hardware'):
                    all_nodes = self.node_stats.get('all_nodes', {}) if self.node_stats else {}
                    configured = self.monitor_config.ALGORITHM_NODES if list_type == 'algorithm' else self.monitor_config.HARDWARE_NODES
                    names = list(configured) if isinstance(configured, (list, tuple)) else []
                    def build_node_item(node_name: str):
                        status = 'fully_running' if all_nodes.get(node_name, {}).get('status') == 'running' else 'not_running'
                        return {
                            'name': node_name,
                            'display_name': node_name,
                            'status': status
                        }
                    raw = [build_node_item(n) for n in names]
                    if q:
                        raw = [it for it in raw if q in (it.get('name', '').lower() + ' ' + it.get('display_name', '').lower())]
                    # 异常优先显示
                    problematic = [it for it in raw if it.get('status') != 'fully_running']
                    running = [it for it in raw if it.get('status') == 'fully_running']
                    items = problematic + running
                elif list_type == 'topics':
                    # 只生成“当前页”的列表；status 以“是否持续收到消息”判断活跃
                    raw = []
                    now = time.time()
                    for t in (self.topic_info_cache or []):
                        name = t.get('name')
                        if not name:
                            continue
                        cache = self.topic_message_cache.get(name) or {}
                        last_update = float(cache.get('last_update', 0.0) or 0.0)
                        # 最近 2 * 监控周期内收到过消息，视作 active
                        age = (now - last_update) if last_update > 0 else None
                        status = 'active' if (name in self.topic_subscriptions or (last_update > 0 and (now - last_update) < (2.0 * self.monitor_interval))) else 'inactive'
                        mr = 0.0
                        mr = float(cache.get('message_rate', 0.0) or 0.0)
                        raw.append({
                            'name': name,
                            'status': status,
                            'is_subscribed': (name in self.topic_subscriptions),
                            'message_rate': mr,
                            'last_update_age_sec': age,
                            'info': {
                                'topic_type': t.get('topic_type', 'Unknown'),
                                'last_message_time': (cache.get('last_message') or {}).get('timestamp') if cache else None
                            }
                        })
                    if q:
                        raw = [it for it in raw if q in it.get('name', '').lower()]
                    # inactive 视作异常，排前
                    problematic = [it for it in raw if it.get('status') != 'active']
                    running = [it for it in raw if it.get('status') == 'active']
                    items = problematic + running
                elif list_type == 'actions':
                    raw = []
                    for action in list((self.action_stats or {}).get('actions', []) or []):
                        name = action.get('name')
                        if not name:
                            continue
                        raw.append({
                            'name': name,
                            'type': action.get('type', 'Unknown'),
                            # 当前策略：能被 action list 获取到，就认为在运行
                            'status': 'active'
                        })
                    if q:
                        raw = [it for it in raw if q in (it.get('name', '') or '').lower()]
                    items = raw
                elif list_type == 'current_nodes':
                    # 获取所有当前运行的节点（通过 ros2 node list）
                    raw = []
                    try:
                        result = subprocess.run(['ros2', 'node', 'list'],
                                              capture_output=True, text=True, timeout=5)
                        if result.returncode == 0:
                            for line in result.stdout.strip().split('\n'):
                                node_name = line.strip()
                                if node_name:
                                    # 所有能通过 ros2 node list 获取到的节点都视为运行中
                                    raw.append({
                                        'name': node_name,
                                        'display_name': node_name,
                                        'status': 'fully_running'
                                    })
                    except Exception as e:
                        self.get_logger().error(f"获取当前节点列表失败: {e}")
                    if q:
                        raw = [it for it in raw if q in (it.get('name', '') or '').lower()]
                    # 按名称排序，方便查看
                    raw.sort(key=lambda x: x.get('name', '').lower())
                    items = raw
                elif list_type == 'models':
                    raw = _build_model_items()
                    if q:
                        raw = [
                            it for it in raw
                            if q in ((it.get('name', '') or '').lower() + ' ' + (it.get('file_name', '') or '').lower())
                        ]
                    # 模型无“异常/正常”概念：按名称排序即可
                    raw.sort(key=lambda x: (x.get('name', '') or '').lower())
                    items = raw
                else:
                    return jsonify({'error': f'unknown list type: {list_type}'}), 400
                total = len(items)
                total_pages = (total + per_page - 1) // per_page if total > 0 else 1
                if page > total_pages:
                    page = total_pages
                start = (page - 1) * per_page
                end = start + per_page
                paged = items[start:end]
                return jsonify({
                    'type': list_type,
                    'items': paged,
                    'pagination': {
                        'page': page,
                        'per_page': per_page,
                        'total': total,
                        'total_pages': total_pages
                    }
                })
            except Exception as e:
                self.get_logger().error(f"获取列表数据失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/model_detail/<path:model_name>')
        def get_model_detail(model_name):
            """获取模型 yml 配置详情（解析后的数据 + 原始文本）。"""
            try:
                safe = _safe_basename(model_name)
                if not safe:
                    return jsonify({'error': '模型名称为空'}), 400

                # 允许传 stem 或带扩展名的文件名
                base = safe
                stem, ext = os.path.splitext(base)
                if ext.lower() not in ('.yml', '.yaml'):
                    stem = base
                    base = stem + '.yml'

                # 过滤模板
                if stem == MODEL_TEMPLATE_BASENAME:
                    return jsonify({'error': 'onnx_config 是模板，不提供详情'}), 404

                # 在目录中确认文件确实存在（同时兼容 .yaml）
                candidate_paths = [
                    os.path.join(MODEL_CONFIG_DIR, base),
                    os.path.join(MODEL_CONFIG_DIR, stem + '.yaml'),
                ]
                file_path = None
                for cp in candidate_paths:
                    if os.path.isfile(cp):
                        file_path = cp
                        break
                if not file_path:
                    return jsonify({'error': f'模型配置不存在: {stem}'}), 404

                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_text = f.read()

                parsed = None
                try:
                    parsed = yaml.safe_load(raw_text) if raw_text.strip() else None
                except Exception as e:
                    parsed = None

                return jsonify({
                    'name': stem,
                    'file_name': os.path.basename(file_path),
                    'path': file_path,
                    'parsed': parsed,
                    'raw': raw_text,
                })
            except Exception as e:
                self.get_logger().error(f"获取模型详情失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/topics_and_actions')
        def get_topics_and_actions():
            """获取话题和action的分离数据（支持分页）"""
            page = request.args.get('page', 1, type=int)
            per_page = request.args.get('per_page', 20, type=int)

            # 处理话题分页
            topics_list = []
            now = time.time()
            for t in (self.topic_info_cache or []):
                name = t.get('name')
                if not name:
                    continue
                cache = self.topic_message_cache.get(name) or {}
                last_update = float(cache.get('last_update', 0.0) or 0.0)
                status = 'active' if (last_update > 0 and (now - last_update) < (2.0 * self.monitor_interval)) else 'inactive'
                mr = float(cache.get('message_rate', 0.0) or 0.0)
                topics_list.append({
                    'name': name,
                    'status': status,
                    'message_rate': mr,
                    'topic_type': t.get('topic_type', 'Unknown')
                })
            topics_total = len(topics_list)
            topics_total_pages = (topics_total + per_page - 1) // per_page if topics_total > 0 else 1
            topics_start = (page - 1) * per_page
            topics_end = topics_start + per_page
            topics_paginated = topics_list[topics_start:topics_end]

            # 处理action分页
            actions_list = []
            for action in list(self.action_stats.get('actions', []) or []):
                name = action.get('name')
                if not name:
                    continue
                actions_list.append({
                    'name': name,
                    'type': action.get('type', 'Unknown'),
                    'status': 'active'
                })
            actions_total = len(actions_list)
            actions_total_pages = (actions_total + per_page - 1) // per_page if actions_total > 0 else 1
            actions_start = (page - 1) * per_page
            actions_end = actions_start + per_page
            actions_paginated = actions_list[actions_start:actions_end]

            return jsonify({
                'topics': {
                    'items': topics_paginated,
                    'pagination': {
                        'page': page,
                        'per_page': per_page,
                        'total': topics_total,
                        'total_pages': topics_total_pages
                    }
                },
                'actions': {
                    'items': actions_paginated,
                    'pagination': {
                        'page': page,
                        'per_page': per_page,
                        'total': actions_total,
                        'total_pages': actions_total_pages
                    }
                }
            })

        @self.app.route('/api/hardware_stats')
        def get_hardware_stats():
            return jsonify(self.hardware_stats)
        
        @self.app.route('/api/categorized_nodes')
        def get_categorized_nodes():
            """获取分类节点状态（使用配置文件，支持分页）"""
            try:
                # 获取分页参数（每个分类独立分页）
                main_control_page = request.args.get('main_control_page', 1, type=int)
                data_service_page = request.args.get('data_service_page', 1, type=int)
                hardware_page = request.args.get('hardware_page', 1, type=int)
                algorithm_page = request.args.get('algorithm_page', 1, type=int)
                per_page = request.args.get('per_page', 20, type=int)

                # 兼容旧的page参数（如果存在，所有分类使用同一个page）
                if 'page' in request.args:
                    page = request.args.get('page', 1, type=int)
                    main_control_page = page
                    data_service_page = page
                    hardware_page = page
                    algorithm_page = page

                return jsonify(_build_categorized_nodes(
                    main_control_page=main_control_page,
                    data_service_page=data_service_page,
                    hardware_page=hardware_page,
                    algorithm_page=algorithm_page,
                    per_page=per_page
                ))

            except Exception as e:
                self.get_logger().error(f"获取分类节点状态失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/dashboard_snapshot')
        def get_dashboard_snapshot():
            """
            面板快照：一次请求返回主要缓存数据，减少前端并发请求。
            仅读取缓存数据，不触发采集。
            """
            try:
                hardware_page = request.args.get('hardware_page', 1, type=int)
                algorithm_page = request.args.get('algorithm_page', 1, type=int)
                per_page = request.args.get('per_page', 20, type=int)
                categorized = _build_categorized_nodes(
                    main_control_page=1,
                    data_service_page=1,
                    hardware_page=hardware_page,
                    algorithm_page=algorithm_page,
                    per_page=per_page
                )
                return jsonify({
                    'timestamp': time.time(),
                    'system_stats': _system_stats_with_disk_partitions(),
                    'gpu_stats': self.gpu_stats,
                    'hardware_stats': self.hardware_stats,
                    'topic_stats': self.topic_stats,
                    'action_stats': self.action_stats,
                    'categorized_nodes': categorized
                })
            except Exception as e:
                self.get_logger().error(f"获取dashboard快照失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/topic_detail/<path:topic_name>')
        def get_topic_detail(topic_name):
            """获取话题详细信息（点开详情时查询publishers/subscribers）"""
            try:
                # 确保话题名称格式正确（添加前导斜杠）
                if not topic_name.startswith('/'):
                    topic_name = '/' + topic_name

                # 从缓存中获取话题信息
                topic_info = None
                if isinstance(self.topic_info_cache, list):
                    for topic in self.topic_info_cache:
                        if topic.get('name') == topic_name:
                            topic_info = topic
                            break

                if not topic_info:
                    return jsonify({'error': f'话题 {topic_name} 不存在'}), 404

                topic_type = topic_info.get('topic_type', 'Unknown')

                # 从缓存获取最后一条消息和消息频率（如果缓存中有）
                last_message = None
                message_rate = 0.0
                if topic_name in self.topic_message_cache:
                    cache = self.topic_message_cache[topic_name]
                    last_message = cache.get('last_message')
                    message_rate = cache.get('message_rate', 0.0)
                    # 若 content 尚未生成，按需反序列化并转为 YAML 文本
                    if last_message and not last_message.get('content') and cache.get('last_serialized') and topic_type and topic_type != 'Unknown':
                        try:
                            from rclpy.serialization import deserialize_message
                            from rosidl_runtime_py.utilities import get_message
                            msg_cls = get_message(topic_type)
                            msg_obj = deserialize_message(cache['last_serialized'], msg_cls)
                            # 尽量用 str(msg)（比递归展开快很多，且可读）
                            content = str(msg_obj)
                            last_message['content'] = content
                        except Exception:
                            # 反序列化失败则不阻塞接口
                            last_message['content'] = None

                # 查询 publishers 和 subscribers 信息（返回字符串数组，方便前端显示）
                publishers = []
                subscribers = []
                try:
                    publishers_info = self.get_publishers_info_by_topic(topic_name)
                    for pub_info in publishers_info:
                        node_name = None
                        if hasattr(pub_info, 'node_name'):
                            node_name = pub_info.node_name
                            if callable(node_name):
                                node_name = node_name()
                        if node_name:
                            publishers.append(node_name)
                except Exception as e:
                    self.get_logger().debug(f"获取publishers信息失败 {topic_name}: {e}")

                try:
                    subscribers_info = self.get_subscriptions_info_by_topic(topic_name)
                    for sub_info in subscribers_info:
                        node_name = None
                        if hasattr(sub_info, 'node_name'):
                            node_name = sub_info.node_name
                            if callable(node_name):
                                node_name = node_name()
                        if node_name:
                            subscribers.append(node_name)
                except Exception as e:
                    self.get_logger().debug(f"获取subscribers信息失败 {topic_name}: {e}")

                result = {
                    'topic_name': topic_name,
                    'topic_type': topic_type,
                    'publishers': publishers,
                    'subscribers': subscribers,
                    'publishers_count': len(publishers),
                    'subscribers_count': len(subscribers),
                    # 直接返回缓存的完整消息（包含 content / msg_type 等）
                    'last_message': last_message,
                    'last_message_time': last_message.get('timestamp') if last_message else None,
                    'message_rate': message_rate
                }

                return jsonify(result)

            except Exception as e:
                self.get_logger().error(f"获取话题详情失败: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/debug/topic_collectors')
        def debug_topic_collectors():
            """调试接口：查看话题信息缓存状态"""
            try:
                debug_info = {}
                # 检查topic_info_cache是否为字典类型
                if isinstance(self.topic_info_cache, dict):
                    for topic_name, topic_info in self.topic_info_cache.items():
                        debug_info[topic_name] = {
                            'topic_type': topic_info.get('topic_type', 'Unknown'),
                            'publishers': topic_info.get('publishers', 0),
                            'subscribers': topic_info.get('subscribers', 0),
                            'status': 'active' if (topic_info.get('publishers', 0) > 0 or topic_info.get('subscribers', 0) > 0) else 'inactive'
                        }
                else:
                    # 如果是列表类型，转换为字典
                    for topic_info in self.topic_info_cache:
                        topic_name = topic_info.get('name', 'unknown')
                        debug_info[topic_name] = {
                            'topic_type': topic_info.get('topic_type', 'Unknown'),
                            'publishers': topic_info.get('publishers', 0),
                            'subscribers': topic_info.get('subscribers', 0),
                            'status': 'active' if (topic_info.get('publishers', 0) > 0 or topic_info.get('subscribers', 0) > 0) else 'inactive'
                        }
                return jsonify({
                    'total_topics': len(debug_info),
                    'topics': debug_info
                })
            except Exception as e:
                self.get_logger().error(f"调试话题信息失败: {e}")
                return jsonify({'error': str(e)}), 500
    
    def _run_web_server(self):
        """运行Web服务器"""
        try:
            # 屏蔽Werkzeug的请求访问日志（只看监控更新日志）
            import logging
            wlog = logging.getLogger('werkzeug')
            wlog.setLevel(logging.ERROR)
            wlog.disabled = True
            try:
                self.app.logger.disabled = True
            except Exception:
                pass
            self.app.run(host='0.0.0.0', port=8081, debug=False)
        except Exception as e:
            self.get_logger().error(f"Web服务器运行失败: {e}")
    
    def _init_monitoring(self):
        """初始化监控"""
        # 获取系统基本信息
        self.system_info = {
            'hostname': os.uname().nodename,
            'platform': os.uname().sysname,
            'architecture': os.uname().machine,
            'cpu_count': psutil.cpu_count(),
            'memory_total': psutil.virtual_memory().total
        }
        
        self.get_logger().info(f"系统信息: {self.system_info}")
    
    
    def _monitor_system_resources(self):
        """监控系统资源"""
        try:
            # CPU使用率 - 使用非阻塞方式获取
            # 第一次调用需要初始化，后续调用使用interval=None来获取非阻塞的瞬时值
            if not self._cpu_percent_initialized:
                # 第一次调用，初始化CPU使用率计算（这会阻塞一小段时间）
                psutil.cpu_percent(interval=0.1)
                self._cpu_percent_initialized = True
                # 获取第一次的值
                cpu_percent = psutil.cpu_percent(interval=None)
            else:
                # 后续调用，使用非阻塞方式获取自上次调用以来的平均值
                cpu_percent = psutil.cpu_percent(interval=None)
            
            # 内存使用率
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # 网络I/O
            network = psutil.net_io_counters()
            
            # 存储监控数据（磁盘监控在_check_disk_space中单独处理）
            self.system_stats = {
                'timestamp': time.time(),
                'cpu_percent': cpu_percent,
                'memory_percent': memory_percent,
                'memory_used': memory.used,
                'memory_total': memory.total,
                'memory_available': memory.available,
                'network_bytes_sent': network.bytes_sent,
                'network_bytes_recv': network.bytes_recv,
                'load_average': os.getloadavg() if hasattr(os, 'getloadavg') else [0, 0, 0]
            }
            
        except Exception as e:
            self.get_logger().error(f"系统资源监控失败: {e}")
    
    def _monitor_gpu_resources(self):
        """监控GPU资源"""
        try:
            gpu_stats = []
            
            # 尝试获取GPU信息
            try:
                gpus = GPUtil.getGPUs()
                for gpu in gpus:
                    gpu_stats.append({
                        'id': gpu.id,
                        'name': gpu.name,
                        'load': gpu.load * 100,  # GPU使用率
                        'memory_used': gpu.memoryUsed,
                        'memory_total': gpu.memoryTotal,
                        'memory_percent': (gpu.memoryUsed / gpu.memoryTotal) * 100,
                        'temperature': gpu.temperature
                    })
            except Exception as e:
                self.get_logger().debug(f"GPU监控不可用: {e}")
            
            self.gpu_stats = {
                'timestamp': time.time(),
                'gpus': gpu_stats
            }
            
        except Exception as e:
            self.get_logger().error(f"GPU资源监控失败: {e}")
    
    def _monitor_hardware_status(self):
        """监控硬件状态（GPU、磁盘、内存）"""
        try:
            self.get_logger().info("开始硬件状态监控...")
            
            # 1. 检查GPU状态
            gpu_status = self._check_gpu_status()
            
            # 2. 检查磁盘空间
            disk_status = self._check_disk_space()
            
            # 3. 检查内存状态
            memory_status = self._check_memory_status()
            
            # 汇总硬件状态
            self.hardware_stats = {
                'timestamp': time.time(),
                'gpu_status': gpu_status,
                'disk_status': disk_status,
                'memory_status': memory_status,
                'overall_status': self._calculate_overall_hardware_status(
                    gpu_status, disk_status, memory_status
                )
            }
            
            self.get_logger().info("硬件状态监控完成")
            
        except Exception as e:
            self.get_logger().error(f"硬件状态监控失败: {e}")
    
    def _check_hardware_node_topic_status(self, node_name: str) -> str:
        """
        检查硬件节点的话题消息状态
        返回: 'ok' - 正常, 'stale' - 消息过期, 'no_message' - 无消息
        """
        try:
            # 获取该节点发布的所有话题
            topics = self.get_topic_names_and_types()
            node_topics = []
            
            for topic_name, topic_types in topics:
                # 获取发布者信息
                try:
                    publishers_info = self.get_publishers_info_by_topic(topic_name)
                    for pub_info in publishers_info:
                        # 检查发布者是否是目标节点
                        pub_node_name = None
                        if hasattr(pub_info, 'node_name'):
                            pub_node_name = pub_info.node_name
                            if callable(pub_node_name):
                                pub_node_name = pub_node_name()
                        
                        if pub_node_name == node_name:
                            node_topics.append(topic_name)
                            break
                except Exception:
                    continue
            
            if not node_topics:
                # 节点没有发布任何话题
                return 'no_message'
            
            # 检查是否有任何话题有最近的消息
            current_time = time.time()
            timeout = self.hardware_thresholds['hardware_topic_timeout']
            has_recent_message = False
            
            for topic_name in node_topics:
                if topic_name in self.topic_message_cache:
                    cache = self.topic_message_cache[topic_name]
                    last_update = cache.get('last_update', 0)
                    if last_update > 0 and (current_time - last_update) < timeout:
                        has_recent_message = True
                        break
            
            if has_recent_message:
                return 'ok'
            else:
                # 检查是否有任何消息（即使过期）
                has_any_message = False
                for topic_name in node_topics:
                    if topic_name in self.topic_message_cache:
                        cache = self.topic_message_cache[topic_name]
                        if cache.get('last_message') is not None:
                            has_any_message = True
                            break
                
                if has_any_message:
                    return 'stale'  # 有消息但过期
                else:
                    return 'no_message'  # 完全没有消息
                    
        except Exception as e:
            self.get_logger().debug(f"检查硬件节点 {node_name} 话题状态失败: {e}")
            return 'no_message'
    
    def _check_gpu_status(self):
        """检查GPU状态"""
        gpu_status = {
            'gpu_count': 0,
            'gpus': [],
            'total_memory_gb': 0,
            'used_memory_gb': 0,
            'free_memory_gb': 0,
            'memory_usage_percent': 0,
            'status': 'unknown'
        }
        
        try:
            # 使用GPUtil获取GPU信息
            gpus = GPUtil.getGPUs()
            gpu_status['gpu_count'] = len(gpus)
            
            total_memory = 0
            used_memory = 0
            
            for gpu in gpus:
                gpu_info = {
                    'id': gpu.id,
                    'name': gpu.name,
                    'load_percent': gpu.load * 100,
                    'memory_total_mb': gpu.memoryTotal,
                    'memory_used_mb': gpu.memoryUsed,
                    'memory_free_mb': gpu.memoryTotal - gpu.memoryUsed,
                    'memory_usage_percent': (gpu.memoryUsed / gpu.memoryTotal) * 100,
                    'temperature': gpu.temperature
                }
                gpu_status['gpus'].append(gpu_info)
                
                total_memory += gpu.memoryTotal
                used_memory += gpu.memoryUsed
            
            # 转换为GB
            gpu_status['total_memory_gb'] = total_memory / 1024
            gpu_status['used_memory_gb'] = used_memory / 1024
            gpu_status['free_memory_gb'] = (total_memory - used_memory) / 1024
            gpu_status['memory_usage_percent'] = (used_memory / total_memory) * 100 if total_memory > 0 else 0
            
            # 判断GPU状态
            if gpu_status['free_memory_gb'] < self.hardware_thresholds['gpu_memory_min_gb']:
                gpu_status['status'] = 'warning'
            else:
                gpu_status['status'] = 'normal'
                
        except Exception as e:
            gpu_status['status'] = 'error'
            gpu_status['error'] = str(e)
            self.get_logger().error(f"GPU状态检查失败: {e}")
        
        return gpu_status
    
    def _check_disk_space(self):
        """检查磁盘空间 - 只监控配置文件中指定的磁盘"""
        disk_status = {
            'partitions': [],
            'overall_status': 'unknown'
        }
        
        try:
            if not self.disk_config:
                raise ValueError("磁盘监控配置为空，请在配置文件中配置DISK_MONITOR_CONFIG")
            
            # 获取所有磁盘分区
            partitions = psutil.disk_partitions()
            
            # 创建设备到挂载点的映射
            device_to_mountpoint = {}
            for partition in partitions:
                device_to_mountpoint[partition.device] = partition
            
            # 只监控配置文件中指定的磁盘
            disk_status_map = {}
            for disk_cfg in self.disk_config:
                device = disk_cfg.get('device')
                display_name = disk_cfg.get('display_name')
                
                if not device or not display_name:
                    raise ValueError(f"磁盘配置格式错误，需要包含device和display_name: {disk_cfg}")
                
                if device not in device_to_mountpoint:
                    self.get_logger().warning(f"磁盘设备 {device} ({display_name}) 未找到或未挂载")
                    disk_status_map[display_name] = {
                        'display_name': display_name,
                        'device': device,
                        'status': 'not_found',
                        'error': f'设备 {device} 未找到或未挂载'
                    }
                    continue
                
                partition = device_to_mountpoint[device]
                try:
                    usage = psutil.disk_usage(partition.mountpoint)
                    
                    partition_info = {
                        'display_name': display_name,
                        'device': device,
                        'mountpoint': partition.mountpoint,
                        'filesystem': partition.fstype,
                        'total_gb': usage.total / (1024**3),
                        'used_gb': usage.used / (1024**3),
                        'free_gb': usage.free / (1024**3),
                        'usage_percent': (usage.used / usage.total) * 100
                    }
                    
                    # 根据显示名称判断阈值
                    if '系统' in display_name or 'system' in display_name.lower():
                        min_gb = self.hardware_thresholds.get('system_disk_min_gb', 5.0)
                    elif '数据' in display_name or 'data' in display_name.lower():
                        min_gb = self.hardware_thresholds.get('data_disk_min_gb', 10.0)
                    else:
                        min_gb = 5.0  # 默认值
                    
                    if partition_info['free_gb'] < min_gb:
                        partition_info['status'] = 'warning'
                    else:
                        partition_info['status'] = 'normal'
                    
                    disk_status_map[display_name] = partition_info
                    disk_status['partitions'].append(partition_info)
                    
                except PermissionError as e:
                    self.get_logger().error(f"无法访问磁盘 {device} ({display_name}): {e}")
                    disk_status_map[display_name] = {
                        'display_name': display_name,
                        'device': device,
                        'status': 'error',
                        'error': f'权限错误: {str(e)}'
                    }
                except Exception as e:
                    self.get_logger().error(f"检查磁盘 {device} ({display_name}) 失败: {e}")
                    disk_status_map[display_name] = {
                        'display_name': display_name,
                        'device': device,
                        'status': 'error',
                        'error': str(e)
                    }
            
            # 判断整体磁盘状态
            statuses = [p.get('status', 'unknown') for p in disk_status['partitions']]
            if 'error' in statuses or 'not_found' in statuses:
                disk_status['overall_status'] = 'error'
            elif 'warning' in statuses:
                disk_status['overall_status'] = 'warning'
            elif all(s == 'normal' for s in statuses):
                disk_status['overall_status'] = 'normal'
            else:
                disk_status['overall_status'] = 'unknown'
                
        except Exception as e:
            disk_status['overall_status'] = 'error'
            disk_status['error'] = str(e)
            self.get_logger().error(f"磁盘空间检查失败: {e}")
        
        return disk_status
    
    def _check_memory_status(self):
        """检查内存状态"""
        memory_status = {
            'total_gb': 0,
            'used_gb': 0,
            'free_gb': 0,
            'available_gb': 0,
            'usage_percent': 0,
            'status': 'unknown'
        }
        
        try:
            memory = psutil.virtual_memory()
            
            memory_status['total_gb'] = memory.total / (1024**3)
            memory_status['used_gb'] = memory.used / (1024**3)
            memory_status['free_gb'] = memory.free / (1024**3)
            memory_status['available_gb'] = memory.available / (1024**3)
            memory_status['usage_percent'] = memory.percent
            
            # 判断内存状态
            if memory_status['available_gb'] < self.hardware_thresholds['system_memory_min_gb']:
                memory_status['status'] = 'warning'
            else:
                memory_status['status'] = 'normal'
                
        except Exception as e:
            memory_status['status'] = 'error'
            memory_status['error'] = str(e)
            self.get_logger().error(f"内存状态检查失败: {e}")
        
        return memory_status
    
    def _calculate_overall_hardware_status(self, gpu_status, disk_status, memory_status):
        """计算整体硬件状态"""
        statuses = []
        
        # GPU状态
        statuses.append(gpu_status['status'])
        
        # 磁盘状态
        statuses.append(disk_status['overall_status'])
        
        # 内存状态
        statuses.append(memory_status['status'])
        
        # 计算整体状态
        if 'error' in statuses:
            return 'error'
        elif 'warning' in statuses:
            return 'warning'
        else:
            return 'normal'
    
    def _monitor_ros2_nodes(self):
        """监控ROS2节点状态"""
        try:
            # 获取所有可能的节点（从install目录扫描）
            all_possible_nodes = self._get_all_possible_nodes()
            
            # 获取当前运行的节点
            running_nodes = self._get_running_nodes()
            
            # 合并节点信息
            node_details = self._merge_node_info(all_possible_nodes, running_nodes)
            
            # 分类节点
            categorized_nodes = self._categorize_nodes(node_details)
            
            self.node_stats = {
                'timestamp': time.time(),
                'all_nodes': categorized_nodes['all_nodes'],
                'main_control_nodes': categorized_nodes['main_control_nodes'],
                'other_nodes': categorized_nodes['other_nodes'],
                'total_nodes': len(all_possible_nodes),
                'running_nodes': len([n for n in categorized_nodes['all_nodes'].values() if n['status'] == 'running']),
                'stopped_nodes': len([n for n in categorized_nodes['all_nodes'].values() if n['status'] == 'stopped'])
            }
            
        except Exception as e:
            self.get_logger().error(f"ROS2节点监控失败: {e}")
    
    def _get_all_possible_nodes(self):
        """从install目录扫描所有可能的节点"""
        possible_nodes = set()
        
        try:
            # 扫描install目录下的所有包 - 使用相对路径
            install_dir = str(self.workspace_root / 'install')
            if os.path.exists(install_dir):
                for package_dir in os.listdir(install_dir):
                    package_path = os.path.join(install_dir, package_dir)
                    if os.path.isdir(package_path):
                        # 查找lib目录下的可执行文件
                        lib_dir = os.path.join(package_path, "lib", package_dir)
                        if os.path.exists(lib_dir):
                            for file in os.listdir(lib_dir):
                                file_path = os.path.join(lib_dir, file)
                                if os.path.isfile(file_path) and os.access(file_path, os.X_OK):
                                    # 提取节点名称（去掉包名前缀）
                                    node_name = file
                                    if node_name.startswith(package_dir + "_"):
                                        node_name = node_name[len(package_dir) + 1:]
                                    # 添加斜杠前缀
                                    possible_nodes.add("/" + node_name)
        except Exception as e:
            self.get_logger().error(f"扫描install目录失败: {e}")
        
        return list(possible_nodes)
    
    def _get_running_nodes(self):
        """获取当前运行的节点"""
        try:
            result = subprocess.run(['ros2', 'node', 'list'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                nodes = []
                for line in result.stdout.strip().split('\n'):
                    if line.strip():
                        nodes.append(line.strip())
                return nodes
            return []
        except Exception as e:
            self.get_logger().error(f"获取运行节点列表失败: {e}")
            return []
    
    def _merge_node_info(self, all_nodes, running_nodes):
        """合并节点信息"""
        node_details = {}
        
        # 获取配置列表中的所有节点
        config_node_names = set()
        # 主控节点
        main_control_nodes = [node['name'] for node in self.monitor_config.MAIN_CONTROL_NODES]
        config_node_names.update(main_control_nodes)
        # 数据服务节点
        data_service_nodes = list(self.monitor_config.DATA_SERVICE_NODES) if isinstance(self.monitor_config.DATA_SERVICE_NODES, (list, tuple)) else []
        config_node_names.update(data_service_nodes)
        # 硬件节点
        hardware_nodes = list(self.monitor_config.HARDWARE_NODES) if isinstance(self.monitor_config.HARDWARE_NODES, (list, tuple)) else []
        config_node_names.update(hardware_nodes)
        # 算法节点
        algorithm_nodes = list(self.monitor_config.ALGORITHM_NODES) if isinstance(self.monitor_config.ALGORITHM_NODES, (list, tuple)) else []
        config_node_names.update(algorithm_nodes)
        
        # 先添加所有可能的节点
        for node_name in all_nodes:
            node_details[node_name] = {
                'name': node_name,
                'status': 'stopped',
                'last_seen': None,
                'pid': None,
                'uptime': None,
                'memory_usage': None,
                'cpu_usage': None,
                'category': 'other'
            }
        
        # 标记运行中的节点（包括C++节点，它们可能不在all_nodes中）
        for node_name in running_nodes:
            if node_name in node_details:
                node_details[node_name]['status'] = 'running'
                node_details[node_name]['last_seen'] = time.time()
            else:
                # C++节点可能不在install目录中，需要添加到node_details
                node_details[node_name] = {
                    'name': node_name,
                    'status': 'running',
                    'last_seen': time.time(),
                    'pid': None,
                    'uptime': None,
                    'memory_usage': None,
                    'cpu_usage': None,
                    'category': 'other'
                }
        
        # 确保配置列表中的所有节点都被添加到监控列表，如果没有就添加异常状态
        for node_name in config_node_names:
            if node_name not in node_details:
                # 节点不在监控列表中，添加为stopped状态（异常状态）
                node_details[node_name] = {
                    'name': node_name,
                    'status': 'stopped',
                    'last_seen': None,
                    'pid': None,
                    'uptime': None,
                    'memory_usage': None,
                    'cpu_usage': None,
                    'category': 'other',
                    'missing_from_system': True  # 标记为系统中缺失的节点
                }
        
        return node_details
    
    def _categorize_nodes(self, node_details):
        """分类节点（已废弃，详细分类在get_categorized_nodes中完成）"""
        main_control_nodes = {}
        other_nodes = {}
        all_nodes = {}
        
        # 所有节点都归为other，详细分类在API中完成
        for node_name, node_info in node_details.items():
                node_info['category'] = 'other'
                other_nodes[node_name] = node_info
                all_nodes[node_name] = node_info
        
        return {
            'all_nodes': all_nodes,
            'main_control_nodes': main_control_nodes,
            'other_nodes': other_nodes
        }
    
    def _is_action(self, topic_name: str, topic_type: str) -> bool:
        """判断是否为action（不是topic）"""
        # action通常以/action/开头，或者类型包含Action
        if '/action/' in topic_name or topic_name.startswith('/action'):
            return True
        if 'Action' in topic_type or 'action' in topic_type.lower():
            return True
        return False
    
    def _get_ros2_topics_native(self):
        """获取话题列表（过滤action），仅返回 name/type，不做端点图查询。"""
        try:
            topics = self.get_topic_names_and_types()
            topic_details = []
            for topic_name, topic_types in topics:
                topic_type = topic_types[0] if topic_types else 'Unknown'
                if self._is_action(topic_name, topic_type):
                    continue
                topic_details.append({'name': topic_name, 'topic_type': topic_type})
            return topic_details
        except Exception as e:
            self.get_logger().error(f"获取ROS2话题列表失败: {e}")
            return []



    # NOTE: 历史消息接口已移除（仅保留“最新消息 + Hz”两个需求），避免HTTP请求触发临时订阅/阻塞spin。

    def _create_topic_subscriber(self, topic_name: str, topic_type: str):
        """为话题创建订阅者以缓存消息和计算频率"""
        if topic_name in self.topic_subscriptions:
            return  # 已经订阅了
        if not topic_type or topic_type == 'Unknown':
            return
        if topic_type in self._failed_msg_types:
            return
        
        try:
            from rosidl_runtime_py.utilities import get_message
            from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
            
            msg_class = get_message(topic_type)
            
            # 初始化消息缓存
            if topic_name not in self.topic_message_cache:
                self.topic_message_cache[topic_name] = {
                    'last_message': None,
                    'message_rate': 0.0,
                    'last_update': time.time(),
                    'message_timestamps': []  # 存储消息时间戳列表，用于计算频率
                }
            
            # 创建QoS配置
            qos_profile = QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1
            )
            
            def message_callback(msg):
                try:
                    current_time = time.time()
                    cache = self.topic_message_cache.get(topic_name)
                    if not cache:
                        return

                    # 只做轻量工作：序列化 + 频率统计
                    # 避免在高频topic回调里做 YAML/递归字段展开（会导致主线程卡住）
                    from rclpy.serialization import serialize_message
                    cache['last_serialized'] = serialize_message(msg)
                    cache['last_message'] = {
                        'timestamp': current_time,
                        'msg_type': topic_type,
                        # content 延迟到详情接口再生成
                        'content': None,
                    }
                    
                    # 更新消息时间戳列表
                    cache['message_timestamps'].append(current_time)
                    
                    # 清理7秒之前的消息时间戳
                    cutoff_time = current_time - self.timestamp_cleanup_threshold
                    cache['message_timestamps'] = [ts for ts in cache['message_timestamps'] if ts > cutoff_time]
                    
                    # 计算最近5秒的平均频率
                    window_start = current_time - self.rate_calculation_window
                    recent_timestamps = [ts for ts in cache['message_timestamps'] if ts >= window_start]
                    if len(recent_timestamps) > 0:
                        # 计算时间跨度（实际收到消息的时间范围）
                        if len(recent_timestamps) == 1:
                            # 只有一条消息，无法计算频率
                            cache['message_rate'] = 0.0
                        else:
                            time_span = recent_timestamps[-1] - recent_timestamps[0]
                            if time_span > 0:
                                # 消息数量除以时间跨度得到频率
                                cache['message_rate'] = (len(recent_timestamps) - 1) / time_span
                            else:
                                # 时间跨度为0，使用窗口时间计算
                                cache['message_rate'] = len(recent_timestamps) / self.rate_calculation_window
                    else:
                        cache['message_rate'] = 0.0
                    
                    cache['last_update'] = current_time
                    
                except Exception as e:
                    self.get_logger().debug(f"处理话题 {topic_name} 消息回调失败: {e}")
            
            subscription = self.create_subscription(
                msg_class,
                topic_name,
                message_callback,
                qos_profile
            )
            
            self.topic_subscriptions[topic_name] = subscription
            self.get_logger().debug(f"为话题 {topic_name} 创建订阅者成功")
            
        except Exception as e:
            self.get_logger().debug(f"为话题 {topic_name} 创建订阅者失败: {e}")
            # 记录失败的消息类型，避免重复尝试
            if topic_type not in self._failed_msg_types:
                self._failed_msg_types.add(topic_type)
    
    def _cleanup_inactive_topic_subscriptions(self, active_topics: set):
        """清理不活跃话题的订阅者"""
        topics_to_remove = []
        for topic_name in self.topic_subscriptions.keys():
            if topic_name not in active_topics:
                topics_to_remove.append(topic_name)
        
        for topic_name in topics_to_remove:
            try:
                subscription = self.topic_subscriptions.pop(topic_name)
                self.destroy_subscription(subscription)
                # 保留消息缓存，但标记为过期
                if topic_name in self.topic_message_cache:
                    self.topic_message_cache[topic_name]['last_update'] = 0
                self.get_logger().debug(f"清理话题 {topic_name} 的订阅者")
            except Exception as e:
                self.get_logger().debug(f"清理话题 {topic_name} 订阅者失败: {e}")

    def _monitor_ros2_topics(self):
        """已废弃：topic监控由 `_topics_timer_cb` 完成（订阅+缓存最新消息+Hz）。"""
        return

    def _monitor_ros2_actions(self):
        """监控ROS2 action状态"""
        try:
            current_time = time.time()
            
            # 使用ROS2命令行工具获取action列表（优先用 -t 一次拿到type，避免对每个action跑info）
            try:
                t0 = time.monotonic()
                result = subprocess.run(
                    ['ros2', 'action', 'list', '-t'],
                    capture_output=True,
                    text=True,
                    timeout=3
                )
                dt_list = time.monotonic() - t0
                
                if result.returncode != 0:
                    raise RuntimeError(f"ros2 action list -t failed rc={result.returncode} stderr={result.stderr.strip()[:200]}")
                
                action_details = []
                for line in (result.stdout or "").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    # 格式通常为：/xxx [pkg_name/action/Type]
                    m = re.match(r'^(\S+)\s+\[(.+?)\]\s*$', s)
                    if m:
                        action_name, action_type = m.group(1), m.group(2)
                    else:
                        action_name, action_type = s, 'Unknown'

                    action_info = {
                        'name': action_name,
                        'type': action_type,
                        # 当前策略：能从 action list 获取到，说明 action 正在运行
                        'status': 'active',
                    }

                    action_details.append(action_info)
                
                self.action_stats = {
                    'timestamp': current_time,
                    'actions': action_details,
                    'total_actions': len(action_details),
                    'active_actions': len([a for a in action_details if a.get('status') == 'active']),
                    'inactive_actions': 0
                }
                if dt_list > 1.0:
                    self.get_logger().warning(f"[ACTION] list -t slow dt={dt_list:.3f}s total={len(action_details)}")
                
            except subprocess.TimeoutExpired:
                self.get_logger().warning("获取ROS2 action列表超时")
                self.action_stats = {
                    'timestamp': current_time,
                    'actions': [],
                    'total_actions': 0,
                    'active_actions': 0,
                    'inactive_actions': 0,
                    'error': '获取action列表超时'
                }
            except Exception as e:
                self.get_logger().error(f"获取ROS2 action列表失败: {e}")
                self.action_stats = {
                    'timestamp': current_time,
                    'actions': [],
                    'total_actions': 0,
                    'active_actions': 0,
                    'inactive_actions': 0,
                    'error': str(e)
                }
                
        except Exception as e:
            self.get_logger().error(f"ROS2 action监控失败: {e}")
            self.action_stats = {
                'timestamp': time.time(),
                'actions': [],
                'total_actions': 0,
                'active_actions': 0,
                'inactive_actions': 0,
                'error': str(e)
            }

    

    


def main(args=None):
    rclpy.init(args=args)
    
    try:
        monitor_panel = WebMonitorPanel()
        rclpy.spin(monitor_panel)
    except KeyboardInterrupt:
        print("Web监控面板被用户中断")
    except Exception as e:
        print(f"Web监控面板运行失败: {e}")
        import traceback
        print(f"详细错误信息: {traceback.format_exc()}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        print("Web监控面板已关闭")


if __name__ == '__main__':
    main()
