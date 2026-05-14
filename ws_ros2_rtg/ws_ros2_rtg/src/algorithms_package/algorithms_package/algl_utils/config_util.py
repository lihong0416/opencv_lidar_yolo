import os
import importlib
import inspect

def get_algl_config_for_package(
    package_name: str,
    suffix: str = "",
    env_var: str = "rtg_code",
    default_code: str = "652",
):
    """
    根据“指定包名”和环境变量加载对应包的 config。

    :param package_name: 算法包名，比如 "algl_truck_detect_package" 或 "algorithms_package"
    :param suffix: 与 get_algl_config 一致，用于区分不同版本的配置（例如 "_debug", "_test"）
    :param env_var: 用于指定环境码的环境变量名，默认 "rtg_code"
    :param default_code: 如果环境变量不存在或为空时使用的默认值，默认 "652"
    :return: 对应模块中的 `config` 变量
    """
    rtg_code = os.environ.get(env_var, default_code)
    if not rtg_code:
        rtg_code = default_code

    config_path = f"{package_name}.configs.{rtg_code}{suffix}"
    module = importlib.import_module(config_path)
    return getattr(module, "config")

def get_algl_config(suffix: str = "", prefer_own_package=False):
    """
    自动加载算法包的配置文件。
    优先使用调用链中“最外层（靠近用户代码的）”的 algl_ 或 algorithms_ 包。
    """
    package_name = get_algorithm_package_name(prefer_own_package)
    rtg_code = os.environ.get("rtg_code", "652")
    config_path = f"{package_name}.configs.{rtg_code}{suffix}"

    module = importlib.import_module(config_path)
    return getattr(module, "config")


IGNORED_PREFIXES = ("rtg_performance_",)


def get_algorithm_package_name(prefer_own_package: bool = False) -> str:
    """
    自动识别当前执行的算法包名。
    - 扫描调用栈，找到以 algl_/algorithms_/rtg_main_ 开头的模块。
    - 自动跳过性能分析/调试类包（IGNORED_PREFIXES）。
    - prefer_own_package=True 时取调用栈底部（离用户最近）的算法包。
    """
    stack = inspect.stack()
    matched = []

    for frame_info in stack:
        module = inspect.getmodule(frame_info.frame)
        if not module:
            continue
        name = getattr(module, "__package__", None) or module.__name__
        # 按层级分解包路径
        for part in name.split("."):
            if part.startswith(("algl_", "algorithms_", "rtg_main_")):
                # 跳过调试和性能包
                if any(part.startswith(pfx) for pfx in IGNORED_PREFIXES):
                    continue
                matched.append(part)

    if not matched:
        raise RuntimeError("未检测到 algl_/algorithms_/rtg_main_ 前缀的算法包，请确认调用栈中存在算法包。")

    first, last = matched[0], matched[-1]
    package_name = first if prefer_own_package else last

    # print(f"[CONFIG] Detected algorithm package: {package_name}")
    return package_name
