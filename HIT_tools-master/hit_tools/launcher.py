#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标定工具主界面
在此选择并启动各标定工具，关闭子工具窗口即返回本界面。
"""
import sys
import os
import subprocess
import threading

config_tools_dir = os.path.dirname(os.path.abspath(__file__))
if config_tools_dir not in sys.path:
    sys.path.insert(0, config_tools_dir)

import tkinter as tk
from tkinter import ttk

# 使用默认样式，不再使用自定义主题

# 工具列表：(显示名称, 子目录名, main 入口脚本名)
TOOLS = [
    ("着箱标定工具", "stack_land_config", "main.py"),
    ("大车防撞雷达标定工具", "calibration_tool", "main.py"),
    ("大车防撞视觉标定工具", "gantry_collision_config", "main.py"),
    ("车头防砸标定工具", "anti_truck_cabin_config", "main.py"),
]


class LoadingDialog:
    """加载中对话框"""
    
    def __init__(self, parent, tool_name):
        self.top = tk.Toplevel(parent)
        self.top.title("启动中")
        self.top.geometry("280x100")
        self.top.resizable(False, False)
        self.top.transient(parent)
        self.top.grab_set()
        
        # 居中显示
        self.top.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 280) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 100) // 2
        self.top.geometry(f"+{x}+{y}")
        
        # 内容
        frame = ttk.Frame(self.top, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text=f"正在启动 {tool_name}...", font=('Microsoft YaHei UI', 10)).pack(pady=(0, 10))
        
        self.progress = ttk.Progressbar(frame, mode='indeterminate', length=220)
        self.progress.pack()
        self.progress.start(15)
        
        ttk.Label(frame, text="请稍候", font=('Microsoft YaHei UI', 8), foreground='gray').pack(pady=(5, 0))
    
    def close(self):
        self.progress.stop()
        self.top.destroy()


def run_tool(script_path: str, cwd: str, parent_window=None, tool_name=""):
    """在子进程中启动指定脚本；cwd 为 config_tools 根目录。"""
    
    def _launch():
        # 显示加载对话框
        loading = None
        if parent_window:
            loading = LoadingDialog(parent_window, tool_name)
        
        try:
            flags = 0
            if sys.platform == "win32":
                flags = 0x08000000  # CREATE_NO_WINDOW，避免子进程再弹一个控制台
            subprocess.Popen(
                [sys.executable, script_path],
                cwd=cwd,
                creationflags=flags,
            )
            # 延迟关闭加载框，给进程启动一点时间
            if loading:
                parent_window.after(1500, loading.close)
        except Exception as e:
            if loading:
                loading.close()
            from tkinter import messagebox
            messagebox.showerror("启动失败", str(e))
    
    # 使用 after 避免阻塞 UI
    if parent_window:
        parent_window.after(10, _launch)
    else:
        _launch()


def main():
    root = tk.Tk()
    root.title("标定工具")
    root.geometry("420x380")
    root.resizable(True, True)

    main_frame = ttk.Frame(root, padding=24)
    main_frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(main_frame, text="标定工具", font=("Microsoft YaHei UI", 16, "bold")).pack(pady=(0, 20))

    for name, subdir, script in TOOLS:
        script_path = os.path.join(config_tools_dir, subdir, script)
        if not os.path.isfile(script_path):
            btn = ttk.Button(
                main_frame,
                text=f"{name}\n(未找到入口)",
                state=tk.DISABLED,
                width=28,
            )
        else:
            btn = ttk.Button(
                main_frame,
                text=name,
                width=28,
                command=(lambda p=script_path, c=config_tools_dir, n=name: run_tool(p, c, root, n)),
            )
        btn.pack(pady=6, ipady=8)

    ttk.Label(main_frame, text="关闭子工具窗口即返回本界面", font=("Microsoft YaHei UI", 8)).pack(pady=(16, 0))

    root.mainloop()


if __name__ == "__main__":
    main()
