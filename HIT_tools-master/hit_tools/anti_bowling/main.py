#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2D 激光叠偏检测可视化（GUI）。"""
from __future__ import annotations

import os
import re
import sys
import queue
import threading

os.environ.setdefault("MPLBACKEND", "Agg")

config_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if config_tools_dir not in sys.path:
    sys.path.insert(0, config_tools_dir)

_anti_dir = os.path.dirname(os.path.abspath(__file__))
if _anti_dir not in sys.path:
    sys.path.insert(0, _anti_dir)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from PIL import Image, ImageTk
from PIL.Image import Resampling

from common.theme import BG_PANEL, FG_LIGHT, ACCENT, get_tk_canvas_bg, get_tk_placeholder_fg

import data_vision_fps

# 现场方位：40 左、45 左上、41 左下、44 右上、42 右下、43 右（与六路 ID 对应）
SLOT_META: list[tuple[int, str, str]] = [
    (40, "左", "L6"),
    (45, "左上", "L11"),
    (41, "左下", "L7"),
    (44, "右上", "L10"),
    (42, "右下", "L8"),
    (43, "右", "L9"),
]

def _laser_id_from_name(filename: str) -> int | None:
    m = re.search(r"laser_(\d+)", filename, re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _parse_distance_txt(output_root: str) -> dict[int, float]:
    base = os.path.basename(os.path.normpath(output_root))
    txt_path = os.path.join(output_root, f"{base}.txt")
    if not os.path.isfile(txt_path):
        return {}
    try:
        with open(txt_path, encoding="utf-8") as f:
            line = f.readline().strip()
        parts = line.split()
        vals = [float(x) for x in parts[:6]]
        ids = [40, 41, 42, 43, 44, 45]
        return {ids[i]: vals[i] for i in range(min(len(vals), 6))}
    except Exception:
        return {}


class _QueueWriter:
    def __init__(self, q: queue.Queue):
        self._q = q

    def write(self, s: str) -> int:
        if s:
            self._q.put(s)
        return len(s)

    def flush(self) -> None:
        pass



class AntiBowlingLaserToolApp:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("2D激光叠偏检测可视化")
        self.root.minsize(900, 600)
        try:
            self.root.state("zoomed")          # Windows 最大化
        except tk.TclError:
            self.root.attributes("-zoomed", True)  # Linux 最大化

        self._setup_styles()

        self._log_queue: queue.Queue[str] = queue.Queue()
        self._thumb_refs: list[ImageTk.PhotoImage] = []
        self._worker: threading.Thread | None = None
        self._busy = False
        self._last_results: list[dict] | None = None
        self._zoom_photos: list[ImageTk.PhotoImage] = []
        self._config = None  # 当前加载的 AntiBowlingConfig 实例

        main_frame = ttk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        paned = ttk.Panedwindow(main_frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        left = ttk.Frame(paned)
        paned.add(left, weight=6)
        right = ttk.Frame(paned)
        paned.add(right, weight=1)

        self._build_left_column(left)
        self._build_log_column(right)

        self.root.after(200, lambda: self._init_sash(paned))

        self.var_preview_kind.trace_add("write", lambda *_: self._reload_preview_images())
        self._poll_log()

        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)

    # ── 机台配置 ──────────────────────────────────────────────────────────────

    def _scan_machine_configs(self) -> list[str]:
        """扫描 configs/ 目录，返回可用机台号列表（数字优先，字母序次之）。"""
        cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
        machines: list[str] = []
        if os.path.isdir(cfg_dir):
            for fn in sorted(os.listdir(cfg_dir)):
                if fn.endswith(".py") and fn not in ("__init__.py", "template.py"):
                    machines.append(os.path.splitext(fn)[0])
        return machines

    def _on_machine_changed(self) -> None:
        name = self.var_machine.get().strip()
        if not name:
            self._config = None
            return
        cfg_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "configs", f"{name}.py"
        )
        try:
            from config_base import load_from_file
            self._config = load_from_file(cfg_path)
            if self._config is not None:
                self._log_queue.put(f"[配置] 已加载机台 {name} 配置。\n")
            else:
                self._log_queue.put(f"[配置] 机台 {name} 格式无法识别，将使用默认参数。\n")
        except Exception as exc:
            self._config = None
            self._log_queue.put(f"[配置] 加载机台 {name} 失败：{exc}\n")

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TButton", padding=3)
        style.configure("TLabel", padding=1)
        style.configure("TLabelframe.Label", font=("Arial", 9, "bold"))

    def _init_sash(self, paned: ttk.Panedwindow) -> None:
        try:
            w = paned.winfo_width()
            if w > 100:
                paned.sashpos(0, int(w * 0.84))
        except Exception:
            pass

    def _build_left_column(self, parent: ttk.Frame) -> None:
        param = ttk.LabelFrame(parent, text="参数", padding=5)
        param.pack(fill=tk.X, pady=(0, 3))

        row1 = ttk.Frame(param)
        row1.pack(fill=tk.X, pady=1)
        ttk.Label(row1, text="输入数据：", width=14).pack(side=tk.LEFT)
        self.var_input = tk.StringVar()
        ttk.Entry(row1, textvariable=self.var_input, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        mb_in = ttk.Menubutton(row1, text="浏览…", width=8, direction="below")
        mb_in.pack(side=tk.LEFT)
        _m_in = tk.Menu(mb_in, tearoff=0)
        _m_in.add_command(label="选择文件夹…", command=self._pick_input_folder)
        _m_in.add_command(label="选择 .npy 文件…（最多 6 个）", command=self._pick_input_files)
        mb_in["menu"] = _m_in

        row2 = ttk.Frame(param)
        row2.pack(fill=tk.X, pady=1)
        ttk.Label(row2, text="保存到（可选）：", width=14).pack(side=tk.LEFT)
        self.var_output = tk.StringVar()
        ttk.Entry(row2, textvariable=self.var_output, width=48).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(row2, text="浏览…", command=self._pick_output).pack(side=tk.LEFT)

        row3 = ttk.Frame(param)
        row3.pack(fill=tk.X, pady=(3, 1))
        ttk.Label(row3, text="集装箱高度(m)：", width=14).pack(side=tk.LEFT)
        self.var_height = tk.StringVar(value="2.9")
        ttk.Combobox(row3, textvariable=self.var_height, values=("2.9", "2.6"), width=8, state="readonly").pack(
            side=tk.LEFT
        )
        ttk.Label(row3, text="文件名匹配：", width=10).pack(side=tk.LEFT, padx=(12, 0))
        self.var_pattern = tk.StringVar(value="laser_*.npy")
        ttk.Combobox(row3, textvariable=self.var_pattern, values=("laser_*.npy", "*.npy"), width=14).pack(side=tk.LEFT)
        self.var_summary = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text="生成汇总大图与距离 txt", variable=self.var_summary).pack(side=tk.LEFT, padx=(16, 0))

        row4 = ttk.Frame(param)
        row4.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(row4, text="机台：", width=14).pack(side=tk.LEFT)
        self.var_machine = tk.StringVar(value="")
        self._machine_cb = ttk.Combobox(
            row4, textvariable=self.var_machine,
            values=self._scan_machine_configs(), width=8, state="readonly",
        )
        self._machine_cb.pack(side=tk.LEFT)
        self.var_machine.trace_add("write", lambda *_: self._on_machine_changed())
        ttk.Label(row4, text="预览图像：", width=10).pack(side=tk.LEFT, padx=(12, 0))
        self.var_preview_kind = tk.StringVar(value="检测结果")
        ttk.Combobox(
            row4, textvariable=self.var_preview_kind,
            values=("检测结果", "全点云", "ROI点云"), width=8, state="readonly",
        ).pack(side=tk.LEFT)

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill=tk.X, pady=(0, 3))
        self.btn_run = ttk.Button(btn_row, text="开始处理", command=self._run)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 4))
        self.btn_save = ttk.Button(btn_row, text="保存结果到文件夹…", command=self._save_to_disk, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btn_row, text="刷新预览", command=self._refresh_preview_only).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btn_row, text="打开保存目录", command=self._open_save_dir).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btn_row, text="清空日志", command=self._clear_log).pack(side=tk.LEFT)

        self._preview_outer = ttk.LabelFrame(parent, text="六路预览", padding=2)
        self._preview_outer.pack(fill=tk.BOTH, expand=True)

        grid = ttk.Frame(self._preview_outer)
        grid.pack(fill=tk.BOTH, expand=True)
        for col in range(4):
            grid.columnconfigure(col, weight=1, uniform="pv")
        # 只保留 2 行，去掉原来的上下空白行，card 高度从 1/3 提升到 1/2 总高
        grid.rowconfigure(0, weight=1)
        grid.rowconfigure(1, weight=1)

        self._cells_by_id = {}

        def _make_cell(parent_w: tk.Widget, lid: int, pos_name: str, l_name: str) -> dict:
            cell = ttk.LabelFrame(parent_w, padding=(2, 1))
            ttk.Label(cell, text=f"{pos_name} · ID{lid} · {l_name}", font=("Arial", 8, "bold")).pack(anchor=tk.W)
            dist_lbl = ttk.Label(cell, text="距离: —", font=("Consolas", 8))
            dist_lbl.pack(anchor=tk.W)
            # wrapper 填满 card 剩余空间；canvas 在其中保持 1:1 正方形并居中
            thumb_wrap = ttk.Frame(cell)
            thumb_wrap.pack(fill=tk.BOTH, expand=True)
            thumb = tk.Canvas(
                thumb_wrap,
                bg=get_tk_canvas_bg(),
                highlightthickness=1,
                highlightbackground="#7f8c8d",
                cursor="hand2",
            )
            thumb.place(x=0, y=0, width=10, height=10)  # 初始占位，由 Configure 更新
            thumb.bind("<Button-1>", lambda e, i=lid: self._open_zoom(i))
            cell.bind("<Button-1>", lambda e, i=lid: self._open_zoom(i))
            cdict: dict = {
                "frame": cell,
                "canvas": thumb,
                "dist_lbl": dist_lbl,
                "img_path": None,
                "last_pil": None,
                "_resize_job": None,
            }

            def _on_wrap_resize(
                event: tk.Event, c: tk.Canvas = thumb, _cd: dict = cdict
            ) -> None:
                ww, wh = event.width, event.height
                if ww < 4 or wh < 4:
                    return
                sq = min(ww, wh)
                c.place(x=(ww - sq) // 2, y=(wh - sq) // 2, width=sq, height=sq)

            thumb_wrap.bind("<Configure>", _on_wrap_resize)
            thumb.bind("<Configure>", lambda e, c=thumb, cd=cdict: self._canvas_on_resize(c, cd))
            return cdict

        meta_by_id = {lid: (pn, ln) for lid, pn, ln in SLOT_META}
        g = {"padx": 2, "pady": 2}

        # 左右路 wrapper 跨全部 2 行，card 用 place 垂直居中占 50%
        wrap_L = ttk.Frame(grid)
        wrap_L.grid(row=0, column=0, rowspan=2, sticky=tk.NSEW, padx=2, pady=2)
        self._cells_by_id[40] = _make_cell(wrap_L, 40, *meta_by_id[40])
        self._cells_by_id[40]["frame"].place(relx=0, rely=0.25, relwidth=1.0, relheight=0.5)

        self._cells_by_id[45] = _make_cell(grid, 45, *meta_by_id[45])
        self._cells_by_id[45]["frame"].grid(row=0, column=1, sticky=tk.NSEW, **g)
        self._cells_by_id[41] = _make_cell(grid, 41, *meta_by_id[41])
        self._cells_by_id[41]["frame"].grid(row=1, column=1, sticky=tk.NSEW, **g)

        self._cells_by_id[44] = _make_cell(grid, 44, *meta_by_id[44])
        self._cells_by_id[44]["frame"].grid(row=0, column=2, sticky=tk.NSEW, **g)
        self._cells_by_id[42] = _make_cell(grid, 42, *meta_by_id[42])
        self._cells_by_id[42]["frame"].grid(row=1, column=2, sticky=tk.NSEW, **g)

        wrap_R = ttk.Frame(grid)
        wrap_R.grid(row=0, column=3, rowspan=2, sticky=tk.NSEW, padx=2, pady=2)
        self._cells_by_id[43] = _make_cell(wrap_R, 43, *meta_by_id[43])
        self._cells_by_id[43]["frame"].place(relx=0, rely=0.25, relwidth=1.0, relheight=0.5)

    def _slot_label(self, lid: int) -> str:
        for i, p, ln in SLOT_META:
            if i == lid:
                return f"{p} · ID {lid} · {ln}"
        return f"ID {lid}"

    def _open_zoom(self, lid: int) -> None:
        cell = self._cells_by_id.get(lid)
        if not cell:
            return
        pil = cell.get("last_pil")
        path = cell.get("img_path")
        if pil is None:
            if path and os.path.isfile(path):
                try:
                    pil = Image.open(path).convert("RGB")
                except Exception:
                    pil = None
        if pil is None:
            messagebox.showinfo("提示", "当前没有可放大的图像，请先完成处理。")
            return

        top = tk.Toplevel(self.root)
        top.title(f"放大 · {self._slot_label(lid)}")
        top.minsize(640, 480)

        outer = ttk.Frame(top, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)
        ttk.Label(outer, text=self._slot_label(lid), font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=(0, 8))

        img_fr = ttk.Frame(outer)
        img_fr.pack(fill=tk.BOTH, expand=True)

        try:
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            max_w, max_h = int(sw * 0.88), int(sh * 0.78)
            w, h = pil.size
            scale = min(max_w / w, max_h / h, 1.0)
            if scale < 1.0:
                pil = pil.resize((int(w * scale), int(h * scale)), Resampling.LANCZOS)
            nw, nh = pil.size
            photo = ImageTk.PhotoImage(pil, master=top)
            self._zoom_photos.append(photo)
            lbl = ttk.Label(img_fr, image=photo)
            lbl.image = photo  # type: ignore[attr-defined]
            lbl.pack(expand=True)
            tw = min(nw + 48, int(sw * 0.92))
            th = min(nh + 140, int(sh * 0.92))
            top.geometry(f"{tw}x{th}")
        except Exception as e:
            ttk.Label(img_fr, text=f"无法打开图像:\n{e}").pack(expand=True)

    def _build_log_column(self, parent: ttk.Frame) -> None:
        log_frame = ttk.LabelFrame(parent, text="运行日志", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.txt_log = scrolledtext.ScrolledText(
            log_frame,
            width=22,
            font=("Consolas", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
            bg=BG_PANEL,
            fg=FG_LIGHT,
            insertbackground=FG_LIGHT,
            selectbackground=ACCENT,
            relief=tk.FLAT,
            borderwidth=0,
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _append_log(self, s: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, s)
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _poll_log(self) -> None:
        try:
            while True:
                chunk = self._log_queue.get_nowait()
                self._append_log(chunk)
        except queue.Empty:
            pass
        self.root.after(120, self._poll_log)

    def _pick_input_folder(self) -> None:
        d = filedialog.askdirectory(title="选择包含 .npy 的文件夹")
        if d:
            self.var_input.set(os.path.normpath(d))

    def _pick_input_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="选择 .npy 文件（最多 6 个，Ctrl/Shift 多选）",
            filetypes=(("NumPy", "*.npy"), ("所有文件", "*.*")),
        )
        if not paths:
            return
        if len(paths) > 6:
            messagebox.showwarning("文件过多", f"最多选择 6 个文件，已自动截取前 6 个。")
            paths = paths[:6]
        self.var_input.set(";".join(os.path.normpath(p) for p in paths))

    def _pick_output(self) -> None:
        d = filedialog.askdirectory(title="选择保存结果的文件夹（可选，也可在保存时再选）")
        if d:
            self.var_output.set(d)

    def _open_save_dir(self) -> None:
        out = self.var_output.get().strip()
        if not out or not os.path.isdir(out):
            messagebox.showinfo(
                "提示",
                "尚未保存到本地，或「保存到」路径无效。\n请先点「保存结果到文件夹…」并选择目录。",
            )
            return
        path = os.path.normpath(out)
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')

    def _run(self) -> None:
        if self._busy:
            messagebox.showinfo("提示", "正在处理中，请稍候。")
            return
        inp = self.var_input.get().strip()
        if not inp:
            messagebox.showerror("错误", "请选择输入文件夹或单个 .npy 文件。")
            return
        only_filenames: list[str] | None = None
        input_folder: str = ""
        if ";" in inp:
            # 多文件模式（分号分隔绝对路径）
            raw_paths = [p.strip() for p in inp.split(";") if p.strip()]
            valid = [p for p in raw_paths if os.path.isfile(p) and p.lower().endswith(".npy")]
            if not valid:
                messagebox.showerror("错误", "未找到有效的 .npy 文件路径。")
                return
            dirs = {os.path.dirname(os.path.abspath(p)) for p in valid}
            if len(dirs) > 1:
                messagebox.showerror("错误", "所有 .npy 文件必须在同一目录中。")
                return
            input_folder = dirs.pop()
            only_filenames = [os.path.basename(p) for p in valid]
        elif os.path.isfile(inp):
            if not inp.lower().endswith(".npy"):
                messagebox.showerror("错误", "请选择 .npy 文件。")
                return
            input_folder = os.path.dirname(inp) or "."
            only_filenames = [os.path.basename(inp)]
        elif os.path.isdir(inp):
            input_folder = inp
        else:
            messagebox.showerror("错误", "路径不存在。")
            return
        try:
            h = float(self.var_height.get().strip())
        except ValueError:
            messagebox.showerror("错误", "集装箱高度必须为数字（2.9 或 2.6）。")
            return
        if h not in (2.9, 2.6):
            messagebox.showwarning("提示", "高度通常为 2.9 或 2.6，将按您输入的值继续。")

        pattern = self.var_pattern.get().strip() or "*.npy"

        self._busy = True
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_save.configure(state=tk.DISABLED)
        self._append_log(
            f"\n—— 开始处理（仅内存预览，未写入磁盘） ——\n输入: {inp}\n"
            f"实际目录: {input_folder}\n高度: {h} m, 匹配: {pattern}"
            f"{'' if only_filenames is None else f', 仅文件: {only_filenames}'}\n"
        )

        def _work() -> None:
            old_out, old_err = sys.stdout, sys.stderr
            qw, qe = _QueueWriter(self._log_queue), _QueueWriter(self._log_queue)
            sys.stdout, sys.stderr = qw, qe
            results: list[dict] = []
            try:
                results = data_vision_fps.batch_process_folder(
                    input_folder=input_folder,
                    output_root=None,
                    container_height=h,
                    frame=1,
                    create_summary=False,
                    file_pattern=pattern,
                    write_to_disk=False,
                    only_filenames=only_filenames,
                    config=self._config,
                )
                self._log_queue.put("\n—— 处理完成 —— 可点「保存结果到文件夹…」导出到磁盘。\n")
            except Exception as e:
                self._log_queue.put(f"\n*** 错误: {e}\n")
            finally:
                sys.stdout, sys.stderr = old_out, old_err
                self.root.after(0, lambda r=results: self._run_done(r))

        self._worker = threading.Thread(target=_work, daemon=True)
        self._worker.start()

    def _run_done(self, results: list[dict]) -> None:
        self._busy = False
        self.btn_run.configure(state=tk.NORMAL)
        self._last_results = results
        if results:
            self.btn_save.configure(state=tk.NORMAL)
        else:
            self.btn_save.configure(state=tk.DISABLED)
        self._apply_results_to_preview(results)

    def _save_to_disk(self) -> None:
        if not self._last_results:
            messagebox.showwarning("无数据", "请先执行「开始处理」。")
            return
        dest = self.var_output.get().strip()
        if not dest:
            dest = filedialog.askdirectory(title="选择要保存到的文件夹")
            if not dest:
                return
            self.var_output.set(dest)
        elif os.path.isdir(dest) and os.listdir(dest):
            if not messagebox.askyesno(
                "确认保存", f"将结果写入:\n{dest}\n\n目标目录非空，同名文件将被覆盖。是否继续？"
            ):
                return

        try:
            data_vision_fps.export_results_to_folder(
                self._last_results, dest, create_summary=self.var_summary.get()
            )
        except Exception as e:
            messagebox.showerror("保存失败", str(e))
            return
        messagebox.showinfo("完成", f"已保存到:\n{dest}")
        self._append_log(f"\n—— 已保存到: {dest} ——\n")

    def _refresh_preview_only(self) -> None:
        if self._last_results and any(
            (r.get("pil_1") is not None or r.get("pil_2") is not None) for r in self._last_results
        ):
            self._apply_results_to_preview(self._last_results)
            self._append_log("\n—— 已刷新预览（当前内存结果） ——\n")
            return
        out = self.var_output.get().strip()
        if out and os.path.isdir(out):
            results = self._scan_output_for_preview(out)
            self._last_results = results
            self._apply_results_to_preview(results)
            self._append_log(f"\n—— 已刷新预览（磁盘）: {out} ——\n")
            return
        messagebox.showinfo("提示", "请先「开始处理」，或填写有效的「保存到」目录以从磁盘刷新。")

    def _scan_output_for_preview(self, output_root: str) -> list[dict]:
        dist_map = _parse_distance_txt(output_root)
        results: list[dict] = []
        for name in sorted(os.listdir(output_root)):
            sub = os.path.join(output_root, name)
            if not os.path.isdir(sub):
                continue
            lid = _laser_id_from_name(name)
            if lid is None:
                continue
            fn = name if name.endswith(".npy") else f"{name}.npy"
            dist = dist_map.get(lid)
            results.append({
                "filename": fn,
                "distance": dist,
                "output_dir": sub,
                "laser_id": lid,
                "pil_1": None,
                "pil_2": None,
            })
        return results

    def _apply_results_to_preview(self, results: list[dict]) -> None:
        self.root.update_idletasks()
        _FALLBACK_SLOTS = [40, 41, 42, 43, 44, 45]
        by_id: dict[int, dict] = {}
        # 第一遍：分配能识别 ID 的
        for r in results:
            lid = r.get("laser_id") or _laser_id_from_name(r.get("filename", ""))
            if lid is not None:
                by_id[lid] = r
        # 第二遍：无法识别 ID 的，按顺序从剩余槽位分配
        free_slots = [s for s in _FALLBACK_SLOTS if s not in by_id]
        for r in results:
            lid = r.get("laser_id") or _laser_id_from_name(r.get("filename", ""))
            if lid is None and free_slots:
                by_id[free_slots.pop(0)] = r

        for lid, cell in self._cells_by_id.items():
            canvas = cell["canvas"]
            dist_lbl = cell["dist_lbl"]
            r = by_id.get(lid)
            if r is None:
                dist_lbl.configure(text="距离: —（无此路数据）")
                self._draw_placeholder(canvas, "无对应 npy / 输出", cell)
                continue
            d = r.get("distance")
            if d is None:
                dist_lbl.configure(text="距离: —")
            elif d < 0:
                dist_lbl.configure(text="距离: 无效/遮挡")
            else:
                dist_lbl.configure(text=f"距离: {float(d):.4f} m")
            out_dir = r.get("output_dir") or ""
            kind = self.var_preview_kind.get().strip() or "检测结果"
            # "检测结果" → pil_2 / detect_result.png；
            # "全点云" → pil_1 / all_points.png；
            # "ROI点云" → pil_3 / roi_points.png
            if kind == "检测结果":
                pil_key = "pil_2"
                img_name = data_vision_fps.IMG_DETECT_RESULT
            elif kind == "ROI点云":
                pil_key = "pil_3"
                img_name = data_vision_fps.IMG_ROI_POINTS
            else:
                pil_key = "pil_1"
                img_name = data_vision_fps.IMG_ALL_POINTS
            pil_img = r.get(pil_key)
            if pil_img is not None:
                self._set_canvas_image_pil(canvas, pil_img, cell)
            else:
                img_path = os.path.join(out_dir, img_name) if out_dir else ""
                if img_path and os.path.isfile(img_path):
                    self._set_canvas_image(canvas, img_path, cell)
                else:
                    dist_lbl.configure(text="距离: —（缺少图像）")
                    self._draw_placeholder(canvas, f"未找到 {img_name}", cell)

    def _reload_preview_images(self) -> None:
        if self._last_results:
            self._apply_results_to_preview(self._last_results)

    def _canvas_on_resize(self, canvas: tk.Canvas, cell: dict) -> None:
        """防抖：60ms 内多次 Configure 只触发一次重绘。"""
        job = cell.get("_resize_job")
        if job is not None:
            self.root.after_cancel(job)
        cell["_resize_job"] = self.root.after(60, lambda: self._canvas_do_resize(canvas, cell))

    def _canvas_do_resize(self, canvas: tk.Canvas, cell: dict) -> None:
        cell["_resize_job"] = None
        pil = cell.get("last_pil")
        if pil is not None:
            self._set_canvas_image_pil(canvas, pil, cell)
        else:
            cw = canvas.winfo_width()
            ch = canvas.winfo_height()
            if cw > 2 and ch > 2:
                canvas.delete("all")
                canvas.create_text(
                    cw // 2, ch // 2, text="—",
                    fill=get_tk_placeholder_fg(), font=("Arial", 9),
                )

    def _draw_placeholder(self, canvas: tk.Canvas, text: str, cell: dict | None = None) -> None:
        if cell is not None:
            cell["img_path"] = None
            cell["last_pil"] = None
        canvas.delete("all")
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w < 4:
            w = 200
        if h < 4:
            h = 120
        canvas.create_text(w // 2, h // 2, text=text, fill=get_tk_placeholder_fg(), font=("Arial", 10))

    @staticmethod
    def _canvas_inner_px(canvas: tk.Canvas) -> tuple[int, int]:
        ww = canvas.winfo_width()
        hh = canvas.winfo_height()
        if ww > 4 and hh > 4:
            return ww, hh
        return 200, 120

    def _pil_cover(self, pil: Image.Image, cw: int, ch: int) -> Image.Image:
        """contain 模式：等比缩放完整放入 cw×ch 画布，多余部分填背景色。"""
        iw, ih = pil.size
        if iw <= 0 or ih <= 0 or cw <= 1 or ch <= 1:
            return pil
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = pil.resize((nw, nh), Resampling.LANCZOS)
        # 创建与 canvas 背景色一致的底板
        try:
            from PIL import ImageColor
            bg_hex = get_tk_canvas_bg()
            bg_rgb = ImageColor.getrgb(bg_hex)
        except Exception:
            bg_rgb = (30, 30, 30)
        canvas_img = Image.new("RGB", (cw, ch), bg_rgb)
        canvas_img.paste(resized, ((cw - nw) // 2, (ch - nh) // 2))
        return canvas_img

    def _set_canvas_image_pil(
        self,
        canvas: tk.Canvas,
        pil: Image.Image,
        cell: dict,
        *,
        from_disk_path: str | None = None,
    ) -> None:
        cell["last_pil"] = pil
        cell["img_path"] = from_disk_path if from_disk_path else None
        try:
            pil = pil.convert("RGB")
            cw, ch = self._canvas_inner_px(canvas)
            shown = self._pil_cover(pil, cw, ch)
            photo = ImageTk.PhotoImage(shown, master=self.root)
            self._thumb_refs.append(photo)
            canvas.delete("all")
            canvas.create_image(cw // 2, ch // 2, image=photo, anchor=tk.CENTER)
        except Exception as e:
            self._draw_placeholder(canvas, f"加载失败\n{e}", cell)

    def _set_canvas_image(self, canvas: tk.Canvas, path: str, cell: dict) -> None:
        ok = path if os.path.isfile(path) else None
        try:
            pil = Image.open(path).convert("RGB")
            self._set_canvas_image_pil(canvas, pil, cell, from_disk_path=ok)
        except Exception as e:
            self._draw_placeholder(canvas, f"加载失败\n{e}", cell)


def main() -> None:
    root = tk.Tk()
    AntiBowlingLaserToolApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
