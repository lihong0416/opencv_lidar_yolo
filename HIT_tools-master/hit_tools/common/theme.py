"""
标定工具统一主题
供主界面及各标定工具共用配色与样式
"""
# 统一配色（深蓝灰 + 蓝色强调）
BG_MAIN = '#2c3e50'       # 主背景
BG_PANEL = '#34495e'       # 面板背景
BG_CANVAS = '#2c3e50'      # 画布背景
BG_INPUT = '#ecf0f1'       # 输入区浅色
FG_LIGHT = '#ecf0f1'       # 浅色前景（用于深色背景）
FG_DARK = '#2c3e50'        # 深色前景（用于浅色背景）
ACCENT = '#3498db'         # 强调色（蓝）
ACCENT_HOVER = '#2980b9'   # 强调色悬停
SUCCESS = '#27ae60'
WARNING = '#f39c12'
ERROR = '#e74c3c'
BORDER = '#7f8c8d'


def apply_ttk_theme(root):
    """
    为 tkinter 根窗口应用统一 ttk 样式。
    在创建主窗口后、pack 子控件前调用。
    """
    try:
        style = __import__('tkinter', fromlist=['ttk']).ttk.Style(root)
    except Exception:
        return
    try:
        style.theme_use('clam')
    except Exception:
        pass
    # 背景
    root.configure(bg=BG_MAIN)
    # TFrame
    style.configure('TFrame', background=BG_MAIN)
    # TLabel
    style.configure('TLabel', background=BG_MAIN, foreground=FG_LIGHT, font=('Microsoft YaHei UI', 9))
    # TButton
    style.configure(
        'TButton',
        background=ACCENT,
        foreground='white',
        font=('Microsoft YaHei UI', 9),
        padding=(8, 4),
    )
    style.map('TButton', background=[('active', ACCENT_HOVER), ('pressed', ACCENT_HOVER)])
    # TEntry / 输入框（浅色）
    style.configure('TEntry', fieldbackground=BG_INPUT, foreground=FG_DARK)
    # TCombobox
    style.configure('TCombobox', fieldbackground=BG_INPUT, foreground=FG_DARK, background=BG_PANEL)
    # TNotebook
    style.configure('TNotebook', background=BG_MAIN)
    style.configure('TNotebook.Tab', background=BG_PANEL, foreground=FG_LIGHT, padding=(10, 6))
    style.map('TNotebook.Tab', background=[('selected', ACCENT)])
    # TLabelframe
    style.configure('TLabelframe', background=BG_MAIN, foreground=FG_LIGHT)
    style.configure('TLabelframe.Label', background=BG_MAIN, foreground=FG_LIGHT, font=('Microsoft YaHei UI', 9, 'bold'))


def get_tk_canvas_bg():
    """画布背景色（用于 Canvas(bg=...)）"""
    return BG_CANVAS


def get_tk_placeholder_fg():
    """占位符文字颜色"""
    return '#95a5a6'


def get_tk_accent_fg():
    """强调色（坐标等）"""
    return ACCENT


def get_tk_error_fg():
    """错误/坐标高亮色"""
    return ERROR


def get_pyqt5_stylesheet():
    """供 PyQt5 使用的统一样式表（大车防撞雷达标定工具等）"""
    return f"""
    QMainWindow, QWidget {{
        background-color: {BG_MAIN};
    }}
    QGroupBox {{
        font-weight: bold;
        border: 1px solid {BORDER};
        border-radius: 4px;
        margin-top: 8px;
        padding-top: 8px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: {FG_LIGHT};
    }}
    QPushButton {{
        background-color: {ACCENT};
        color: white;
        border: none;
        padding: 6px 12px;
        border-radius: 4px;
        font-weight: bold;
    }}
    QPushButton:hover {{
        background-color: {ACCENT_HOVER};
    }}
    QPushButton:pressed {{
        background-color: {ACCENT_HOVER};
    }}
    QPushButton:disabled {{
        background-color: {BORDER};
        color: #bdc3c7;
    }}
    QLabel {{
        color: {FG_LIGHT};
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit, QComboBox {{
        background-color: {BG_INPUT};
        color: {FG_DARK};
        border: 1px solid {BORDER};
        border-radius: 4px;
        padding: 4px;
    }}
    QTabWidget::pane {{
        border: 1px solid {BORDER};
        background-color: {BG_PANEL};
    }}
    QTabBar::tab {{
        background-color: {BG_PANEL};
        color: {FG_LIGHT};
        padding: 8px 16px;
        margin-right: 2px;
    }}
    QTabBar::tab:selected {{
        background-color: {ACCENT};
    }}
    QProgressBar {{
        border: 1px solid {BORDER};
        border-radius: 4px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {ACCENT};
        border-radius: 3px;
    }}
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    """
