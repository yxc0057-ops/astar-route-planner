"""Interactive offline traffic-risk and dynamic A* demo."""

from __future__ import annotations

import json
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from traffic_core import (
    STATE_ORDER,
    TRAFFIC_STATES,
    WEATHER_ORDER,
    WEATHER_STATES,
    MapData,
    NoRouteError,
    Scenario,
    astar,
    route_diff,
)
from search_lab import (
    ALT_HEURISTIC,
    BASE_HEURISTIC,
    SearchReplay,
    astar_trace,
    get_landmark_index,
    normalize_heuristic,
    search as search_lab,
)
from map_landmarks import MapLandmark, get_map_landmarks


HERE = Path(__file__).resolve().parent
MAP_DIR = HERE / "maps"
MANIFEST_PATH = MAP_DIR / "manifest.json"

BG = "#f3f0e9"
PANEL = "#17242d"
PANEL_SOFT = "#22333f"
TEXT = "#14212b"
MUTED = "#66757d"
MAP_BG = "#f7f5ef"
ACCENT = "#1769d2"
ACCENT_DARK = "#0f55ae"
DANGER = "#c93645"
SUCCESS = "#197852"

# Search-state palette deliberately stays cool and distinct from the warm
# green/amber/orange/red traffic-risk palette.
SEARCH_CHECKED = "#8ca0ae"
SEARCH_CHECKED_CURRENT = "#55798f"
SEARCH_TREE = "#0a9b9e"
SEARCH_BRANCH = "#00b7c5"
SEARCH_OPEN = "#00a3e0"
SEARCH_CLOSED = "#6266a8"
SEARCH_CURRENT = "#e83e8c"
SEARCH_FINAL = "#1264cf"

OPEN_TABLE_LIMIT = 10
CLOSED_TABLE_LIMIT = 8
SEARCH_EDGE_CHUNKS = 32
SEARCH_LINE_CACHE_MAX_DELTA = 1200
PLAYBACK_SPEEDS = {
    "0.5×": 1000,
    "1×": 500,
    "2×": 240,
    "4×": 110,
    "8×": 45,
}
SEARCH_LEGEND_ITEMS = (
    (SEARCH_CHECKED, "line", "已查边"),
    (SEARCH_TREE, "line", "搜索树"),
    (SEARCH_OPEN, "dot", "Open"),
    (SEARCH_CLOSED, "dot", "Closed"),
    (SEARCH_CURRENT, "ring", "当前"),
    (SEARCH_FINAL, "thick", "最优路径"),
)

HIGHWAY_DISPLAY = {
    "motorway": ("#d4825a", 1.25, 5),
    "trunk": ("#d4825a", 1.15, 5),
    "motorway_link": ("#d8a07f", 0.75, 4),
    "trunk_link": ("#d8a07f", 0.75, 4),
    "primary": ("#dca64e", 0.95, 4),
    "primary_link": ("#d9b577", 0.62, 3),
    "secondary": ("#d4ba75", 0.72, 3),
    "secondary_link": ("#cdbd94", 0.48, 2),
    "tertiary": ("#c4bfa5", 0.50, 2),
    "tertiary_link": ("#c9c6b5", 0.36, 2),
    "unclassified": ("#c9cbc6", 0.32, 1),
    "residential": ("#cfd2cf", 0.30, 1),
    "service": ("#d8dad7", 0.24, 0),
}


def make_button(parent, text, command, *, dark=False, accent=False, width=None):
    if accent:
        bg, fg, active = ACCENT, "#ffffff", ACCENT_DARK
    elif dark:
        bg, fg, active = PANEL_SOFT, "#ecf1f3", "#304654"
    else:
        bg, fg, active = "#e5e8e4", TEXT, "#d5dcd8"
    button = tk.Button(
        parent,
        text=text,
        command=command,
        relief="flat",
        borderwidth=0,
        highlightthickness=0,
        padx=10,
        pady=7,
        bg=bg,
        fg=fg,
        activebackground=active,
        activeforeground=fg,
        cursor="hand2",
        font=("Microsoft YaHei UI", 9, "bold" if accent else "normal"),
        width=width,
    )
    return button


class MultiMapDemo:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("路况与路径规划演示")
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        window_width = min(1540, max(1180, screen_width - 40))
        window_height = min(940, max(720, screen_height - 80))
        window_x = max(0, (screen_width - window_width) // 2)
        window_y = max(0, (screen_height - window_height) // 2 - 12)
        root.geometry(f"{window_width}x{window_height}+{window_x}+{window_y}")
        root.minsize(min(1180, window_width), min(720, window_height))
        root.configure(bg=BG)
        self.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.map_ids = list(self.manifest)
        self.data: MapData | None = None
        self.session: Scenario | None = None
        self.overlay_artists: list = []
        self.search_artists: list = []
        self._search_layers: dict[str, object] | None = None
        self._search_bg_cache = None
        self._search_bg_key = None
        self._search_blit_ok = True
        self._lines_cache_frame = None
        self._lines_cache_key = None
        self._lines_cached_checked: set[int] = set()
        self._lines_cached_tree: set[int] = set()
        self.selected_group: int | None = None
        self.pending_region_corner: tuple[float, float] | None = None
        self.pan_origin: tuple[float, float] | None = None
        self.pan_pixel: tuple[float, float] | None = None
        self.pan_moved = False
        self.tool_buttons: dict[str, tk.Button] = {}
        self.demo_replay: SearchReplay | None = None
        self.demo_result: dict | None = None
        self.demo_stats: dict[str, dict] = {}
        self.demo_landmarks: tuple[int, ...] = ()
        self.demo_landmark_build_ms: float | None = None
        self.landmarks: list[MapLandmark] = []
        self.heuristic_buttons: dict[str, tk.Button] = {}
        self.weather_buttons: dict[str, tk.Radiobutton] = {}
        self._play_after_id: str | None = None
        self._playing = False
        self._play_generation = 0
        self._slider_after_id: str | None = None
        self._slider_pending_step: int | None = None
        self._slider_dragging = False
        self._slider_left = 6.0
        self._slider_right = 180.0
        self._slider_throttle_ms = 30

        self.map_var = tk.StringVar()
        self.state_var = tk.StringVar(value="congested")
        self.weather_var = tk.StringVar(value="clear")
        self.weather_badge_var = tk.StringVar(value="天气 · 晴")
        self.interaction_var = tk.StringVar(value="pan")
        self.heuristic_var = tk.StringVar(value=BASE_HEURISTIC)
        self.speed_var = tk.StringVar(value="1×")
        self.status_var = tk.StringVar(value="")
        self.source_var = tk.StringVar(value="尚未选择")
        self.target_var = tk.StringVar(value="尚未选择")
        self.map_info_var = tk.StringVar()
        self.tool_hint_var = tk.StringVar(value="右键拖动 · 滚轮缩放")
        self.right_title_var = tk.StringVar()
        self.step_var = tk.StringVar(value="步骤 — / —")
        self.open_count_var = tk.StringVar(value="Open 前沿 · 0")
        self.closed_count_var = tk.StringVar(value="Closed · 已扩展 0")
        self.record_title_var = tk.StringVar(value="尚未开始演示")
        self.record_detail_var = tk.StringVar(value="g —   h —   f —   parent —")
        self.edge_log_var = tk.StringVar(value="出边检查 —")
        self.stale_var = tk.StringVar(value="跳过旧项 0")
        self.base_stat_var = tk.StringVar(value="基础启发   扩展 — · 时间 —")
        self.alt_stat_var = tk.StringVar(value="ALT 启发   扩展 — · 时间 —")
        self.landmark_var = tk.StringVar(value="")
        self.status_label: tk.Label | None = None

        self.build_layout()
        self.load_map(self.map_ids[0], autoroute=True)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------ layout
    def build_layout(self) -> None:
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(shell, bg=PANEL, width=374)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        body = tk.Frame(shell, bg=BG)
        body.pack(side="left", fill="both", expand=True)

        header = tk.Frame(body, bg="#ffffff", height=56)
        header.pack(fill="x")
        header.pack_propagate(False)
        self.right_title_var.set("")
        tk.Label(
            header,
            textvariable=self.right_title_var,
            bg="#ffffff",
            fg=TEXT,
            font=("Microsoft YaHei UI", 13, "bold"),
        ).pack(side="left", padx=18, pady=14)
        tk.Label(
            header,
            textvariable=self.tool_hint_var,
            bg="#ffffff",
            fg=MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right", padx=18)
        tk.Label(
            header,
            textvariable=self.weather_badge_var,
            bg="#ffffff",
            fg="#3f6f88",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right", padx=(0, 12))

        map_frame = tk.Frame(body, bg=MAP_BG)
        self.figure = Figure(figsize=(11, 8), dpi=100, facecolor=MAP_BG)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=map_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)

        self.build_demo_panel(body)
        map_frame.pack(side="left", fill="both", expand=True)
        self.build_sidebar(sidebar)

    def build_demo_panel(self, body: tk.Frame) -> None:
        panel = tk.Frame(
            body,
            bg="#ffffff",
            width=420,
            highlightbackground="#d8e0e4",
            highlightthickness=1,
        )
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        self.demo_panel = panel

        inner = tk.Frame(panel, bg="#ffffff", padx=12, pady=9)
        inner.pack(fill="both", expand=True)
        inner.grid_columnconfigure(0, weight=1)
        inner.grid_rowconfigure(7, weight=3, minsize=64)
        inner.grid_rowconfigure(9, weight=2, minsize=48)

        # Title and heuristic switch
        header = tk.Frame(inner, bg="#ffffff")
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(
            header,
            text="A* 搜索演示",
            bg="#ffffff",
            fg=TEXT,
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left")
        toggle = tk.Frame(header, bg="#e6ebee", padx=2, pady=2)
        toggle.pack(side="right")
        for key, label in ((BASE_HEURISTIC, "基础启发"), (ALT_HEURISTIC, "ALT 启发")):
            button = tk.Button(
                toggle,
                text=label,
                command=lambda mode=key: self.set_heuristic(mode),
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                padx=8,
                pady=4,
                font=("Microsoft YaHei UI", 8, "bold"),
                cursor="hand2",
            )
            button.pack(side="left", padx=(0, 2))
            self.heuristic_buttons[key] = button

        # Playback controls
        controls = tk.Frame(inner, bg="#ffffff")
        controls.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.prev_button = make_button(controls, "上一步", self.demo_prev, width=6)
        self.prev_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.next_button = make_button(controls, "下一步", self.demo_next, width=6)
        self.next_button.pack(side="left", fill="x", expand=True, padx=2)
        self.play_button = make_button(controls, "连续", self.demo_play, width=6)
        self.play_button.pack(side="left", fill="x", expand=True, padx=2)
        self.pause_button = make_button(controls, "暂停", self.demo_pause, width=6)
        self.pause_button.pack(side="left", fill="x", expand=True, padx=(2, 0))

        speed_row = tk.Frame(inner, bg="#ffffff")
        speed_row.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        tk.Label(
            speed_row,
            text="播放速度",
            bg="#ffffff",
            fg=MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side="left")
        self.speed_combo = ttk.Combobox(
            speed_row,
            textvariable=self.speed_var,
            values=tuple(PLAYBACK_SPEEDS),
            state="readonly",
            width=5,
            font=("Microsoft YaHei UI", 8),
        )
        self.speed_combo.pack(side="left", padx=(6, 8))
        self.speed_combo.bind("<<ComboboxSelected>>", self.on_speed_selected)
        self.step_slider = tk.Canvas(
            speed_row,
            height=20,
            width=120,
            bg="#ffffff",
            highlightthickness=0,
            cursor="hand2",
        )
        self.step_slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.step_slider.bind("<Button-1>", self._on_step_slider_press)
        self.step_slider.bind("<B1-Motion>", self._on_step_slider_drag)
        self.step_slider.bind("<ButtonRelease-1>", self._on_step_slider_release)
        self.step_slider.bind("<Configure>", lambda _event: self._draw_step_slider())
        tk.Label(
            speed_row,
            textvariable=self.step_var,
            bg="#ffffff",
            fg=TEXT,
            font=("Microsoft YaHei UI", 8),
        ).pack(side="right")

        self.run_demo_button = make_button(
            inner,
            "运行 A* 演示",
            self.run_demo,
            accent=True,
        )
        self.run_demo_button.grid(row=3, column=0, sticky="ew", pady=(7, 0))

        # Heuristic comparison
        stats_card = tk.Frame(inner, bg="#f2f6f8", padx=10, pady=6)
        stats_card.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        stats_head = tk.Frame(stats_card, bg="#f2f6f8")
        stats_head.pack(fill="x")
        tk.Label(
            stats_head,
            text="启发对比",
            bg="#f2f6f8",
            fg=MUTED,
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left")
        tk.Label(
            stats_head,
            textvariable=self.landmark_var,
            bg="#f2f6f8",
            fg=MUTED,
            font=("Microsoft YaHei UI", 7),
        ).pack(side="right")
        self.base_stat_label = tk.Label(
            stats_card,
            textvariable=self.base_stat_var,
            bg="#f2f6f8",
            fg=TEXT,
            anchor="w",
            font=("Microsoft YaHei UI", 8),
        )
        self.base_stat_label.pack(fill="x", pady=(3, 0))
        self.alt_stat_label = tk.Label(
            stats_card,
            textvariable=self.alt_stat_var,
            bg="#f2f6f8",
            fg=TEXT,
            anchor="w",
            font=("Microsoft YaHei UI", 8),
        )
        self.alt_stat_label.pack(fill="x", pady=(1, 0))

        # Current-node record
        record_card = tk.Frame(inner, bg="#f5f7f9", padx=10, pady=6)
        record_card.grid(row=5, column=0, sticky="ew", pady=(5, 0))
        tk.Label(
            record_card,
            textvariable=self.record_title_var,
            bg="#f5f7f9",
            fg=TEXT,
            anchor="w",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(fill="x")
        tk.Label(
            record_card,
            textvariable=self.record_detail_var,
            bg="#f5f7f9",
            fg="#30434f",
            anchor="w",
            font=("Microsoft YaHei UI", 8),
        ).pack(fill="x", pady=(1, 0))
        tk.Label(
            record_card,
            textvariable=self.edge_log_var,
            bg="#f5f7f9",
            fg=MUTED,
            anchor="w",
            justify="left",
            wraplength=372,
            font=("Microsoft YaHei UI", 7),
        ).pack(fill="x", pady=(1, 0))
        tk.Label(
            record_card,
            textvariable=self.stale_var,
            bg="#f5f7f9",
            fg="#9a6100",
            anchor="w",
            font=("Microsoft YaHei UI", 7),
        ).pack(fill="x", pady=(1, 0))

        # Compact treeview styling
        style = ttk.Style(self.root)
        style.configure(
            "Demo.Treeview",
            background="#ffffff",
            fieldbackground="#ffffff",
            foreground=TEXT,
            rowheight=20,
            borderwidth=0,
            font=("Microsoft YaHei UI", 8),
        )
        style.configure(
            "Demo.Treeview.Heading",
            background="#e9eef1",
            foreground="#31424d",
            relief="flat",
            padding=(2, 1),
            font=("Microsoft YaHei UI", 8, "bold"),
        )
        style.map(
            "Demo.Treeview",
            background=[("selected", "#dbe9f6")],
            foreground=[("selected", TEXT)],
        )

        open_head = tk.Frame(inner, bg="#ffffff")
        open_head.grid(row=6, column=0, sticky="ew", pady=(7, 2))
        tk.Label(
            open_head,
            text="Open 前沿",
            bg="#ffffff",
            fg=TEXT,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            open_head,
            textvariable=self.open_count_var,
            bg="#ffffff",
            fg=MUTED,
            font=("Microsoft YaHei UI", 7),
        ).pack(side="right", pady=(2, 0))

        open_table = tk.Frame(inner, bg="#ffffff")
        open_table.grid(row=7, column=0, sticky="nsew")
        self.open_tree = ttk.Treeview(
            open_table,
            columns=("flag", "node", "g", "h", "f", "parent"),
            show="headings",
            style="Demo.Treeview",
            height=5,
            selectmode="browse",
        )
        for column, heading, width, anchor in (
            ("flag", "状态", 54, "center"),
            ("node", "节点", 78, "center"),
            ("g", "g", 60, "e"),
            ("h", "h", 60, "e"),
            ("f", "f", 60, "e"),
            ("parent", "parent", 62, "center"),
        ):
            self.open_tree.heading(column, text=heading, anchor="center")
            self.open_tree.column(column, width=width, minwidth=40, anchor=anchor, stretch=True)
        self.open_tree.tag_configure("popped", background="#e4edf6")
        self.open_tree.tag_configure("added", background="#dff3e7")
        self.open_tree.tag_configure("decreased", background="#fff0c9")
        self.open_scroll = ttk.Scrollbar(open_table, orient="vertical", command=self.open_tree.yview)
        self.open_tree.configure(yscrollcommand=self.open_scroll.set)
        self.open_tree.pack(side="left", fill="both", expand=True)
        self.open_scroll.pack(side="right", fill="y")
        self.open_tree.bind("<ButtonRelease-1>", lambda event: self._on_table_row_click("open", event))

        closed_head = tk.Frame(inner, bg="#ffffff")
        closed_head.grid(row=8, column=0, sticky="ew", pady=(6, 2))
        tk.Label(
            closed_head,
            text="Closed",
            bg="#ffffff",
            fg=TEXT,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            closed_head,
            textvariable=self.closed_count_var,
            bg="#ffffff",
            fg=MUTED,
            font=("Microsoft YaHei UI", 7),
        ).pack(side="right", pady=(2, 0))

        closed_table = tk.Frame(inner, bg="#ffffff")
        closed_table.grid(row=9, column=0, sticky="nsew")
        self.closed_tree = ttk.Treeview(
            closed_table,
            columns=("step", "node", "g", "h", "f", "parent"),
            show="headings",
            style="Demo.Treeview",
            height=3,
            selectmode="browse",
        )
        for column, heading, width, anchor in (
            ("step", "步", 42, "center"),
            ("node", "节点", 78, "center"),
            ("g", "g", 60, "e"),
            ("h", "h", 60, "e"),
            ("f", "f", 60, "e"),
            ("parent", "parent", 64, "center"),
        ):
            self.closed_tree.heading(column, text=heading, anchor="center")
            self.closed_tree.column(column, width=width, minwidth=36, anchor=anchor, stretch=True)
        self.closed_tree.tag_configure("latest", background="#e7f0fb")
        self.closed_scroll = ttk.Scrollbar(closed_table, orient="vertical", command=self.closed_tree.yview)
        self.closed_tree.configure(yscrollcommand=self.closed_scroll.set)
        self.closed_tree.pack(side="left", fill="both", expand=True)
        self.closed_scroll.pack(side="right", fill="y")
        self.closed_tree.bind("<ButtonRelease-1>", lambda event: self._on_table_row_click("closed", event))

        self.legend_canvas = tk.Canvas(
            inner,
            height=54,
            bg="#ffffff",
            highlightthickness=0,
        )
        self.legend_canvas.grid(row=10, column=0, sticky="ew", pady=(6, 0))
        self.legend_canvas.bind("<Configure>", self._draw_demo_legend)
        self._draw_demo_legend()
        self.update_demo_controls()
        self.update_demo_tables()

    def _draw_demo_legend(self, _event=None) -> None:
        canvas = self.legend_canvas
        canvas.delete("all")
        y_traffic, y_search, y_landmark = 9, 24, 40
        canvas.create_text(
            0, y_traffic, text="路况", anchor="w", fill=MUTED,
            font=("Microsoft YaHei UI", 8, "bold"), tags=("legend", "legend-traffic"),
        )
        x = 38
        for state in STATE_ORDER:
            rule = TRAFFIC_STATES[state]
            canvas.create_line(
                x, y_traffic, x + 11, y_traffic, fill=rule.color, width=4,
                capstyle="round", tags=("legend", "legend-traffic"),
            )
            canvas.create_text(
                x + 15, y_traffic, text=rule.label, anchor="w", fill=TEXT,
                font=("Microsoft YaHei UI", 8), tags=("legend", "legend-traffic"),
            )
            x += 70
        canvas.create_text(
            0, y_search, text="搜索", anchor="w", fill=MUTED,
            font=("Microsoft YaHei UI", 8, "bold"), tags=("legend", "legend-search"),
        )
        x = 38
        for color, kind, label in SEARCH_LEGEND_ITEMS:
            if kind == "line":
                canvas.create_line(
                    x, y_search, x + 11, y_search, fill=color, width=2,
                    tags=("legend", "legend-search"),
                )
            elif kind == "thick":
                canvas.create_line(
                    x, y_search, x + 12, y_search, fill=color, width=4,
                    capstyle="round", tags=("legend", "legend-search"),
                )
            elif kind == "dot":
                canvas.create_oval(
                    x + 1, y_search - 4, x + 9, y_search + 4, fill=color,
                    outline="#ffffff", tags=("legend", "legend-search"),
                )
            else:
                canvas.create_oval(
                    x, y_search - 5, x + 10, y_search + 5, outline=color,
                    width=2, tags=("legend", "legend-search"),
                )
            canvas.create_text(
                x + 15, y_search, text=label, anchor="w", fill=TEXT,
                font=("Microsoft YaHei UI", 8), tags=("legend", "legend-search"),
            )
            x += 54 if len(label) <= 3 else 62
        canvas.create_text(
            0, y_landmark, text="地标", anchor="w", fill=MUTED,
            font=("Microsoft YaHei UI", 8, "bold"), tags=("legend", "legend-landmark"),
        )
        canvas.create_polygon(
            39, y_landmark - 4, 44, y_landmark, 39, y_landmark + 4, 34, y_landmark,
            fill="#ffcf4d", outline="#6b4f00", width=1,
            tags=("legend", "legend-landmark"),
        )
        canvas.create_text(
            52, y_landmark, text="真实地点（同时用于 ALT）", anchor="w", fill=TEXT,
            font=("Microsoft YaHei UI", 8), tags=("legend", "legend-landmark"),
        )

    def build_sidebar(self, sidebar: tk.Frame) -> None:
        pad = tk.Frame(sidebar, padx=22, bg=PANEL)
        pad.pack(fill="both", expand=True)

        tk.Label(
            pad,
            text="路况与路径规划",
            bg=PANEL,
            fg="#ffffff",
            font=("Microsoft YaHei UI", 17, "bold"),
        ).pack(anchor="w", pady=(20, 2))
        self.section_label(pad, "地图")
        map_names = [self.manifest[map_id]["short_name"] for map_id in self.map_ids]
        self.map_combo = ttk.Combobox(
            pad,
            values=map_names,
            state="readonly",
            font=("Microsoft YaHei UI", 10),
        )
        self.map_combo.current(0)
        self.map_combo.pack(fill="x", pady=(0, 5))
        self.map_combo.bind("<<ComboboxSelected>>", self.on_map_selected)
        tk.Label(
            pad,
            textvariable=self.map_info_var,
            bg=PANEL,
            fg="#b9c5cc",
            font=("Microsoft YaHei UI", 8),
            wraplength=326,
            justify="left",
        ).pack(anchor="w", pady=(0, 11))

        self.section_label(pad, "起终点")
        endpoints = tk.Frame(pad, bg=PANEL)
        endpoints.pack(fill="x", pady=(0, 7))
        tk.Label(endpoints, text="起点", bg=PANEL, fg="#8fa2ae", font=("Microsoft YaHei UI", 8)).grid(
            row=0, column=0, sticky="w"
        )
        tk.Label(endpoints, text="终点", bg=PANEL, fg="#8fa2ae", font=("Microsoft YaHei UI", 8)).grid(
            row=1, column=0, sticky="w", pady=(4, 0)
        )
        tk.Label(
            endpoints,
            textvariable=self.source_var,
            bg=PANEL,
            fg="#f1f4f5",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))
        tk.Label(
            endpoints,
            textvariable=self.target_var,
            bg=PANEL,
            fg="#f1f4f5",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 0))
        end_row = tk.Frame(pad, bg=PANEL)
        end_row.pack(fill="x", pady=(0, 7))
        make_button(end_row, "选起点", lambda: self.set_tool("source"), dark=True).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        make_button(end_row, "选终点", lambda: self.set_tool("target"), dark=True).pack(
            side="left", fill="x", expand=True, padx=3
        )
        make_button(end_row, "示例路线", self.choose_example, dark=True).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )
        make_button(pad, "运行 A*", self.run_search, accent=True).pack(fill="x", pady=(0, 13))

        self.section_label(pad, "路况状态")
        state_frame = tk.Frame(pad, bg=PANEL)
        state_frame.pack(fill="x", pady=(0, 7))
        for column, state in enumerate(STATE_ORDER):
            rule = TRAFFIC_STATES[state]
            rb = tk.Radiobutton(
                state_frame,
                text=rule.label,
                variable=self.state_var,
                value=state,
                indicatoron=False,
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                padx=2,
                pady=7,
                bg=PANEL_SOFT,
                fg="#f2f4f5",
                selectcolor=rule.color,
                activebackground=rule.color,
                activeforeground="#ffffff",
                font=("Microsoft YaHei UI", 8, "bold"),
                cursor="hand2",
            )
            rb.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 2, 0))
            state_frame.grid_columnconfigure(column, weight=1)

        self.section_label(pad, "天气风险")
        weather_frame = tk.Frame(pad, bg=PANEL)
        weather_frame.pack(fill="x", pady=(0, 7))
        for column, weather in enumerate(WEATHER_ORDER):
            rule = WEATHER_STATES[weather]
            rb = tk.Radiobutton(
                weather_frame,
                text=rule.label,
                variable=self.weather_var,
                value=weather,
                command=lambda key=weather: self.set_weather(key),
                indicatoron=False,
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                padx=2,
                pady=6,
                bg=PANEL_SOFT,
                fg="#f2f4f5",
                selectcolor=rule.color,
                activebackground=rule.color,
                activeforeground="#ffffff",
                font=("Microsoft YaHei UI", 8, "bold"),
                cursor="hand2",
            )
            rb.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 2, 0))
            weather_frame.grid_columnconfigure(column, weight=1)
            self.weather_buttons[weather] = rb
        self.section_label(pad, "地图操作")
        tool_row = tk.Frame(pad, bg=PANEL)
        tool_row.pack(fill="x", pady=(0, 7))
        for key, label in (("road", "选择道路"), ("region", "框选区域"), ("pan", "平移")):
            button = make_button(tool_row, label, lambda k=key: self.set_tool(k), dark=True)
            button.pack(side="left", fill="x", expand=True, padx=(0 if key == "road" else 3, 0))
            self.tool_buttons[key] = button
        undo_row = tk.Frame(pad, bg=PANEL)
        undo_row.pack(fill="x", pady=(0, 9))
        make_button(undo_row, "撤销", self.undo, dark=True).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        make_button(undo_row, "清除路况", self.clear_all, dark=True).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )

        status_card = tk.Frame(pad, bg=PANEL_SOFT, padx=12, pady=10)
        status_card.pack(fill="x", pady=(1, 8))
        self.status_label = tk.Label(
            status_card,
            textvariable=self.status_var,
            bg=PANEL_SOFT,
            fg="#e9eff2",
            font=("Microsoft YaHei UI", 9),
            wraplength=300,
            justify="left",
            anchor="w",
        )
        self.status_label.pack(fill="x")
        tk.Label(
            pad,
            text="© OpenStreetMap contributors",
            bg=PANEL,
            fg="#8297a4",
            font=("Microsoft YaHei UI", 8),
            wraplength=326,
            justify="left",
        ).pack(anchor="w", pady=(0, 12))
        self.update_tool_buttons()

    @staticmethod
    def section_label(parent, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg="#83c4ff",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

    # --------------------------------------------------------------- map setup
    def on_map_selected(self, _event=None) -> None:
        index = self.map_combo.current()
        self.load_map(self.map_ids[index], autoroute=True)

    def load_map(self, map_id: str, autoroute: bool = False) -> None:
        self._invalidate_demo()
        self.set_status("正在载入…")
        self.root.update_idletasks()
        self.data = MapData(MAP_DIR, self.manifest[map_id])
        self.landmarks = get_map_landmarks(self.data)
        self.session = Scenario(self.data)
        self._sync_weather_ui()
        self.selected_group = None
        self.pending_region_corner = None
        self.interaction_var.set("pan")
        self.update_tool_buttons()
        meta = self.data.meta
        extent = meta["actual_extent_km"]
        self.map_info_var.set(
            f"{extent[0]:.1f} × {extent[1]:.1f} km  ·  {meta['nodes']:,} 路口  ·  {meta['road_segments']:,} 道路"
        )
        self.right_title_var.set(meta["name"])
        self.tool_hint_var.set("右键拖动 · 滚轮缩放")
        self.draw_base_map()
        self.source_var.set("尚未选择")
        self.target_var.set("尚未选择")
        if autoroute:
            self.choose_example()
        else:
            self.set_status("请选择起终点")
            self.redraw_overlay()
        self._schedule_landmark_prewarm(self.data)

    def draw_base_map(self) -> None:
        assert self.data is not None
        self.overlay_artists.clear()
        self.search_artists.clear()
        self._search_layers = None
        self._search_bg_cache = None
        self._search_bg_key = None
        self._clear_line_cache()
        self.ax.clear()
        self.ax.set_facecolor(MAP_BG)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.axis("off")

        buckets: dict[tuple[float, float, int, str], list[np.ndarray]] = {}
        for group, highway in enumerate(self.data.group_highway):
            color, width, zorder = HIGHWAY_DISPLAY.get(highway, ("#c9cbc6", 0.32, 1))
            buckets.setdefault((width, zorder, len(color), color), []).append(self.data.group_geometry[group])
        for (width, zorder, _unused, color), segments in sorted(buckets.items(), key=lambda item: item[0][:2]):
            collection = LineCollection(
                segments,
                colors=color,
                linewidths=width,
                alpha=0.9,
                zorder=zorder,
                antialiased=True,
                capstyle="round",
                joinstyle="round",
            )
            self.ax.add_collection(collection)

        min_x, min_y, max_x, max_y = self.data.bounds
        pad_x = max(0.3, (max_x - min_x) * 0.025)
        pad_y = max(0.3, (max_y - min_y) * 0.025)
        self.ax.set_xlim(min_x - pad_x, max_x + pad_x)
        self.ax.set_ylim(min_y - pad_y, max_y + pad_y)
        self.canvas.draw_idle()

    # ----------------------------------------------------------- route control
    def choose_example(self) -> None:
        if self.data is None or self.session is None:
            return
        self._invalidate_demo()
        source = self.data.nearest_node((0.0, 0.0))
        distances = np.hypot(self.data.node_xy[:, 0], self.data.node_xy[:, 1])
        span = min(np.ptp(self.data.node_xy[:, 0]), np.ptp(self.data.node_xy[:, 1]))
        candidates = np.flatnonzero((distances > span * 0.22) & (distances < span * 0.42))
        if len(candidates) == 0:
            candidates = np.argsort(distances)[-max(10, len(distances) // 20) :]
        degrees = np.asarray([len(self.data.out_edges[int(node)]) for node in candidates])
        target = int(candidates[int(np.argmax(degrees))])
        self.session.source = source
        self.session.target = target
        self.source_var.set(self.node_label(source))
        self.target_var.set(self.node_label(target))
        self.session.route_edges = []
        self.session.route_nodes = []
        self.session.route_valid = False
        self.run_search()

    def node_label(self, node: int) -> str:
        assert self.data is not None
        for landmark in self.landmarks:
            if landmark.node == int(node):
                return landmark.name
        names = []
        for edge_id in self.data.out_edges[node][:8]:
            name = self.data.edge_name[edge_id]
            if name and name not in names:
                names.append(name)
        if names:
            return f"{names[0]}附近"
        return f"路口 #{node}"

    def set_endpoint(self, kind: str, node: int) -> None:
        assert self.session is not None
        self._invalidate_demo()
        if kind == "source":
            self.session.source = node
            self.source_var.set(self.node_label(node))
        else:
            self.session.target = node
            self.target_var.set(self.node_label(node))
        self.session.route_edges = []
        self.session.route_nodes = []
        self.session.expansion_order = []
        self.session.route_valid = False
        self.set_status("起终点已更新")
        self.redraw_overlay()

    def run_search(self) -> None:
        if self.session is None or self.data is None:
            return
        self._invalidate_demo()
        if self.session.source is None or self.session.target is None:
            self.set_status("请选择起点和终点")
            self.redraw_overlay()
            return
        try:
            result = astar(self.data, self.session, self.session.source, self.session.target)
        except NoRouteError as exc:
            self.session.route_edges = []
            self.session.route_nodes = []
            self.session.expansion_order = []
            self.session.route_valid = False
            self.set_status(str(exc), error=True)
            self.redraw_overlay()
            return
        self.store_route(result)
        self.set_status(self.route_summary())
        self.redraw_overlay()

    def store_route(self, result: dict) -> None:
        assert self.session is not None
        self.session.route_edges = list(result["route_edges"])
        self.session.route_nodes = list(result["route_nodes"])
        self.session.expansion_order = list(result["expansion_order"])
        self.session.route_length_m = float(result["length_m"])
        self.session.route_time_s = float(result["time_s"])
        self.session.route_runtime_ms = float(result["runtime_ms"])
        self.session.route_valid = True

    def route_summary(self) -> str:
        assert self.session is not None
        return (
            f"{self.session.route_length_m / 1000:.1f} km  ·  {self.session.route_time_s / 60:.1f} 分钟\n"
            f"{len(self.session.expansion_order):,} 路口  ·  {self.session.route_runtime_ms:.1f} ms"
        )

    def _sync_weather_ui(self) -> None:
        weather = self.session.weather if self.session is not None else "clear"
        rule = WEATHER_STATES.get(weather, WEATHER_STATES["clear"])
        self.weather_var.set(weather)
        self.weather_badge_var.set(f"天气 · {rule.label}")

    def _prewarm_landmarks(self, expected_data) -> None:
        if expected_data is None or self.data is not expected_data:
            return
        get_landmark_index(expected_data)

    def _schedule_landmark_prewarm(self, expected_data) -> None:
        if expected_data is None:
            return
        timer = threading.Timer(0.15, self._prewarm_landmarks, args=(expected_data,))
        timer.daemon = True
        timer.name = f"landmark-prewarm-{getattr(expected_data, 'id', 'map')}"
        timer.start()

    def set_weather(self, weather: str) -> None:
        if self.session is None or self.data is None:
            return
        if weather not in WEATHER_STATES:
            return
        self.weather_var.set(weather)
        if self.session.weather == weather:
            self._sync_weather_ui()
            return
        rule = WEATHER_STATES[weather]
        self.mutate_and_replan(
            f"天气设为{rule.label}",
            lambda: self.session.set_weather(weather),
        )
        self._sync_weather_ui()

    # ------------------------------------------------------------ A* demo flow
    def on_close(self) -> None:
        self._stop_playing()
        self.root.destroy()

    def _cancel_playback_timer(self) -> None:
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except (tk.TclError, ValueError):
                pass
            self._play_after_id = None

    def _stop_playing(self) -> None:
        self._playing = False
        self._play_generation += 1
        self._cancel_playback_timer()

    def _cancel_slider_timer(self, *, clear_pending: bool = True) -> None:
        if self._slider_after_id is not None:
            try:
                self.root.after_cancel(self._slider_after_id)
            except (tk.TclError, ValueError):
                pass
            self._slider_after_id = None
        if clear_pending:
            self._slider_pending_step = None
            self._slider_dragging = False

    def _draw_step_slider(self) -> None:
        canvas = self.step_slider
        canvas.delete("all")
        width = int(canvas.winfo_width() or 0)
        if width <= 1:
            width = int(canvas.winfo_reqwidth() or 120)
        height = int(canvas.winfo_height() or 20)
        y = max(10, height // 2)
        left = 6.0
        right = float(max(left + 12.0, width - 6.0))
        self._slider_left = left
        self._slider_right = right
        canvas.create_line(
            left, y, right, y, fill="#d7e0e6", width=4, capstyle="round",
        )
        replay = self.demo_replay
        if replay is None or replay.total_steps <= 0:
            handle_x = left
            canvas.create_oval(
                handle_x - 5, y - 5, handle_x + 5, y + 5,
                fill="#ffffff", outline="#9aa8b1", width=1.6,
            )
            canvas.configure(cursor="arrow")
            return
        index = (
            self._slider_pending_step
            if self._slider_pending_step is not None
            else replay.current_index
        )
        index = max(0, min(int(index), replay.total_steps))
        ratio = index / replay.total_steps
        handle_x = left + (right - left) * ratio
        if handle_x > left + 0.5:
            canvas.create_line(
                left, y, handle_x, y, fill=ACCENT, width=4, capstyle="round",
            )
        canvas.create_oval(
            handle_x - 6, y - 6, handle_x + 6, y + 6,
            fill=ACCENT, outline="#ffffff", width=2,
        )
        canvas.configure(cursor="hand2")

    def _step_from_slider_x(self, x: float) -> int | None:
        replay = self.demo_replay
        if replay is None or replay.total_steps <= 0:
            return None
        span = max(1.0, self._slider_right - self._slider_left)
        ratio = max(0.0, min(1.0, (float(x) - self._slider_left) / span))
        return int(round(ratio * replay.total_steps))

    def _set_slider_target_from_x(self, x: float) -> None:
        replay = self.demo_replay
        if replay is None:
            return
        target = self._step_from_slider_x(x)
        if target is None:
            return
        self._slider_pending_step = min(max(target, 0), replay.total_steps)
        self.step_var.set(f"步骤 {self._slider_pending_step:,} / {replay.total_steps:,}")
        self._draw_step_slider()
        if self._slider_after_id is None:
            self._slider_after_id = self.root.after(
                self._slider_throttle_ms, self._flush_slider_jump
            )

    def _flush_slider_jump(self) -> None:
        self._slider_after_id = None
        replay = self.demo_replay
        target = self._slider_pending_step
        self._slider_pending_step = None
        if replay is None or target is None:
            return
        if target == replay.current_index:
            self._draw_step_slider()
            return
        started = time.perf_counter()
        replay.go_to(target)
        self._refresh_demo_view()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._slider_throttle_ms = int(max(30, min(160, elapsed_ms * 0.75)))
        if replay.is_complete:
            self._set_demo_completion_status()
        else:
            self.set_status(
                f"已定位 · 步骤 {replay.current_index:,}/{replay.total_steps:,}"
            )

    def _finish_pending_slider(self, *, render: bool = True) -> bool:
        if self._slider_after_id is not None:
            try:
                self.root.after_cancel(self._slider_after_id)
            except (tk.TclError, ValueError):
                pass
            self._slider_after_id = None
        target = self._slider_pending_step
        self._slider_pending_step = None
        self._slider_dragging = False
        if target is None or self.demo_replay is None:
            return False
        changed = self.demo_replay.current_index != target
        if changed:
            self.demo_replay.go_to(target)
        if render:
            if changed:
                self._refresh_demo_view()
            else:
                self.update_demo_controls()
                self.update_demo_tables()
        return True

    def _on_step_slider_press(self, event) -> None:
        if self.demo_replay is None:
            self.set_status("请先运行演示")
            return
        self._finish_pending_slider(render=False)
        self._stop_playing()
        self._slider_dragging = True
        if event.x is not None:
            self._set_slider_target_from_x(float(event.x))

    def _on_step_slider_drag(self, event) -> None:
        if self.demo_replay is None or not self._slider_dragging:
            return
        if event.x is not None:
            self._set_slider_target_from_x(float(event.x))

    def _on_step_slider_release(self, event) -> None:
        if self.demo_replay is None:
            self._slider_dragging = False
            return
        if event.x is not None:
            target = self._step_from_slider_x(float(event.x))
            if target is not None:
                self._slider_pending_step = min(max(target, 0), self.demo_replay.total_steps)
        applied = self._finish_pending_slider(render=True)
        if applied and self.demo_replay is not None:
            if self.demo_replay.is_complete:
                self._set_demo_completion_status()
            else:
                self.set_status(
                    f"已定位 · 步骤 {self.demo_replay.current_index:,}/{self.demo_replay.total_steps:,}"
                )

    def _invalidate_demo(self) -> None:
        self._stop_playing()
        self._cancel_slider_timer()
        self.demo_replay = None
        self.demo_result = None
        self.demo_stats = {}
        self.demo_landmarks = ()
        self.demo_landmark_build_ms = None
        self._slider_throttle_ms = 30
        self.update_demo_controls()
        self.update_demo_tables()

    def set_heuristic(self, mode: str) -> None:
        normalized = normalize_heuristic(mode)
        if normalized == normalize_heuristic(self.heuristic_var.get()):
            return
        had_demo = self.demo_replay is not None
        self.heuristic_var.set(normalized)
        if had_demo:
            self.run_demo()
        else:
            self.update_demo_controls()

    def update_demo_controls(self) -> None:
        mode = normalize_heuristic(self.heuristic_var.get())
        for key, button in self.heuristic_buttons.items():
            if key == mode:
                button.configure(
                    bg=ACCENT,
                    fg="#ffffff",
                    activebackground=ACCENT_DARK,
                    activeforeground="#ffffff",
                )
            else:
                button.configure(
                    bg="#e6ebee",
                    fg="#40515c",
                    activebackground="#d8e2e8",
                    activeforeground=TEXT,
                )
        if self._playing:
            self.play_button.configure(
                bg=ACCENT,
                fg="#ffffff",
                activebackground=ACCENT_DARK,
                activeforeground="#ffffff",
            )
        else:
            self.play_button.configure(
                bg="#e5e8e4",
                fg=TEXT,
                activebackground="#d5dcd8",
                activeforeground=TEXT,
            )

        replay = self.demo_replay
        if replay is None:
            self.step_var.set("步骤 — / —")
        else:
            self.step_var.set(f"步骤 {replay.current_index:,} / {replay.total_steps:,}")
        self._draw_step_slider()

        labels = {BASE_HEURISTIC: "基础启发", ALT_HEURISTIC: "ALT 启发"}
        if not self.demo_stats:
            self.base_stat_var.set("基础启发   扩展 — · 时间 —")
            self.alt_stat_var.set("ALT 启发   扩展 — · 时间 —")
            self.landmark_var.set("")
        else:
            for key, var in ((BASE_HEURISTIC, self.base_stat_var), (ALT_HEURISTIC, self.alt_stat_var)):
                stats = self.demo_stats.get(key)
                if stats is None:
                    text = f"{labels[key]}   扩展 — · 时间 —"
                elif not stats["found"]:
                    text = f"{labels[key]}   扩展 {stats['expanded']:,} · 不可达"
                else:
                    text = (
                        f"{labels[key]}   扩展 {stats['expanded']:,} · "
                        f"{stats['runtime_ms']:.1f} ms"
                    )
                var.set(text)
            if self.demo_landmarks and self.demo_landmark_build_ms is not None:
                self.landmark_var.set(
                    f"{len(self.demo_landmarks)} 地标 · 预计算 {self.demo_landmark_build_ms:.0f} ms"
                )
            else:
                self.landmark_var.set("")

        if self.demo_stats:
            self.base_stat_label.configure(
                fg=ACCENT if mode == BASE_HEURISTIC else TEXT,
                font=("Microsoft YaHei UI", 8, "bold" if mode == BASE_HEURISTIC else "normal"),
            )
            self.alt_stat_label.configure(
                fg=ACCENT if mode == ALT_HEURISTIC else TEXT,
                font=("Microsoft YaHei UI", 8, "bold" if mode == ALT_HEURISTIC else "normal"),
            )
        else:
            self.base_stat_label.configure(fg=TEXT, font=("Microsoft YaHei UI", 8))
            self.alt_stat_label.configure(fg=TEXT, font=("Microsoft YaHei UI", 8))

    def run_demo(self) -> None:
        if self.session is None or self.data is None:
            return
        if self.session.source is None or self.session.target is None:
            self.set_status("请选择起点和终点")
            return
        self._invalidate_demo()
        data = self.data
        session = self.session
        source = int(session.source)
        target = int(session.target)
        mode = normalize_heuristic(self.heuristic_var.get())
        self.root.config(cursor="watch")
        try:
            self.set_status("正在预计算 ALT 地标…")
            self.root.update_idletasks()
            landmark_index = get_landmark_index(data)
            self.demo_landmarks = tuple(int(node) for node in landmark_index.landmarks)
            self.demo_landmark_build_ms = float(landmark_index.build_ms)

            self.set_status("正在运行启发对比…")
            self.root.update_idletasks()
            stats: dict[str, dict] = {}
            for run_mode in (BASE_HEURISTIC, ALT_HEURISTIC):
                result = search_lab(
                    data,
                    session,
                    source,
                    target,
                    heuristic=run_mode,
                    landmark_index=landmark_index if run_mode == ALT_HEURISTIC else None,
                    trace=False,
                )
                stats[run_mode] = {
                    "expanded": int(result["expanded"]),
                    "runtime_ms": float(result["runtime_ms"]),
                    "found": bool(result["found"]),
                }

            traced = astar_trace(
                data,
                session,
                source,
                target,
                heuristic=mode,
                landmark_index=landmark_index if mode == ALT_HEURISTIC else None,
            )
            replay = SearchReplay(data, traced)
            self.demo_result = traced
            self.demo_stats = stats
            self.demo_replay = replay
            self.update_demo_controls()
            self.update_demo_tables()
            if traced["found"]:
                self.set_status("演示就绪 · 起点已入 Open\n点击“下一步”或“连续”")
            else:
                self.set_status("演示就绪 · 无法到达终点\n点击“下一步”查看扩展")
            self.redraw_overlay()
        finally:
            self.root.config(cursor="")

    def _refresh_demo_view(self) -> None:
        self.update_demo_controls()
        self.update_demo_tables()
        if self.demo_replay is not None:
            self._redraw_search_layer()

    def _set_demo_completion_status(self) -> None:
        replay = self.demo_replay
        if replay is None:
            return
        if replay.found:
            result = replay.result
            self.set_status(
                "演示完成 · 到达终点\n"
                f"{result['length_m'] / 1000:.1f} km · {result['time_s'] / 60:.1f} 分钟 · "
                f"{replay.total_steps:,} 路口"
            )
        else:
            self.set_status(
                f"演示结束 · 无法到达终点\n已扩展 {replay.total_steps:,} 路口",
                error=True,
            )

    def demo_next(self) -> None:
        if self.session is None or self.data is None:
            return
        if self.demo_replay is None:
            self.run_demo()
            if self.demo_replay is None:
                return
        self._finish_pending_slider(render=False)
        self._stop_playing()
        step = self.demo_replay.forward()
        if step is None:
            self._refresh_demo_view()
            self.set_status("已在搜索末尾")
            return
        self._refresh_demo_view()
        if self.demo_replay.is_complete:
            self._set_demo_completion_status()
        else:
            self.set_status(
                f"单步 · 展开 #{step['node']} · "
                f"步骤 {self.demo_replay.current_index:,}/{self.demo_replay.total_steps:,}"
            )

    def demo_prev(self) -> None:
        if self.demo_replay is None:
            self.set_status("请先运行演示")
            return
        self._finish_pending_slider(render=False)
        self._stop_playing()
        step = self.demo_replay.back()
        self._refresh_demo_view()
        if step is None:
            self.set_status("已在起点")
        else:
            self.set_status(
                f"已回退 · 步骤 {self.demo_replay.current_index:,}/{self.demo_replay.total_steps:,}"
            )

    def demo_play(self) -> None:
        if self.session is None or self.data is None:
            return
        if self.demo_replay is None:
            self.run_demo()
            if self.demo_replay is None:
                return
        had_pending_slider = self._finish_pending_slider(render=False)
        replay = self.demo_replay
        if replay.total_steps == 0:
            self.set_status("没有可播放步骤")
            return
        if self._playing:
            return
        if replay.is_complete:
            replay.go_to(0)
            self._refresh_demo_view()
        elif had_pending_slider:
            self._refresh_demo_view()
        self._playing = True
        self._play_generation += 1
        self.update_demo_controls()
        self.set_status(
            f"连续播放 · 步骤 {replay.current_index:,}/{replay.total_steps:,}"
        )
        self._schedule_play_tick()

    def demo_pause(self) -> None:
        was_playing = self._playing
        self._stop_playing()
        self.update_demo_controls()
        if self.demo_replay is None:
            self.set_status("请先运行演示")
            return
        if self.demo_replay.is_complete and not was_playing:
            self.set_status("演示已完成")
            return
        if not was_playing:
            self.set_status(
                f"当前步骤 {self.demo_replay.current_index:,}/{self.demo_replay.total_steps:,}"
            )
            return
        self.set_status(
            f"已暂停 · 步骤 {self.demo_replay.current_index:,}/{self.demo_replay.total_steps:,}"
        )

    def on_speed_selected(self, _event=None) -> None:
        if self.speed_var.get() not in PLAYBACK_SPEEDS:
            self.speed_var.set("1×")
        if self._playing:
            self._play_generation += 1
            self._schedule_play_tick()
        self.update_demo_controls()

    def _schedule_play_tick(self, delay_ms: float | None = None) -> None:
        if not self._playing:
            return
        self._cancel_playback_timer()
        generation = self._play_generation
        interval = (
            PLAYBACK_SPEEDS.get(self.speed_var.get(), 500)
            if delay_ms is None
            else max(0.0, float(delay_ms))
        )
        self._play_after_id = self.root.after(
            int(round(interval)),
            lambda token=generation: self._play_tick(token),
        )

    def _play_tick(self, generation: int) -> None:
        self._play_after_id = None
        if generation != self._play_generation or not self._playing:
            return
        replay = self.demo_replay
        if replay is None:
            self._stop_playing()
            self.update_demo_controls()
            return
        if replay.is_complete:
            self._stop_playing()
            self._refresh_demo_view()
            self._set_demo_completion_status()
            return
        started = time.perf_counter()
        replay.forward()
        if replay.is_complete:
            self._stop_playing()
            self._refresh_demo_view()
            self._set_demo_completion_status()
            return
        self._refresh_demo_view()
        if self._playing:
            interval = PLAYBACK_SPEEDS.get(self.speed_var.get(), 500)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._schedule_play_tick(interval - elapsed_ms)

    def _format_edge_log(self, step: dict | None) -> str:
        if step is None:
            return "出边检查 —"
        action_labels = {
            "add": "新增",
            "decrease": "降低",
            "no_improve": "未改善",
            "blocked": "不可通行",
        }
        tokens = [
            f"→#{item['to']} {action_labels.get(item['action'], item['action'])}"
            for item in step.get("edges", [])
        ]
        if not tokens:
            return "出边检查 0"
        if len(tokens) > 6:
            return f"出边检查 {len(tokens)}：" + " · ".join(tokens[:6]) + f" … +{len(tokens) - 6}"
        return f"出边检查 {len(tokens)}：" + " · ".join(tokens)

    def _format_stale_log(self, step: dict | None) -> str:
        if step is None:
            return "跳过旧项 0"
        skipped = step.get("skipped_stale", [])
        if not skipped:
            return "跳过旧项 0"
        reasons = {"closed": "已入 Closed", "superseded": "已过期"}
        shown = [
            f"#{item['node']} {reasons.get(item['reason'], item['reason'])}"
            for item in skipped[:2]
        ]
        extra = f" +{len(skipped) - 2}" if len(skipped) > 2 else ""
        return f"跳过旧项 {len(skipped)}：" + " · ".join(shown) + extra

    def _on_table_row_click(self, table_name: str, event) -> None:
        tree = self.open_tree if table_name == "open" else self.closed_tree
        row = tree.identify_row(event.y)
        if not row:
            return
        values = tree.item(row, "values")
        if len(values) < 2:
            return
        node_text = str(values[1]).replace("#", "").replace(",", "")
        if not node_text.isdigit():
            return
        self._show_node_record(int(node_text))

    def _show_node_record(self, node: int) -> None:
        replay = self.demo_replay
        if replay is None:
            return
        node = int(node)
        if node in replay.closed:
            record = replay.closed[node]
            step = None
            record_step = int(record.get("step", 0))
            if 0 < record_step <= len(replay.steps):
                step = replay.steps[record_step - 1]
            parent = "—" if record["parent"] is None else f"#{record['parent']}"
            self.record_title_var.set(
                f"查看 Closed #{record['node']} · parent {parent} · 步 {record['step']:,}"
            )
            self.record_detail_var.set(
                f"g {record['g']:.1f}   h {record['h']:.1f}   f {record['f']:.1f}"
            )
            self.edge_log_var.set(self._format_edge_log(step))
            self.stale_var.set(self._format_stale_log(step))
            return
        record = replay.open_best.get(node)
        if record is not None:
            parent = "—" if record["parent"] is None else f"#{record['parent']}"
            self.record_title_var.set(f"查看 Open #{record['node']} · parent {parent}")
            self.record_detail_var.set(
                f"g {record['g']:.1f}   h {record['h']:.1f}   f {record['f']:.1f}"
            )
            self.edge_log_var.set("尚未扩展 · 暂无出边检查")
            self.stale_var.set("等待扩展")

    def update_demo_tables(self) -> None:
        open_children = self.open_tree.get_children()
        if open_children:
            self.open_tree.delete(*open_children)
        closed_children = self.closed_tree.get_children()
        if closed_children:
            self.closed_tree.delete(*closed_children)

        replay = self.demo_replay
        if replay is None:
            self.open_count_var.set("Open 前沿 · 0")
            self.closed_count_var.set("Closed · 已扩展 0")
            self.record_title_var.set("尚未开始演示")
            self.record_detail_var.set("g —   h —   f —   parent —")
            self.edge_log_var.set("出边检查 —")
            self.stale_var.set("跳过旧项 0")
            return

        open_label = f"Open 前沿 · {replay.open_count:,}"
        if replay.open_count > OPEN_TABLE_LIMIT:
            open_label += f"（显示前 {OPEN_TABLE_LIMIT}）"
        self.open_count_var.set(open_label)
        closed_label = f"Closed · 已扩展 {replay.closed_count:,}"
        if replay.closed_count > CLOSED_TABLE_LIMIT:
            closed_label += f"（最近 {CLOSED_TABLE_LIMIT}）"
        self.closed_count_var.set(closed_label)

        step = replay.current_step
        added: set[int] = set()
        decreased: set[int] = set()
        if step is not None:
            for update in step.get("updates", []):
                if update["action"] == "add":
                    added.add(int(update["node"]))
                elif update["action"] == "decrease":
                    decreased.add(int(update["node"]))
            popped_record = replay.current_record
            parent = "—" if popped_record["parent"] is None else f"#{popped_record['parent']}"
            self.open_tree.insert(
                "",
                "end",
                values=(
                    "出队",
                    f"#{popped_record['node']}",
                    f"{popped_record['g']:.1f}",
                    f"{popped_record['h']:.1f}",
                    f"{popped_record['f']:.1f}",
                    parent,
                ),
                tags=("popped",),
            )

        for record in replay.top_open(OPEN_TABLE_LIMIT):
            node = int(record["node"])
            flag = ""
            tag = ""
            if node in added:
                flag, tag = "新增", "added"
            elif node in decreased:
                flag, tag = "降低", "decreased"
            parent = "—" if record["parent"] is None else f"#{record['parent']}"
            self.open_tree.insert(
                "",
                "end",
                values=(
                    flag,
                    f"#{node}",
                    f"{record['g']:.1f}",
                    f"{record['h']:.1f}",
                    f"{record['f']:.1f}",
                    parent,
                ),
                tags=(tag,) if tag else (),
            )

        for index, record in enumerate(replay.recent_closed(CLOSED_TABLE_LIMIT)):
            parent = "—" if record["parent"] is None else f"#{record['parent']}"
            tags = ("latest",) if index == 0 else ()
            self.closed_tree.insert(
                "",
                "end",
                values=(
                    f"{record['step']:,}",
                    f"#{record['node']}",
                    f"{record['g']:.1f}",
                    f"{record['h']:.1f}",
                    f"{record['f']:.1f}",
                    parent,
                ),
                tags=tags,
            )

        if step is None:
            record = replay.current_record
            parent = "—" if record["parent"] is None else f"#{record['parent']}"
            self.record_title_var.set(f"起点 #{record['node']} · 等待扩展")
            self.record_detail_var.set(
                f"g {record['g']:.1f}   h {record['h']:.1f}   f {record['f']:.1f}   parent {parent}"
            )
            self.edge_log_var.set("出边检查 —")
            self.stale_var.set("跳过旧项 0")
            return

        record = replay.current_record
        parent = "—" if record["parent"] is None else f"#{record['parent']}"
        self.record_title_var.set(
            f"当前节点 #{record['node']} · parent {parent} · 步 {step['index']:,}"
        )
        self.record_detail_var.set(
            f"g {record['g']:.1f}   h {record['h']:.1f}   f {record['f']:.1f}"
        )
        self.edge_log_var.set(self._format_edge_log(step))
        self.stale_var.set(self._format_stale_log(step))

    # ----------------------------------------------------------- risk editing
    def set_tool(self, tool: str) -> None:
        self.interaction_var.set(tool)
        self.pending_region_corner = None
        self.update_tool_buttons()
        hints = {
            "source": "点击地图设置起点",
            "target": "点击地图设置终点",
            "road": "点击道路",
            "region": "点击两个对角",
            "pan": "右键拖动 · 滚轮缩放",
        }
        self.tool_hint_var.set(hints[tool])
        if tool in ("road", "region"):
            rule = TRAFFIC_STATES[self.state_var.get()]
            self.set_status(f"{rule.label} · {hints[tool]}")
        else:
            self.set_status(hints[tool])
        self.redraw_overlay()

    def update_tool_buttons(self) -> None:
        active = self.interaction_var.get()
        for key, button in self.tool_buttons.items():
            button.configure(
                bg="#2c6ea7" if key == active else PANEL_SOFT,
                activebackground="#2c6ea8" if key == active else "#304654",
            )

    def mutate_and_replan(self, reason: str, mutation) -> None:
        assert self.session is not None
        self._invalidate_demo()
        session = self.session
        has_context = session.source is not None and session.target is not None
        old_route = list(session.route_edges)
        old_time = session.route_time_s
        old_valid = session.route_valid
        old_weights = session.route_edge_weights() if old_valid else []
        session.checkpoint()
        mutation()

        if not has_context:
            self.set_status(reason)
            self.redraw_overlay()
            return
        if old_valid:
            new_weights = session.route_edge_weights()
            affected = old_weights != new_weights
        else:
            affected = True
        if not affected:
            self.set_status(f"{reason}\n当前路线不受影响")
            self.redraw_overlay()
            return

        try:
            result = astar(self.data, session, session.source, session.target)
        except NoRouteError:
            session.route_edges = []
            session.route_nodes = []
            session.expansion_order = []
            session.route_valid = False
            self.set_status(f"{reason}\n无法到达终点", error=True)
            self.redraw_overlay()
            return
        self.store_route(result)
        if not old_valid:
            self.set_status(f"{reason} · 已恢复路线\n" + self.route_summary())
        elif session.route_edges != old_route:
            removed = route_diff(self.data, old_route, session.route_edges)
            delta = (session.route_time_s - old_time) / 60.0
            self.set_status(
                f"{reason} · 已改道\n"
                f"{session.route_time_s / 60:.1f} 分钟（{delta:+.1f}） · 避开 {removed} 段"
            )
        else:
            delta = (session.route_time_s - old_time) / 60.0
            self.set_status(
                f"{reason} · 已重算\n"
                f"原路线 · {session.route_time_s / 60:.1f} 分钟（{delta:+.1f}）"
            )
        self.redraw_overlay()

    def apply_road_state(self, group: int) -> None:
        assert self.session is not None and self.data is not None
        state = self.state_var.get()
        rule = TRAFFIC_STATES[state]
        name = self.data.group_name[group] or f"道路段 #{group}"
        self.selected_group = group
        self.mutate_and_replan(
            f"“{name}”设为{rule.label}",
            lambda: self.session.set_road(group, state),
        )

    def apply_region(self, first: tuple[float, float], second: tuple[float, float]) -> None:
        assert self.session is not None
        state = self.state_var.get()
        rule = TRAFFIC_STATES[state]
        impacted = self.data.groups_in_rect(first[0], first[1], second[0], second[1])
        if not impacted:
            self.set_status("范围内没有道路")
            self.redraw_overlay()
            return
        rect = (first[0], first[1], second[0], second[1])
        self.mutate_and_replan(
            f"区域设为{rule.label}（影响 {len(impacted):,} 条道路段）",
            lambda: self.session.add_region(rect, state),
        )

    def undo(self) -> None:
        if self.session is None:
            return
        self._invalidate_demo()
        if not self.session.undo():
            self.set_status("没有可撤销操作")
            self.redraw_overlay()
            return
        self._sync_weather_ui()
        self.selected_group = None
        self.pending_region_corner = None
        self.set_status("已撤销")
        self.redraw_overlay()

    def clear_all(self) -> None:
        assert self.session is not None
        self._invalidate_demo()
        if (
            not self.session.road_overrides
            and not self.session.regions
            and self.session.weather == "clear"
        ):
            self._sync_weather_ui()
            self.set_status("没有手动路况")
            self.redraw_overlay()
            return
        self.selected_group = None
        self.pending_region_corner = None
        self.mutate_and_replan("已清除路况与天气", self.session.clear_all)
        self._sync_weather_ui()

    def _landmark_at_pixel(self, x: float, y: float, radius: float = 18.0) -> MapLandmark | None:
        if self.data is None or not self.landmarks:
            return None
        best: MapLandmark | None = None
        best_d2 = radius * radius
        for landmark in self.landmarks:
            px, py = self.ax.transData.transform((landmark.x, landmark.y))
            d2 = (float(px) - x) ** 2 + (float(py) - y) ** 2
            if d2 <= best_d2:
                best = landmark
                best_d2 = d2
        return best

    # -------------------------------------------------------------- interaction
    def on_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        tool = self.interaction_var.get()
        point = (float(event.xdata), float(event.ydata))
        if event.button == 3 or (event.button == 1 and tool == "pan"):
            self.pan_origin = (float(self.ax.get_xlim()[0]), float(self.ax.get_xlim()[1]))
            self.pan_origin_y = (float(self.ax.get_ylim()[0]), float(self.ax.get_ylim()[1]))
            self.pan_pixel = (float(event.x), float(event.y))
            self.pan_data = point
            self.pan_moved = False
            return
        if event.button != 1:
            return
        if tool == "source":
            landmark = self._landmark_at_pixel(float(event.x), float(event.y))
            self.set_endpoint(
                "source",
                landmark.node if landmark is not None else self.data.nearest_node(point),
            )
            self.set_tool("pan")
        elif tool == "target":
            landmark = self._landmark_at_pixel(float(event.x), float(event.y))
            self.set_endpoint(
                "target",
                landmark.node if landmark is not None else self.data.nearest_node(point),
            )
            self.set_tool("pan")
        elif tool == "road":
            span = max(self.ax.get_xlim()[1] - self.ax.get_xlim()[0], 0.01)
            canvas_width = max(1.0, float(self.canvas.get_tk_widget().winfo_width()))
            radius = span * 16.0 / canvas_width
            group = self.data.nearest_road(point, radius)
            if group is None:
                self.set_status("未选中道路")
            else:
                self.apply_road_state(group)
        elif tool == "region":
            if self.pending_region_corner is None:
                self.pending_region_corner = point
                self.set_status("点击对角")
                self.redraw_overlay()
            else:
                first = self.pending_region_corner
                self.pending_region_corner = None
                self.apply_region(first, point)

    def on_motion(self, event) -> None:
        if self.pan_pixel is None or self.pan_origin is None or event.x is None or event.y is None:
            return
        dx_pixels = float(event.x) - self.pan_pixel[0]
        dy_pixels = float(event.y) - self.pan_pixel[1]
        if abs(dx_pixels) + abs(dy_pixels) > 2:
            self.pan_moved = True
        width = max(1, self.canvas.get_tk_widget().winfo_width())
        height = max(1, self.canvas.get_tk_widget().winfo_height())
        x0, x1 = self.pan_origin
        y0, y1 = self.pan_origin_y
        self.ax.set_xlim(x0 - dx_pixels * (x1 - x0) / width, x1 - dx_pixels * (x1 - x0) / width)
        self.ax.set_ylim(y0 + dy_pixels * (y1 - y0) / height, y1 + dy_pixels * (y1 - y0) / height)
        self.canvas.draw_idle()

    def on_release(self, event) -> None:
        if self.pan_pixel is None:
            return
        was_right_click = event.button == 3 and not self.pan_moved
        self.pan_pixel = None
        self.pan_origin = None
        if was_right_click and self.pending_region_corner is not None:
            self.pending_region_corner = None
            self.set_status("已取消")
            self.redraw_overlay()

    def on_scroll(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        width, height = x1 - x0, y1 - y0
        new_width, new_height = width * factor, height * factor
        if new_width < 0.25 or new_height < 0.25:
            return
        rx = (event.xdata - x0) / width
        ry = (event.ydata - y0) / height
        self.ax.set_xlim(event.xdata - rx * new_width, event.xdata + (1 - rx) * new_width)
        self.ax.set_ylim(event.ydata - ry * new_height, event.ydata + (1 - ry) * new_height)
        self.canvas.draw_idle()

    # ------------------------------------------------------------- rendering
    def redraw_overlay(self) -> None:
        if self.data is None or self.session is None:
            return
        for artist in self.overlay_artists:
            try:
                artist.remove()
            except (ValueError, RuntimeError):
                pass
        self.overlay_artists.clear()
        for artist in self.search_artists:
            try:
                artist.remove()
            except (ValueError, RuntimeError):
                pass
        self.search_artists.clear()
        self._search_layers = None
        self._search_bg_cache = None
        self._search_bg_key = None
        self._clear_line_cache()
        session = self.session
        data = self.data

        for region in session.regions:
            rule = TRAFFIC_STATES[region["state"]]
            left, bottom, right, top = region["rect"]
            patch = Rectangle(
                (left, bottom),
                right - left,
                top - bottom,
                facecolor=rule.color,
                edgecolor=rule.color,
                alpha=0.16 if region["state"] != "normal" else 0.08,
                linewidth=1.7,
                linestyle="--",
                zorder=6,
            )
            patch.set_gid("traffic-region")
            self.ax.add_patch(patch)
            self.overlay_artists.append(patch)

        explicit = session.explicit_groups()
        by_state: dict[str, list[np.ndarray]] = {state: [] for state in STATE_ORDER}
        for group in explicit:
            by_state[session.effective_state(group)].append(self.data.group_geometry[group])
        for state, segments in by_state.items():
            if not segments:
                continue
            rule = TRAFFIC_STATES[state]
            collection = LineCollection(
                segments,
                colors=rule.color,
                linewidths=2.15 if state != "normal" else 1.55,
                alpha=0.9 if state != "normal" else 0.68,
                zorder=8,
                capstyle="round",
                joinstyle="round",
            )
            collection.set_gid("traffic-roads")
            self.ax.add_collection(collection)
            self.overlay_artists.append(collection)

        if self.selected_group is not None and self.selected_group in explicit:
            selection = LineCollection(
                [self.data.group_geometry[self.selected_group]],
                colors="#ffdf62",
                linewidths=5.2,
                alpha=0.82,
                zorder=9,
                capstyle="round",
            )
            selection.set_gid("traffic-selection")
            self.ax.add_collection(selection)
            self.overlay_artists.append(selection)

        if self.pending_region_corner is not None:
            marker = self.ax.scatter(
                [self.pending_region_corner[0]],
                [self.pending_region_corner[1]],
                s=70,
                marker="+",
                c="#1769d2",
                linewidths=2.2,
                zorder=15,
            )
            marker.set_gid("pending-region")
            self.overlay_artists.append(marker)

        demo_active = self.demo_replay is not None
        if not demo_active and session.route_edges:
            route_lines = [data.edge_geoms[edge] for edge in session.route_edges]
            casing = LineCollection(
                route_lines,
                colors="#ffffff",
                linewidths=6.2,
                alpha=0.95,
                zorder=10,
                capstyle="round",
                joinstyle="round",
            )
            casing.set_gid("auto-route-casing")
            route = LineCollection(
                route_lines,
                colors="#1264cf",
                linewidths=3.4,
                alpha=1.0,
                zorder=11,
                capstyle="round",
                joinstyle="round",
            )
            route.set_gid("auto-route")
            self.ax.add_collection(casing)
            self.ax.add_collection(route)
            self.overlay_artists.extend((casing, route))

        for node, color, label, dy in (
            (session.source, "#14a36f", "起", 13),
            (session.target, "#7a45c2", "终", 13),
        ):
            if node is None:
                continue
            x, y = data.node_xy[node]
            point = self.ax.scatter(
                [x],
                [y],
                s=155,
                c=color,
                edgecolors="#ffffff",
                linewidths=2.0,
                zorder=14,
            )
            point.set_gid(f"endpoint-{label}")
            self.overlay_artists.append(point)
            annotation = self.ax.annotate(
                label,
                (x, y),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#ffffff",
                fontsize=8,
                fontweight="bold",
                fontfamily="Microsoft YaHei",
                bbox={"boxstyle": "round,pad=0.25", "fc": color, "ec": "white", "lw": 0.8},
                zorder=16,
            )
            annotation.set_gid(f"endpoint-label-{label}")
            self.overlay_artists.append(annotation)
        self._draw_map_landmarks()
        if demo_active:
            self._redraw_search_layer()
        else:
            self.canvas.draw_idle()

    def _draw_map_landmarks(self) -> None:
        if self.data is None or not self.landmarks:
            return
        points = self.ax.scatter(
            [landmark.x for landmark in self.landmarks],
            [landmark.y for landmark in self.landmarks],
            s=62,
            marker="D",
            c="#ffcf4d",
            edgecolors="#6b4f00",
            linewidths=1.1,
            zorder=11.2,
        )
        points.set_gid("map-landmark")
        self.overlay_artists.append(points)
        for index, landmark in enumerate(self.landmarks):
            label = self.ax.annotate(
                landmark.name,
                (landmark.x, landmark.y),
                xytext=(landmark.offset_x, landmark.offset_y),
                textcoords="offset points",
                ha=landmark.align,
                va="center",
                color="#3a2b0c",
                fontsize=7.2,
                fontfamily="Microsoft YaHei",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "fc": "#fff8e1",
                    "ec": "#b38920",
                    "lw": 0.6,
                    "alpha": 0.92,
                },
                arrowprops={"arrowstyle": "-", "color": "#8a6d1a", "lw": 0.5, "shrinkA": 0, "shrinkB": 3},
                zorder=11.4,
                annotation_clip=True,
            )
            label.set_gid(f"map-landmark-label-{index}")
            self.overlay_artists.append(label)

    def _redraw_search_layer(self) -> None:
        if self.data is None:
            return
        replay = self.demo_replay
        if replay is None:
            for artist in self.search_artists:
                try:
                    artist.remove()
                except (ValueError, RuntimeError):
                    pass
            self.search_artists.clear()
            self._search_layers = None
            self._search_bg_cache = None
            self._search_bg_key = None
            self._clear_line_cache()
            self.canvas.draw_idle()
            return
        if self._search_layers is None:
            self._ensure_search_layers()
        self._update_search_layers(replay)
        self._present_search_layer()

    def _clear_line_cache(self) -> None:
        self._lines_cache_frame = None
        self._lines_cache_key = None
        self._lines_cached_checked = set()
        self._lines_cached_tree = set()

    def _ensure_search_layers(self) -> None:
        if self._search_layers is not None:
            return

        def line_layer(gid: str, color: str, width: float, alpha: float, zorder: float):
            layer = LineCollection(
                [],
                colors=color,
                linewidths=width,
                alpha=alpha,
                zorder=zorder,
                capstyle="round",
                joinstyle="round",
            )
            layer.set_gid(gid)
            layer.set_visible(False)
            self.ax.add_collection(layer)
            return layer

        def point_layer(gid: str, **kwargs):
            layer = self.ax.scatter(np.empty(0), np.empty(0), **kwargs)
            layer.set_gid(gid)
            layer.set_visible(False)
            return layer

        checked_chunks = [
            line_layer("search-checked", SEARCH_CHECKED, 0.65, 0.30, 5.15)
            for _ in range(SEARCH_EDGE_CHUNKS)
        ]
        tree_chunks = [
            line_layer("search-tree", SEARCH_TREE, 1.05, 0.62, 5.5)
            for _ in range(SEARCH_EDGE_CHUNKS)
        ]
        delta_checked = line_layer("search-checked", SEARCH_CHECKED, 0.65, 0.30, 5.15)
        delta_tree = line_layer("search-tree", SEARCH_TREE, 1.05, 0.62, 5.5)
        delta_checked.set_animated(True)
        delta_tree.set_animated(True)
        layers = {
            "checked_chunks": checked_chunks,
            "checked_current": line_layer("search-checked-current", SEARCH_CHECKED_CURRENT, 0.95, 0.68, 5.25),
            "tree_chunks": tree_chunks,
            "delta_checked": delta_checked,
            "delta_tree": delta_tree,
            "branch": line_layer("search-branch", SEARCH_BRANCH, 2.1, 0.92, 5.8),
            "closed": point_layer(
                "search-closed", s=9, c=SEARCH_CLOSED, alpha=0.55,
                linewidths=0, zorder=5.32,
            ),
            "open": point_layer(
                "search-open", s=22, c=SEARCH_OPEN, edgecolors="#ffffff",
                linewidths=0.45, alpha=0.95, zorder=5.76,
            ),
            "current": point_layer(
                "search-current", s=215, facecolors="none", edgecolors=SEARCH_CURRENT,
                linewidths=2.5, zorder=5.9,
            ),
            "final_casing": line_layer("final-route-casing", "#ffffff", 6.4, 0.96, 12.5),
            "final_route": line_layer("final-route", SEARCH_FINAL, 3.6, 1.0, 12.7),
        }
        self._search_layers = layers
        self.search_artists = [
            *checked_chunks,
            layers["checked_current"],
            layers["closed"],
            *tree_chunks,
            delta_checked,
            delta_tree,
            layers["open"],
            layers["branch"],
            layers["current"],
            layers["final_casing"],
            layers["final_route"],
        ]
        self._layer_edge_sets = {
            "checked": set(),
            "tree": set(),
        }
        self._layer_edge_buckets = {
            "checked": [set() for _ in range(SEARCH_EDGE_CHUNKS)],
            "tree": [set() for _ in range(SEARCH_EDGE_CHUNKS)],
        }

    def _set_line_layer_edges(self, layer_name: str, edges: list[int]) -> None:
        assert self._search_layers is not None and self.data is not None
        layer = self._search_layers[layer_name]
        if edges:
            layer.set_segments([self.data.edge_geoms[edge] for edge in edges])
            layer.set_visible(True)
        elif layer.get_visible():
            layer.set_segments([])
            layer.set_visible(False)

    def _set_point_layer_xy(self, layer_name: str, xy: np.ndarray) -> None:
        assert self._search_layers is not None
        layer = self._search_layers[layer_name]
        if len(xy):
            layer.set_offsets(xy)
            layer.set_visible(True)
        elif layer.get_visible():
            layer.set_offsets(np.empty((0, 2)))
            layer.set_visible(False)

    def _update_chunked_layer(self, layer_name: str, chunks: list, edges: list[int]) -> None:
        assert self.data is not None
        new_edges = {int(edge) for edge in edges}
        old_edges = self._layer_edge_sets[layer_name]
        if new_edges == old_edges:
            return
        buckets = self._layer_edge_buckets[layer_name]
        affected: set[int] = set()
        for edge in new_edges - old_edges:
            bucket_index = edge % SEARCH_EDGE_CHUNKS
            buckets[bucket_index].add(edge)
            affected.add(bucket_index)
        for edge in old_edges - new_edges:
            bucket_index = edge % SEARCH_EDGE_CHUNKS
            buckets[bucket_index].discard(edge)
            affected.add(bucket_index)
        for bucket_index in affected:
            bucket = buckets[bucket_index]
            chunk = chunks[bucket_index]
            if bucket:
                chunk.set_segments([self.data.edge_geoms[edge] for edge in bucket])
                chunk.set_visible(True)
            elif chunk.get_visible():
                chunk.set_segments([])
                chunk.set_visible(False)
        self._layer_edge_sets[layer_name] = new_edges

    def _update_search_layers(self, replay: SearchReplay) -> None:
        assert self.data is not None and self._search_layers is not None
        data = self.data
        checked = replay.checked_edges()
        current_step = replay.current_step
        current_checked = {
            int(item["edge_id"])
            for item in (current_step.get("edges", []) if current_step is not None else [])
        }
        earlier_checked = [edge for edge in checked if edge not in current_checked]
        self._update_chunked_layer("checked", self._search_layers["checked_chunks"], earlier_checked)
        self._set_line_layer_edges("checked_current", list(current_checked))
        self._update_chunked_layer("tree", self._search_layers["tree_chunks"], replay.tree_edges())
        self._set_line_layer_edges("branch", replay.active_branch_edges())

        if replay.closed_order:
            closed_ids = np.asarray(replay.closed_order, dtype=np.int32)
            self._set_point_layer_xy("closed", data.node_xy[closed_ids])
        else:
            self._set_point_layer_xy("closed", np.empty((0, 2)))
        if replay.open_best:
            open_ids = np.fromiter(replay.open_best.keys(), dtype=np.int32, count=len(replay.open_best))
            self._set_point_layer_xy("open", data.node_xy[open_ids])
        else:
            self._set_point_layer_xy("open", np.empty((0, 2)))
        if replay.current_index > 0:
            self._set_point_layer_xy(
                "current",
                data.node_xy[np.asarray([replay.current_node], dtype=np.int32)],
            )
        else:
            self._set_point_layer_xy("current", np.empty((0, 2)))

        final_edges = (
            list(replay.result.get("route_edges", [])) if replay.route_visible else []
        )
        self._set_line_layer_edges("final_casing", final_edges)
        self._set_line_layer_edges("final_route", final_edges)

    def _present_search_layer(self) -> None:
        """Composite search layers without redrawing the static map every frame.

        The base map is cached in ``_search_bg_cache``.  Historical checked/
        tree lines are cached separately and extended incrementally; chunks
        are rebuilt only when a forward step removes an edge or the view
        changes.  Layers are then drawn in z-order around the static overlays.
        """
        if self.data is None or not self.search_artists:
            self.canvas.draw_idle()
            return
        if not (
            getattr(self.canvas, "supports_blit", False)
            and hasattr(self.canvas, "copy_from_bbox")
            and hasattr(self.canvas, "restore_region")
            and hasattr(self.canvas, "blit")
        ):
            self.canvas.draw_idle()
            return

        bbox = self.ax.bbox
        key = (
            tuple(round(float(value), 6) for value in bbox.bounds),
            tuple(round(float(value), 6) for value in self.ax.get_xlim()),
            tuple(round(float(value), 6) for value in self.ax.get_ylim()),
        )
        if self._search_bg_cache is None or self._search_bg_key != key:
            self._clear_line_cache()
            search_visibility = [(artist, artist.get_visible()) for artist in self.search_artists]
            overlay_visibility = [(artist, artist.get_visible()) for artist in self.overlay_artists]
            try:
                for artist, _visible in search_visibility:
                    artist.set_visible(False)
                for artist, _visible in overlay_visibility:
                    artist.set_visible(False)
                self.canvas.draw()
                self._search_bg_cache = self.canvas.copy_from_bbox(bbox)
                self._search_bg_key = key
                self._search_blit_ok = True
            except Exception:
                self._search_bg_cache = None
                self._search_bg_key = None
                self._search_blit_ok = False
            finally:
                for artist, visible in search_visibility:
                    artist.set_visible(visible)
                for artist, visible in overlay_visibility:
                    artist.set_visible(visible)
            if not self._search_blit_ok:
                self.canvas.draw_idle()
                return

        assert self._search_layers is not None
        new_checked = self._layer_edge_sets["checked"]
        new_tree = self._layer_edge_sets["tree"]
        use_line_cache = (
            self._lines_cache_frame is not None
            and self._lines_cache_key == key
            and new_checked >= self._lines_cached_checked
            and new_tree >= self._lines_cached_tree
        )
        delta_checked: list[int] = []
        delta_tree: list[int] = []
        if use_line_cache:
            delta_checked = list(new_checked - self._lines_cached_checked)
            delta_tree = list(new_tree - self._lines_cached_tree)
            if len(delta_checked) + len(delta_tree) > SEARCH_LINE_CACHE_MAX_DELTA:
                use_line_cache = False
        if not use_line_cache:
            try:
                self.canvas.restore_region(self._search_bg_cache)
                for artist in self._search_layers["checked_chunks"]:
                    if artist.get_visible():
                        self.ax.draw_artist(artist)
                for artist in self._search_layers["tree_chunks"]:
                    if artist.get_visible():
                        self.ax.draw_artist(artist)
                self._lines_cache_frame = self.canvas.copy_from_bbox(bbox)
                self._lines_cache_key = key
                self._lines_cached_checked = set(new_checked)
                self._lines_cached_tree = set(new_tree)
                self._set_line_layer_edges("delta_checked", [])
                self._set_line_layer_edges("delta_tree", [])
                delta_checked = []
                delta_tree = []
            except Exception:
                self._search_blit_ok = False
                self._search_bg_cache = None
                self._search_bg_key = None
                self._clear_line_cache()
                self.canvas.draw_idle()
                return

        try:
            self._set_line_layer_edges("delta_checked", delta_checked)
            self._set_line_layer_edges("delta_tree", delta_tree)
            self.canvas.restore_region(self._lines_cache_frame)
            delta_artist = self._search_layers["delta_checked"]
            if delta_artist.get_visible():
                self.ax.draw_artist(delta_artist)
            for name in ("checked_current", "closed"):
                artist = self._search_layers[name]
                if artist.get_visible():
                    self.ax.draw_artist(artist)
            delta_artist = self._search_layers["delta_tree"]
            if delta_artist.get_visible():
                self.ax.draw_artist(delta_artist)
            for name in ("open", "branch", "current"):
                artist = self._search_layers[name]
                if artist.get_visible():
                    self.ax.draw_artist(artist)
            sorted_overlays = sorted(
                self.overlay_artists,
                key=lambda artist: float(artist.get_zorder()),
            )
            for artist in sorted_overlays:
                if float(artist.get_zorder()) < 12.2 and artist.get_visible():
                    self.ax.draw_artist(artist)
            for name in ("final_casing", "final_route"):
                artist = self._search_layers[name]
                if artist.get_visible():
                    self.ax.draw_artist(artist)
            for artist in sorted_overlays:
                if float(artist.get_zorder()) >= 12.2 and artist.get_visible():
                    self.ax.draw_artist(artist)
            self.canvas.blit(bbox)
        except Exception:
            self._search_blit_ok = False
            self._search_bg_cache = None
            self._search_bg_key = None
            self._clear_line_cache()
            self.canvas.draw_idle()

    def set_status(self, message: str, error: bool = False) -> None:
        self.status_var.set(message)
        if self.status_label is not None:
            self.status_label.configure(fg="#ffd0d5" if error else "#e9eff2")


def main() -> None:
    root = tk.Tk()
    MultiMapDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
