"""Tkinter 图形界面：单句推理、概率图、注意力热力图和模型对比。

启动：
    python -m src.gui
"""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import numpy as np
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.cm import Blues
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MatplotlibPath

from .config import ROOT, resolve_path
from .data_map.dataset import collate_batch
from .data_map.text import LABEL_NAMES, PAD_ID
from .inference import Predictor

MODELS = ("fc", "cnn", "transformer")
SEEDS = ("42", "123", "2026")
SAMPLES = {
    "正类": "i feel happy and full of hope",
    "负类": "i feel sad and hopeless",
    "否定": "i was feeling good but now i feel awful",
}


def _pick_ui_font(root: tk.Tk) -> str:
    """优先选择能显示中文的字体；Windows/Linux 都可回退。"""
    families = set(tkfont.families(root))
    for family in (
        "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK TC",
        "WenQuanYi Micro Hei", "SimHei", "Arial",
    ):
        if family in families:
            return family
    return "TkDefaultFont"


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


class EmotionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Transformer 情感二分类演示")
        self.root.geometry("1240x900")
        self.root.minsize(1000, 700)

        self.predictor_cache: dict[str, Predictor] = {}
        self.current_attention = None
        self.family = _pick_ui_font(root)
        self._configure_style()
        self._build_ui()
        self._reset_checkpoint()
        self._draw_empty_plots()
        self._refresh_comparison()

    # ------------------------------------------------------------------ style
    def _configure_style(self) -> None:
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name).configure(family=self.family)
            except tk.TclError:
                pass
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=(self.family, 17, "bold"))
        style.configure("Subtitle.TLabel", foreground="#666")
        style.configure("Section.TLabel", font=(self.family, 11, "bold"))
        style.configure("Result.TLabel", font=(self.family, 16, "bold"))
        style.configure("Neutral.TLabel", foreground="#777", font=(self.family, 16, "bold"))
        style.configure("Positive.TLabel", foreground="#2e7d32", font=(self.family, 16, "bold"))
        style.configure("Negative.TLabel", foreground="#c62828", font=(self.family, 16, "bold"))
        style.configure("Status.TLabel", foreground="#555")
        style.configure("Accent.TButton", font=(self.family, 11, "bold"))
        style.configure("Treeview", font=(self.family, 10), rowheight=30)
        style.configure("Treeview.Heading", font=(self.family, 10, "bold"))

    # -------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        header = ttk.Frame(self.root, padding=(14, 12, 14, 6))
        header.pack(fill="x")
        ttk.Label(header, text="Transformer 情感二分类演示", style="Title.TLabel").pack(anchor="w")

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(
            self.root, textvariable=self.status_var, style="Status.TLabel",
            relief="sunken", anchor="w", padding=(8, 4),
        ).pack(side="bottom", fill="x")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self._build_analysis_tab()
        self._build_comparison_tab()

    def _build_analysis_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="单句分析")
        tab.columnconfigure(0, weight=0, minsize=390)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab, width=400)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.pack_propagate(False)
        right = ttk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=3)
        right.columnconfigure(1, weight=4)
        right.rowconfigure(0, weight=1)

        # 文本输入
        ttk.Label(left, text="输入文本", style="Section.TLabel").pack(anchor="w")
        text_frame = ttk.Frame(left)
        text_frame.pack(fill="x", pady=(4, 6))
        self.text_input = tk.Text(
            text_frame, width=24, height=3, wrap="word",
            font=(self.family, 11), undo=True,
        )
        text_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.text_input.yview)
        self.text_input.configure(yscrollcommand=text_scroll.set)
        self.text_input.pack(side="left", fill="both", expand=True)
        text_scroll.pack(side="right", fill="y")

        sample_row = ttk.Frame(left)
        sample_row.pack(fill="x", pady=(0, 10))
        for label, text in SAMPLES.items():
            ttk.Button(
                sample_row, text=label, width=6,
                command=lambda value=text: self._set_text(value),
            ).pack(side="left", padx=(0, 4))

        # 模型设置
        settings = ttk.LabelFrame(left, text="模型设置", padding=4)
        settings.pack(fill="x")
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=0)

        self.model_var = tk.StringVar(value="transformer")
        self.seed_var = tk.StringVar(value="42")
        self.pooling_var = tk.StringVar(value="mean")
        self.checkpoint_var = tk.StringVar()

        ttk.Label(settings, text="模型").grid(row=0, column=0, sticky="w", pady=1)
        model_box = ttk.Combobox(
            settings, textvariable=self.model_var, values=MODELS,
            state="readonly", width=14,
        )
        model_box.grid(row=0, column=1, columnspan=3,
                       sticky="w", padx=(6, 0), pady=2)
        model_box.bind("<<ComboboxSelected>>", lambda _event: self._on_model_change())

        ttk.Label(settings, text="seed").grid(row=1, column=0, sticky="w", pady=1)
        seed_box = ttk.Combobox(
            settings, textvariable=self.seed_var, values=SEEDS,
            state="readonly", width=5,
        )
        seed_box.grid(row=1, column=1, sticky="w", padx=(6, 0), pady=1)
        seed_box.bind("<<ComboboxSelected>>", lambda _event: self._reset_checkpoint())

        ttk.Label(settings, text="池化").grid(row=1, column=2, sticky="w", pady=1)
        self.pooling_box = ttk.Combobox(
            settings, textvariable=self.pooling_var, values=("mean", "max", "attention"),
            state="readonly", width=10,
        )
        self.pooling_box.grid(row=1, column=3, sticky="w", padx=(6, 0), pady=1)
        self.pooling_box.bind("<<ComboboxSelected>>", lambda _event: self._reset_checkpoint())

        ttk.Label(settings, text="路径").grid(row=2, column=0, sticky="w", pady=1)
        ttk.Entry(settings, textvariable=self.checkpoint_var, width=18).grid(
            row=2, column=1, columnspan=2, sticky="ew", padx=(6, 4), pady=1
        )
        ttk.Button(
            settings, text="浏览", width=5, command=self._browse_checkpoint
        ).grid(row=2, column=3, sticky="w", pady=1)

        button_row = ttk.Frame(left)
        button_row.pack(fill="x", pady=(8, 0))
        ttk.Button(
            button_row, text="开始推理", width=8, style="Accent.TButton",
            command=self._on_predict,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(button_row, text="清空", width=5, command=self._clear).pack(side="left")

        # 预测结果
        result_frame = ttk.LabelFrame(left, text="预测结果", padding=6)
        result_frame.pack(fill="x", pady=(8, 0))
        self.result_var = tk.StringVar(value="等待输入")
        self.result_label = ttk.Label(
            result_frame, textvariable=self.result_var, style="Neutral.TLabel"
        )
        self.result_label.pack(anchor="w")
        self.prob_var = tk.StringVar(value="")
        ttk.Label(result_frame, textvariable=self.prob_var).pack(anchor="w", pady=(4, 0))

        # 右侧两个图
        probability_frame = ttk.LabelFrame(right, text="概率分布", padding=4)
        probability_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        attention_frame = ttk.LabelFrame(right, text="自注意力可视化", padding=4)
        attention_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        view_bar = ttk.Frame(attention_frame)
        view_bar.pack(fill="x", pady=(0, 2))
        ttk.Label(view_bar, text="视图").pack(side="left")
        self.attention_view_var = tk.StringVar(value="connections")
        ttk.Radiobutton(
            view_bar, text="连接图", value="connections",
            variable=self.attention_view_var, command=self._render_attention,
        ).pack(side="left", padx=(4, 2))
        ttk.Radiobutton(
            view_bar, text="热力图", value="heatmap",
            variable=self.attention_view_var, command=self._render_attention,
        ).pack(side="left")

        self.prob_figure = Figure(figsize=(3.3, 3.9), dpi=100)
        self.prob_canvas = FigureCanvasTkAgg(self.prob_figure, master=probability_frame)
        self.prob_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.attention_figure = Figure(figsize=(4.4, 4.2), dpi=100)
        self.attention_canvas = FigureCanvasTkAgg(self.attention_figure, master=attention_frame)
        self.attention_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_comparison_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="模型对比")

        toolbar = ttk.Frame(tab)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(toolbar, text="对比 seed").pack(side="left")
        self.compare_seed_var = tk.StringVar(value="42")
        compare_seed_box = ttk.Combobox(
            toolbar, textvariable=self.compare_seed_var,
            values=SEEDS, state="readonly", width=8,
        )
        compare_seed_box.pack(side="left", padx=(6, 10))
        compare_seed_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_comparison())
        ttk.Label(toolbar, text="Transformer 池化").pack(side="left")
        self.compare_pooling_var = tk.StringVar(value="mean")
        compare_pooling_box = ttk.Combobox(
            toolbar, textvariable=self.compare_pooling_var,
            values=("mean", "max", "attention"), state="readonly", width=10,
        )
        compare_pooling_box.pack(side="left", padx=(6, 10))
        compare_pooling_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_comparison())
        ttk.Button(toolbar, text="刷新指标", command=self._refresh_comparison).pack(side="left")
        self.compare_status = tk.StringVar(value="")
        ttk.Label(toolbar, textvariable=self.compare_status, style="Subtitle.TLabel").pack(
            side="left", padx=12
        )

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="x")
        columns = ("model", "accuracy", "macro_f1", "neg_f1", "pos_f1", "params", "train")
        self.compare_table = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=3
        )
        headings = {
            "model": "模型", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
            "neg_f1": "Negative F1", "pos_f1": "Positive F1",
            "params": "参数量", "train": "训练秒数",
        }
        widths = {
            "model": 180, "accuracy": 90, "macro_f1": 90, "neg_f1": 110,
            "pos_f1": 110, "params": 110, "train": 110,
        }
        for column in columns:
            self.compare_table.heading(column, text=headings[column])
            self.compare_table.column(column, width=widths[column], anchor="center")
        self.compare_table.pack(side="left", fill="x", expand=True)
        table_scroll = ttk.Scrollbar(table_frame, orient="vertical",
                                     command=self.compare_table.yview)
        table_scroll.pack(side="right", fill="y")
        self.compare_table.configure(yscrollcommand=table_scroll.set)
        self.compare_table.tag_configure("missing", foreground="#999")

        chart_frame = ttk.Frame(tab)
        chart_frame.pack(fill="both", expand=True, pady=(10, 0))
        self.compare_figure = Figure(figsize=(8.0, 3.6), dpi=100)
        self.compare_canvas = FigureCanvasTkAgg(self.compare_figure, master=chart_frame)
        self.compare_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ------------------------------------------------------------- checkpoints
    def _on_model_change(self) -> None:
        transformer = self.model_var.get() == "transformer"
        if not transformer:
            self.pooling_var.set("mean")
        self.pooling_box.configure(state="readonly" if transformer else "disabled")
        self._reset_checkpoint()

    def _reset_checkpoint(self) -> None:
        model = self.model_var.get()
        pooling = self.pooling_var.get()
        run_name = model
        if model == "transformer" and pooling != "mean":
            run_name = f"transformer_{pooling}"
        path = ROOT / "artifacts" / f"{run_name}_seed{self.seed_var.get()}.pt"
        self.checkpoint_var.set(str(path))
        self.current_attention = None
        if hasattr(self, "attention_canvas"):
            self._draw_attention_placeholder()

    def _browse_checkpoint(self) -> None:
        filename = filedialog.askopenfilename(
            title="选择 checkpoint",
            initialdir=str(ROOT / "artifacts"),
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if filename:
            self.checkpoint_var.set(filename)

    def _set_text(self, text: str) -> None:
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", text)
        self.text_input.focus_set()

    def _clear(self) -> None:
        self.text_input.delete("1.0", "end")
        self.result_var.set("等待输入")
        self.result_label.configure(style="Neutral.TLabel")
        self.prob_var.set("")
        self.current_attention = None
        self.status_var.set("就绪")
        self._draw_empty_plots()

    # ---------------------------------------------------------------- inference
    def _get_predictor(self, path: Path) -> Predictor:
        key = str(path.resolve())
        if key not in self.predictor_cache:
            self.predictor_cache[key] = Predictor(path, "cpu")
        return self.predictor_cache[key]

    def _infer(self, predictor: Predictor, text: str):
        preprocessor = predictor.preprocessor
        tokens = preprocessor.tokenize(text)
        encoded = preprocessor.encode_tokens(tokens)
        display_tokens = tokens[: preprocessor.max_length]
        item = {
            "input_ids": encoded, "label": 0, "sample_id": "gui",
            "tokens": display_tokens, "text": text,
        }
        batch = collate_batch(
            [item], pad_id=PAD_ID,
            min_length=predictor.checkpoint["config"]["batching"]["min_length"],
            max_length=preprocessor.max_length,
        )
        input_ids = batch["input_ids"].to(predictor.device)
        attention_mask = batch["attention_mask"].to(predictor.device)
        with torch.no_grad():
            output = predictor.model(input_ids, attention_mask, return_attention=True)
        probabilities = torch.softmax(output["logits"], dim=-1)[0].cpu().tolist()
        attention = None
        if output["attention"] is not None:
            size = len(display_tokens)
            attention = output["attention"][0, 0, :size, :size].cpu().numpy()
        return display_tokens, probabilities, attention, predictor.checkpoint["model_name"]

    def _on_predict(self) -> None:
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("提示", "请输入非空文本。")
            return
        checkpoint = Path(self.checkpoint_var.get().strip()).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = resolve_path(checkpoint)
        if not checkpoint.exists():
            messagebox.showerror("找不到 checkpoint", f"文件不存在：\n{checkpoint}")
            self.status_var.set(f"找不到 checkpoint：{checkpoint.name}")
            return

        self.root.config(cursor="watch")
        self.status_var.set("正在加载模型并推理……")
        self.root.update_idletasks()
        try:
            predictor = self._get_predictor(checkpoint)
            tokens, probabilities, attention, actual_model = self._infer(predictor, text)
        except Exception as exc:
            messagebox.showerror("推理失败", str(exc))
            self.status_var.set("推理失败")
            return
        finally:
            self.root.config(cursor="")

        prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
        name = LABEL_NAMES[prediction]
        self.result_var.set(f"{name}    {probabilities[prediction]:.2%}")
        self.result_label.configure(
            style="Positive.TLabel" if prediction == 1 else "Negative.TLabel"
        )
        self.prob_var.set(
            f"Negative: {probabilities[0]:.4f}    Positive: {probabilities[1]:.4f}"
        )
        truncated = len(predictor.preprocessor.tokenize(text)) > predictor.preprocessor.max_length
        actual_pooling = predictor.checkpoint.get("model_config", {}).get("pooling", "mean")
        detail = f"模型: {actual_model}    池化: {actual_pooling}    词数: {len(tokens)}"
        if truncated:
            detail += "（已截断到前 64 个 token）"
        self._draw_probability(probabilities)
        self._draw_attention(tokens, attention, actual_model)
        self.status_var.set(f"{actual_model} 推理完成 | {detail} | {checkpoint.name}")

    # ------------------------------------------------------------------- plots
    def _draw_empty_plots(self) -> None:
        self.prob_figure.clear()
        axis = self.prob_figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Enter a sentence to start", ha="center", va="center",
                  transform=axis.transAxes, fontsize=12, color="#777")
        self.prob_canvas.draw_idle()

        self._draw_attention_placeholder()

    def _draw_probability(self, probabilities: list[float]) -> None:
        self.prob_figure.clear()
        axis = self.prob_figure.add_subplot(111)
        bars = axis.bar(
            ["Negative", "Positive"], probabilities,
            color=["#d9534f", "#5cb85c"], width=0.55,
        )
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("Probability")
        axis.set_title("Prediction probability")
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, probabilities):
            axis.text(
                bar.get_x() + bar.get_width() / 2, value + 0.02,
                f"{value:.3f}", ha="center", va="bottom", fontsize=9,
            )
        self.prob_figure.subplots_adjust(left=0.19, right=0.96, top=0.88, bottom=0.14)
        self.prob_canvas.draw_idle()

    def _draw_attention(self, tokens: list[str], attention, model_name: str) -> None:
        """保存最近一次结果，并在连接图/热力图之间切换。"""
        self.current_attention = (tokens, attention, model_name)
        self._render_attention()

    def _render_attention(self) -> None:
        if self.current_attention is None:
            self._draw_attention_placeholder()
            return
        tokens, attention, model_name = self.current_attention
        if attention is None:
            self._draw_attention_placeholder(model_name)
        elif self.attention_view_var.get() == "heatmap":
            self._draw_attention_heatmap(tokens, attention)
        else:
            self._draw_attention_connections(tokens, attention)

    def _draw_attention_placeholder(self, model_name: str | None = None) -> None:
        self.attention_figure.clear()
        axis = self.attention_figure.add_subplot(111)
        axis.set_axis_off()
        if model_name is None:
            message = "Transformer only\nConnection graph / heatmap"
        else:
            message = f"{model_name.upper()} has no self-attention\nSee probability chart"
        axis.text(0.5, 0.5, message, ha="center", va="center",
                  transform=axis.transAxes, fontsize=12, color="#777")
        self.attention_canvas.draw_idle()

    def _draw_attention_heatmap(self, tokens: list[str], attention) -> None:
        self.attention_figure.clear()
        axis = self.attention_figure.add_subplot(111)
        attention = np.asarray(attention, dtype=float)
        size = len(tokens)
        image = axis.imshow(
            attention, cmap="Blues", aspect="auto", vmin=0,
            vmax=max(float(attention.max()), 1e-9),
        )
        step = max(1, size // 24)
        ticks = list(range(0, size, step))
        labels = [tokens[index] for index in ticks]
        fontsize = max(6, 10 - size // 15)
        axis.set_xticks(ticks)
        axis.set_xticklabels(labels, rotation=90, fontsize=fontsize)
        axis.set_yticks(ticks)
        axis.set_yticklabels(labels, fontsize=fontsize)
        axis.set_xlabel("Key token")
        axis.set_ylabel("Query token")
        axis.set_title(f"Self-attention heatmap ({size} tokens)")
        self.attention_figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        self.attention_figure.subplots_adjust(
            left=0.18, right=0.86, top=0.90, bottom=0.24
        )
        self.attention_canvas.draw_idle()

    def _draw_attention_connections(self, tokens: list[str], attention) -> None:
        self.attention_figure.clear()
        axis = self.attention_figure.add_subplot(111)
        attention = np.asarray(attention, dtype=float)
        subset = len(tokens) > 24
        if subset:
            # 长句只保留注意力质量最高的 token，保证连线图可读
            importance = attention.sum(axis=0) + attention.sum(axis=1)
            keep = np.sort(np.argsort(importance)[-24:])
            tokens = [tokens[index] for index in keep]
            attention = attention[np.ix_(keep, keep)]

        size = len(tokens)
        positions = [0.5] if size == 1 else [
            0.05 + 0.9 * index / (size - 1) for index in range(size)
        ]
        top_y, bottom_y = 0.86, 0.14

        # 每个 query 只画最强的 3 条边，避免完全图过密
        edges = []
        for query_index in range(size):
            row = attention[query_index]
            for key_index in row.argsort()[-3:]:
                weight = float(row[key_index])
                if weight > 0:
                    edges.append((query_index, int(key_index), weight))
        max_weight = max((edge[2] for edge in edges), default=1.0) or 1.0
        normalization = Normalize(vmin=0.0, vmax=max_weight)

        # 弱边先画、强边后画，让强连接覆盖在最上层
        for query_index, key_index, weight in sorted(edges, key=lambda edge: edge[2]):
            strength = weight / max_weight
            query_x, key_x = positions[query_index], positions[key_index]
            curve = MatplotlibPath(
                [(query_x, bottom_y), (query_x, 0.38),
                 (key_x, 0.62), (key_x, top_y)],
                [MatplotlibPath.MOVETO, MatplotlibPath.CURVE4,
                 MatplotlibPath.CURVE4, MatplotlibPath.CURVE4],
            )
            axis.add_patch(PathPatch(
                curve, facecolor="none",
                edgecolor=Blues(normalization(weight)),
                linewidth=0.5 + 3.5 * strength ** 0.8,
                alpha=0.25 + 0.7 * strength, zorder=1,
            ))

        axis.scatter(positions, [top_y] * size, s=26, color="#37474f", zorder=3)
        axis.scatter(positions, [bottom_y] * size, s=26, color="#37474f", zorder=3)

        rotate = size > 8 or max(len(token) for token in tokens) > 7
        fontsize = 8 if rotate else max(6, min(9, 12 - size // 3))
        for x, token in zip(positions, tokens):
            if rotate:
                axis.text(x, top_y + 0.02, token, ha="left", va="bottom",
                          rotation=45, rotation_mode="anchor", fontsize=fontsize)
                axis.text(x, bottom_y - 0.02, token, ha="right", va="top",
                          rotation=-45, rotation_mode="anchor", fontsize=fontsize)
            else:
                axis.text(x, top_y + 0.02, token, ha="center", va="bottom",
                          fontsize=fontsize)
                axis.text(x, bottom_y - 0.02, token, ha="center", va="top",
                          fontsize=fontsize)

        axis.text(-0.02, top_y, "Key", ha="right", va="center",
                  fontsize=9, fontweight="bold")
        axis.text(-0.02, bottom_y, "Query", ha="right", va="center",
                  fontsize=9, fontweight="bold")
        title = "Attention connections (top 3 per query)\nDarker & thicker = stronger (relative)"
        if subset:
            title += f"\nTop {size} tokens by attention mass"
        axis.set_title(title, fontsize=10)
        axis.set_xlim(-0.18, 1.02)
        axis.set_ylim(-0.44 if rotate else -0.18, 1.22)
        axis.axis("off")
        self.attention_figure.subplots_adjust(left=0.03, right=0.99, top=0.79, bottom=0.04)
        self.attention_canvas.draw_idle()

    # --------------------------------------------------------------- comparison
    def _refresh_comparison(self) -> None:
        seed = self.compare_seed_var.get()
        pooling = self.compare_pooling_var.get()
        results_root = ROOT / "results"
        self.compare_table.delete(*self.compare_table.get_children())
        rows = []
        for model in MODELS:
            run_name = model
            display = model.upper()
            if model == "transformer":
                run_name = "transformer" if pooling == "mean" else f"transformer_{pooling}"
                display = {
                    "mean": "TRANSFORMER",
                    "max": "TRANSFORMER-MAX",
                    "attention": "TRANSFORMER-ATTN",
                }[pooling]
            run = _read_json(results_root / run_name / f"seed{seed}" / "run.json")
            metrics = _read_json(results_root / run_name / f"seed{seed}" / "test_metrics.json")
            if metrics is None:
                values = (display, "—", "—", "—", "—", "—", "—")
                self.compare_table.insert("", "end", values=values, tags=("missing",))
                rows.append({"model": model, "display": display,
                             "accuracy": None, "macro_f1": None})
                continue
            per_class = metrics.get("per_class", {})
            parameters = metrics.get("parameter_counts") or (run or {}).get("parameters") or {}
            train_seconds = (run or {}).get("timing", {}).get("train_seconds")
            values = (
                display,
                _fmt(metrics.get("accuracy")),
                _fmt(metrics.get("macro_f1")),
                _fmt(per_class.get("Negative", {}).get("f1")),
                _fmt(per_class.get("Positive", {}).get("f1")),
                f"{parameters.get('total', 0):,}" if parameters else "—",
                _fmt(train_seconds, 1),
            )
            self.compare_table.insert("", "end", values=values)
            rows.append({
                "model": model,
                "display": display,
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
            })

        found = sum(row["accuracy"] is not None for row in rows)
        self.compare_status.set(f"seed {seed} / {pooling}: {found}/3")
        self._draw_comparison(rows)

    def _draw_comparison(self, rows: list[dict]) -> None:
        available = [row for row in rows if row["accuracy"] is not None]
        self.compare_figure.clear()
        axis = self.compare_figure.add_subplot(111)
        if not available:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "No test results for this seed\nTrain models first",
                      ha="center", va="center", transform=axis.transAxes,
                      fontsize=12, color="#777")
            self.compare_canvas.draw_idle()
            return

        axis.set_axis_on()
        colors = {"fc": "#4c78a8", "cnn": "#f58518", "transformer": "#54a24b"}
        group_centers = [0.0, 1.0]
        group_labels = ["Accuracy", "Macro-F1"]
        bar_width = 0.78 / max(1, len(available))

        for index, row in enumerate(available):
            offset = (index - (len(available) - 1) / 2) * bar_width
            bars = axis.bar(
                [center + offset for center in group_centers],
                [row["accuracy"], row["macro_f1"]],
                width=bar_width * 0.9,
                label=row["display"],
                color=colors.get(row["model"], "#777777"),
            )
            for bar in bars:
                axis.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8,
                )

        axis.set_xticks(group_centers)
        axis.set_xticklabels(group_labels)
        axis.set_xlim(-0.5, 1.5)
        # 对比图聚焦高分段，纵轴从 0.8 开始
        axis.set_ylim(0.8, 1.02)
        axis.set_ylabel("Score")
        axis.set_title("Test metrics by model")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                     ncol=max(1, len(available)), frameon=False)
        axis.grid(axis="y", alpha=0.25)
        self.compare_figure.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.24)
        self.compare_canvas.draw_idle()


def main() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit("无法启动图形界面：请确认当前环境有可用显示器。") from exc
    EmotionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
