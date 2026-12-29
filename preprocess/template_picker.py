#!/usr/bin/env python3
"""Interactive fixed-icon template picker for the HUD preprocessor.

The tool shows one canonical HUD image at a time and asks for each fixed icon
in turn. Selections are saved immediately as gradient-magnitude templates in
the exact format consumed by ``HudDetector``.

Controls:
  * Mouse wheel: zoom around the cursor
  * Left drag: select the current icon
  * Right/middle drag: pan when zoomed in
  * Enter/Space: confirm and save the current selection
  * R: clear the selection and redraw it
  * F: fit the image to the window
  * S: skip the current anchor
  * Esc: quit without saving the current selection
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from .detector import HudDetector
from .layout import load_layout_config

TARGETS: tuple[tuple[str, str], ...] = (
    ("player", "人形图标（只框图标，不含右侧人数）"),
    ("skull", "骷髅图标（只框骷髅，不含右侧击杀数字）"),
    ("handshake", "握手图标（只框握手，不含右侧助攻数字）"),
    ("participation", "参与统计图标（只框图标，不含右侧数字）"),
    ("damage", "伤害图标（闪电/爆炸形状，只框图标，不含右侧伤害数字）"),
    ("rp", "“RP” 字样（只框 R、P 两个字母，不含左侧数字和面板边框）"),
)

PRESET_IMAGES: dict[str, tuple[str, str]] = {
    "red": (
        "红色面板",
        "files/bf/bf7ce434098ececf5eb7d6421c900a7079cdb73edcb6a5676c6d07e9909164b4.png",
    ),
    "light": (
        "浅色面板",
        "files/09/09f24fd490c393a75cd48fea2fa6bb2ed3a68f4feee43cff3a83294e013e38df.png",
    ),
}


@dataclass(frozen=True)
class PickTask:
    variant: str
    image_label: str
    image_path: Path
    image_ref: str
    anchor: str
    description: str


@dataclass
class Selection:
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_points(cls, ax: float, ay: float, bx: float, by: float) -> "Selection":
        return cls(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))

    def as_ints(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = max(0, min(width, int(round(self.x1))))
        y1 = max(0, min(height, int(round(self.y1))))
        x2 = max(0, min(width, int(round(self.x2))))
        y2 = max(0, min(height, int(round(self.y2))))
        return x1, y1, max(x1, x2), max(y1, y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def atomic_write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = "".join(path.suffixes) or ".png"
    tmp = path.with_name(f".{path.stem}.tmp{suffix}")
    ok = cv2.imwrite(str(tmp), image)
    if not ok:
        raise OSError(f"Unable to write image: {tmp}")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def build_gradient_template(feature: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (gradient_magnitude_image, raw_magnitude_crop) for a selection."""
    x1, y1, x2, y2 = bbox
    crop = feature[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Empty template selection")
    raw = crop.astype(np.float32)
    if float(raw.std()) < 1e-3:
        raise ValueError("选区几乎没有可用边缘，请重新框选图标")
    normalized = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return normalized, raw


def save_selection(
    out_dir: Path,
    variant: str,
    image_path: Path,
    image_label: str,
    image_ref: str,
    anchor: str,
    bbox: tuple[int, int, int, int],
    raw_crop: np.ndarray,
    template: np.ndarray,
) -> tuple[Path, Path]:
    """Atomically save one template and merge its box into manual_boxes.json."""
    templates_dir = out_dir / "templates"
    raw_dir = out_dir / "raw_templates"
    template_path = templates_dir / f"{anchor}_{variant}.png"
    raw_path = raw_dir / f"{anchor}_{variant}.png"

    atomic_write_png(template_path, template)
    atomic_write_png(raw_path, raw_crop)

    metadata_path = out_dir / "manual_boxes.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {"version": 1, "variants": {}}

    variants = metadata.setdefault("variants", {})
    variant_entry = variants.setdefault(
        variant,
        {
            "label": image_label,
            "image": image_ref,
            "anchors": {},
        },
    )
    variant_entry["label"] = image_label
    variant_entry["image"] = image_ref
    variant_entry.setdefault("anchors", {})[anchor] = {
        "bbox": [int(v) for v in bbox],
        "size": [int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])],
        "template": str(template_path.relative_to(out_dir)),
        "raw_template": str(raw_path.relative_to(out_dir)),
    }
    metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(metadata_path, metadata)
    return template_path, metadata_path


def build_tasks(args: argparse.Namespace) -> list[PickTask]:
    requested_anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]
    known = dict(TARGETS)
    unknown = [a for a in requested_anchors if a not in known]
    if unknown:
        raise SystemExit(f"未知锚点: {', '.join(unknown)}，可选: {', '.join(known)}")
    if not requested_anchors:
        raise SystemExit("至少需要选择一个锚点")

    image_specs: list[tuple[str, str, Path, str]] = []
    if args.image is not None:
        custom_path = args.image.expanduser().resolve()
        image_specs.append((args.variant, args.variant, custom_path, custom_path.name))
    else:
        presets = ["red", "light"] if args.preset == "both" else [args.preset]
        dataset_root = (
            args.dataset_root.expanduser().resolve()
            if args.dataset_root is not None
            else Path(os.environ.get("EVO_POOL", "evo-pool")).expanduser().resolve()
        )
        for key in presets:
            label, relative = PRESET_IMAGES[key]
            image_specs.append((key, label, dataset_root / relative, relative))

    tasks: list[PickTask] = []
    for variant, label, image_path, image_ref in image_specs:
        if not image_path.is_file():
            raise SystemExit(f"找不到参考图: {image_path}")
        for anchor in requested_anchors:
            tasks.append(
                PickTask(
                    variant=variant,
                    image_label=label,
                    image_path=image_path,
                    image_ref=image_ref,
                    anchor=anchor,
                    description=known[anchor],
                )
            )
    return tasks


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="交互式框选 HUD 固定图标模板")
    parser.add_argument(
        "--preset",
        choices=("both", "red", "light"),
        default="both",
        help="参考图预设，默认依次框选红色和浅色两张图",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="evo-pool 数据根目录（默认读取 EVO_POOL 环境变量，否则使用 ./evo-pool）",
    )
    parser.add_argument("--image", type=Path, help="自定义参考图；提供后忽略 --preset")
    parser.add_argument("--variant", default="custom", help="自定义图片的模板后缀名")
    parser.add_argument(
        "--anchors",
        default=",".join(name for name, _ in TARGETS),
        help="要框选的锚点，逗号分隔，默认全部",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "preprocess" / "assets",
        help="模板输出目录",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    tasks = build_tasks(args)
    out_dir = args.out_dir.expanduser().resolve()

    try:
        import tkinter as tk
        from tkinter import messagebox
        from PIL import Image, ImageTk
    except Exception as exc:  # pragma: no cover - depends on local GUI stack
        raise SystemExit(f"无法加载 Tkinter/Pillow GUI 依赖: {exc}")

    config = load_layout_config()
    detector = HudDetector(config)
    matcher = config.matcher

    class TemplatePickerApp:
        BG = "#202327"
        PANEL = "#2b2f35"
        FG = "#f2f4f7"
        MUTED = "#aab2bd"
        ACCENT = "#37d67a"
        WARN = "#ffb020"

        def __init__(self, root: tk.Tk, task_list: list[PickTask]) -> None:
            self.root = root
            self.tasks = task_list
            self.out_dir = out_dir
            self.index = 0
            self.image_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
            self.current_task: PickTask | None = None
            self.current_image_path: Path | None = None
            self.canonical_bgr: np.ndarray | None = None
            self.feature: np.ndarray | None = None
            self.pil_source: Image.Image | None = None
            self.zoom = 1.0
            self.offset_x = 0.0
            self.offset_y = 0.0
            self.selection: Selection | None = None
            self.drag_mode: str | None = None
            self.select_start: tuple[float, float] | None = None
            self.pan_start: tuple[float, float] | None = None
            self.pan_origin: tuple[float, float] | None = None
            self.photo: ImageTk.PhotoImage | None = None
            self.preview_photo: ImageTk.PhotoImage | None = None
            self.image_item: int | None = None
            self.selection_item: int | None = None
            self.completed: list[str] = []
            self.skipped: list[str] = []

            root.title("HUD 固定图标模板框选")
            root.geometry("1320x700")
            root.minsize(980, 560)
            root.configure(bg=self.BG)
            root.protocol("WM_DELETE_WINDOW", self.quit)

            self._build_ui()
            self._bind_events()
            self._load_task(0)

        def _build_ui(self) -> None:
            top = tk.Frame(self.root, bg=self.PANEL, padx=12, pady=8)
            top.pack(fill=tk.X)

            self.prompt_label = tk.Label(
                top,
                text="",
                bg=self.PANEL,
                fg=self.FG,
                font=("DejaVu Sans", 14, "bold"),
                anchor="w",
                justify=tk.LEFT,
            )
            self.prompt_label.pack(fill=tk.X)

            self.status_label = tk.Label(
                top,
                text="",
                bg=self.PANEL,
                fg=self.MUTED,
                font=("DejaVu Sans", 10),
                anchor="w",
            )
            self.status_label.pack(fill=tk.X, pady=(4, 0))

            body = tk.Frame(self.root, bg=self.BG)
            body.pack(fill=tk.BOTH, expand=True)

            self.canvas = tk.Canvas(
                body,
                width=980,
                height=500,
                bg="#15171a",
                highlightthickness=0,
                cursor="crosshair",
            )
            self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.canvas.bind("<Configure>", self._on_canvas_resize)

            side = tk.Frame(body, width=260, bg=self.PANEL, padx=12, pady=12)
            side.pack(side=tk.RIGHT, fill=tk.Y)
            side.pack_propagate(False)

            tk.Label(
                side,
                text="选区预览（原图）",
                bg=self.PANEL,
                fg=self.FG,
                font=("DejaVu Sans", 11, "bold"),
            ).pack(anchor="w")

            self.preview_canvas = tk.Canvas(
                side,
                width=236,
                height=170,
                bg="#15171a",
                highlightthickness=1,
                highlightbackground="#444b55",
            )
            self.preview_canvas.pack(pady=(6, 12))

            tk.Label(
                side,
                text=(
                    "操作说明\n"
                    "滚轮：以鼠标为中心放大/缩小\n"
                    "左键拖动：框选当前图标\n"
                    "右键/中键拖动：平移画面\n"
                    "Enter / 空格：确认并固定模板\n"
                    "R：清除当前选区重新框选\n"
                    "F：适应窗口\n"
                    "S：跳过当前锚点\n"
                    "Esc：退出"
                ),
                bg=self.PANEL,
                fg=self.MUTED,
                justify=tk.LEFT,
                anchor="nw",
                font=("DejaVu Sans", 10),
            ).pack(anchor="w")

            self.progress_label = tk.Label(
                side,
                text="",
                bg=self.PANEL,
                fg=self.MUTED,
                justify=tk.LEFT,
                anchor="sw",
                font=("DejaVu Sans", 9),
            )
            self.progress_label.pack(side=tk.BOTTOM, fill=tk.X)

            bottom = tk.Frame(self.root, bg=self.PANEL, padx=12, pady=8)
            bottom.pack(fill=tk.X)
            self.confirm_button = tk.Button(
                bottom, text="确认并保存 (Enter)", command=self.confirm, state=tk.DISABLED, takefocus=0
            )
            self.confirm_button.pack(side=tk.LEFT)
            tk.Button(bottom, text="重选 (R)", command=self.clear_selection, takefocus=0).pack(
                side=tk.LEFT, padx=(8, 0)
            )
            tk.Button(bottom, text="适应窗口 (F)", command=self.fit_view, takefocus=0).pack(
                side=tk.LEFT, padx=(8, 0)
            )
            tk.Button(bottom, text="跳过 (S)", command=self.skip_current, takefocus=0).pack(
                side=tk.LEFT, padx=(8, 0)
            )
            tk.Button(bottom, text="退出 (Esc)", command=self.quit, takefocus=0).pack(side=tk.RIGHT)

            self.hint_label = tk.Label(
                bottom,
                text="等待框选",
                bg=self.PANEL,
                fg=self.MUTED,
                font=("DejaVu Sans", 10),
            )
            self.hint_label.pack(side=tk.RIGHT, padx=(0, 16))

        def _bind_events(self) -> None:
            self.canvas.bind("<ButtonPress-1>", self._begin_select)
            self.canvas.bind("<B1-Motion>", self._drag_select)
            self.canvas.bind("<ButtonRelease-1>", self._end_select)
            self.canvas.bind("<ButtonPress-2>", self._begin_pan)
            self.canvas.bind("<B2-Motion>", self._drag_pan)
            self.canvas.bind("<ButtonRelease-2>", self._end_pan)
            self.canvas.bind("<ButtonPress-3>", self._begin_pan)
            self.canvas.bind("<B3-Motion>", self._drag_pan)
            self.canvas.bind("<ButtonRelease-3>", self._end_pan)
            self.canvas.bind("<MouseWheel>", self._on_mousewheel)
            self.canvas.bind("<Button-4>", lambda event: self._zoom_at(event.x, event.y, 1.15))
            self.canvas.bind("<Button-5>", lambda event: self._zoom_at(event.x, event.y, 1 / 1.15))
            self.root.bind("<Return>", lambda _event: self.confirm())
            self.root.bind("<space>", lambda _event: self.confirm())
            self.root.bind("<r>", lambda _event: self.clear_selection())
            self.root.bind("<R>", lambda _event: self.clear_selection())
            self.root.bind("<f>", lambda _event: self.fit_view())
            self.root.bind("<F>", lambda _event: self.fit_view())
            self.root.bind("<s>", lambda _event: self.skip_current())
            self.root.bind("<S>", lambda _event: self.skip_current())
            self.root.bind("<Escape>", lambda _event: self.quit())

        def _get_image(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
            if path not in self.image_cache:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise RuntimeError(f"无法读取图片: {path}")
                status, canonical, reason = detector.canonicalize(image)
                if status != "ok" or canonical is None:
                    raise RuntimeError(f"图片尺寸不适合 HUD 预处理: {reason}")
                feature = detector.feature_map(canonical)
                self.image_cache[path] = (canonical, feature)
            return self.image_cache[path]

        def _load_task(self, index: int) -> None:
            if index >= len(self.tasks):
                self._finish()
                return
            self.index = index
            task = self.tasks[index]
            self.current_task = task
            self.selection = None
            self.drag_mode = None
            self.confirm_button.configure(state=tk.DISABLED)
            self.hint_label.configure(text="请先框选")

            if task.image_path != self.current_image_path:
                self.current_image_path = task.image_path
                self.canonical_bgr, self.feature = self._get_image(task.image_path)
                rgb = cv2.cvtColor(self.canonical_bgr, cv2.COLOR_BGR2RGB)
                self.pil_source = Image.fromarray(rgb)
                self.root.after_idle(self.fit_view)
            else:
                self._redraw()

            total = len(self.tasks)
            self.prompt_label.configure(
                text=(
                    f"{task.image_label} · {index + 1}/{total} · "
                    f"请框选 {task.anchor}：{task.description}"
                )
            )
            self._update_progress()
            self._update_status()

        def _update_progress(self) -> None:
            lines = ["进度:"]
            for i, task in enumerate(self.tasks):
                if i < self.index:
                    mark = "✓"
                elif i == self.index:
                    mark = "→"
                else:
                    mark = "·"
                lines.append(f"{mark} {task.variant}:{task.anchor}")
            self.progress_label.configure(text="\n".join(lines))

        def _update_status(self, note: str | None = None) -> None:
            parts = [f"缩放 {self.zoom:.2f}×"]
            if self.selection is not None and self.canonical_bgr is not None:
                h, w = self.canonical_bgr.shape[:2]
                x1, y1, x2, y2 = self.selection.as_ints(w, h)
                parts.append(f"选区 [{x1}, {y1}, {x2}, {y2}]")
                parts.append(f"尺寸 {x2 - x1}×{y2 - y1}")
            else:
                parts.append("未选择区域")
            if note:
                parts.append(note)
            self.status_label.configure(text="  |  ".join(parts))

        def _visible_image_size(self) -> tuple[int, int]:
            assert self.pil_source is not None
            return self.pil_source.size

        def fit_view(self) -> None:
            if self.pil_source is None:
                return
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            iw, ih = self.pil_source.size
            self.zoom = max(0.2, min(14.0, min(cw / iw, ch / ih) * 0.94))
            self.offset_x = (cw - iw * self.zoom) / 2.0
            self.offset_y = (ch - ih * self.zoom) / 2.0
            self._redraw()

        def _clamp_view(self) -> None:
            if self.pil_source is None:
                return
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            iw, ih = self.pil_source.size
            dw, dh = iw * self.zoom, ih * self.zoom
            margin = 48.0
            if dw <= cw:
                self.offset_x = (cw - dw) / 2.0
            else:
                self.offset_x = min(cw - margin, max(margin - dw, self.offset_x))
            if dh <= ch:
                self.offset_y = (ch - dh) / 2.0
            else:
                self.offset_y = min(ch - margin, max(margin - dh, self.offset_y))

        def _redraw(self) -> None:
            if self.pil_source is None:
                return
            self._clamp_view()
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            iw, ih = self.pil_source.size
            dw = max(1, int(round(iw * self.zoom)))
            dh = max(1, int(round(ih * self.zoom)))
            resample = Image.Resampling.NEAREST if self.zoom >= 1.0 else Image.Resampling.LANCZOS
            display = self.pil_source.resize((dw, dh), resample)
            self.photo = ImageTk.PhotoImage(display)
            self.canvas.delete("all")
            self.image_item = self.canvas.create_image(
                int(round(self.offset_x)),
                int(round(self.offset_y)),
                anchor=tk.NW,
                image=self.photo,
            )
            self.selection_item = None
            self._draw_selection_item()
            self._update_status()

        def _image_to_screen(self, x: float, y: float) -> tuple[float, float]:
            return self.offset_x + x * self.zoom, self.offset_y + y * self.zoom

        def _screen_to_image(self, sx: float, sy: float) -> tuple[float, float]:
            if self.canonical_bgr is None:
                return 0.0, 0.0
            h, w = self.canonical_bgr.shape[:2]
            x = (sx - self.offset_x) / max(self.zoom, 1e-6)
            y = (sy - self.offset_y) / max(self.zoom, 1e-6)
            return max(0.0, min(float(w), x)), max(0.0, min(float(h), y))

        def _draw_selection_item(self) -> None:
            if self.selection_item is not None:
                self.canvas.delete(self.selection_item)
            self.selection_item = None
            if self.selection is None:
                return
            x1, y1 = self._image_to_screen(self.selection.x1, self.selection.y1)
            x2, y2 = self._image_to_screen(self.selection.x2, self.selection.y2)
            self.selection_item = self.canvas.create_rectangle(
                x1, y1, x2, y2, outline=self.ACCENT, width=2
            )

        def _update_selection_item(self) -> None:
            if self.selection_item is not None and self.selection is not None:
                x1, y1 = self._image_to_screen(self.selection.x1, self.selection.y1)
                x2, y2 = self._image_to_screen(self.selection.x2, self.selection.y2)
                self.canvas.coords(self.selection_item, x1, y1, x2, y2)
            else:
                self._draw_selection_item()

        def _update_preview(self) -> None:
            self.preview_canvas.delete("all")
            if self.selection is None or self.canonical_bgr is None:
                self.preview_canvas.create_text(
                    118,
                    85,
                    text="还没有选区",
                    fill=self.MUTED,
                    font=("DejaVu Sans", 10),
                )
                self.preview_photo = None
                return

            h, w = self.canonical_bgr.shape[:2]
            x1, y1, x2, y2 = self.selection.as_ints(w, h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                self.preview_canvas.create_text(
                    118, 85, text="选区过小", fill=self.WARN, font=("DejaVu Sans", 10)
                )
                return

            crop = self.canonical_bgr[y1:y2, x1:x2]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(rgb)
            iw, ih = pil_crop.size
            scale = max(1, int(min(220 / max(iw, 1), 150 / max(ih, 1))))
            preview = pil_crop.resize((iw * scale, ih * scale), Image.Resampling.NEAREST)
            self.preview_photo = ImageTk.PhotoImage(preview)
            self.preview_canvas.create_image(
                118, 85, anchor=tk.CENTER, image=self.preview_photo
            )
            self.preview_canvas.create_rectangle(
                119 - preview.width / 2,
                85 - preview.height / 2,
                119 + preview.width / 2,
                85 + preview.height / 2,
                outline=self.ACCENT,
                width=1,
            )

        def _begin_select(self, event: tk.Event) -> None:
            if self.current_task is None:
                return
            ix, iy = self._screen_to_image(event.x, event.y)
            self.drag_mode = "select"
            self.select_start = (ix, iy)
            self.selection = Selection(ix, iy, ix, iy)
            self.confirm_button.configure(state=tk.DISABLED)
            self._update_selection_item()
            self._update_status()

        def _drag_select(self, event: tk.Event) -> None:
            if self.drag_mode != "select" or self.select_start is None:
                return
            ix, iy = self._screen_to_image(event.x, event.y)
            sx, sy = self.select_start
            self.selection = Selection.from_points(sx, sy, ix, iy)
            self._update_selection_item()
            self._update_status()

        def _end_select(self, event: tk.Event) -> None:
            if self.drag_mode != "select" or self.select_start is None:
                return
            ix, iy = self._screen_to_image(event.x, event.y)
            sx, sy = self.select_start
            selection = Selection.from_points(sx, sy, ix, iy)
            self.drag_mode = None
            self.select_start = None
            if selection.width < 2.0 or selection.height < 2.0:
                self.selection = None
                self.hint_label.configure(text="选区太小，请重新拖动")
                self.confirm_button.configure(state=tk.DISABLED)
                self._draw_selection_item()
                self._update_preview()
            else:
                self.selection = selection
                self.hint_label.configure(text="确认无误后按 Enter 或点击确认")
                self.confirm_button.configure(state=tk.NORMAL)
                self._draw_selection_item()
                self._update_preview()
            self._update_status()

        def _begin_pan(self, event: tk.Event) -> None:
            self.drag_mode = "pan"
            self.pan_start = (float(event.x), float(event.y))
            self.pan_origin = (self.offset_x, self.offset_y)

        def _drag_pan(self, event: tk.Event) -> None:
            if self.drag_mode != "pan" or self.pan_start is None or self.pan_origin is None:
                return
            dx = event.x - self.pan_start[0]
            dy = event.y - self.pan_start[1]
            self.offset_x = self.pan_origin[0] + dx
            self.offset_y = self.pan_origin[1] + dy
            self._clamp_view()
            self._redraw()

        def _end_pan(self, _event: tk.Event) -> None:
            if self.drag_mode == "pan":
                self.drag_mode = None

        def _on_mousewheel(self, event: tk.Event) -> None:
            delta = float(event.delta)
            if delta == 0:
                return
            steps = delta / 120.0 if abs(delta) >= 120 else delta
            self._zoom_at(event.x, event.y, 1.15 ** steps)

        def _zoom_at(self, sx: float, sy: float, factor: float) -> None:
            if self.pil_source is None:
                return
            old_zoom = self.zoom
            new_zoom = max(0.2, min(16.0, old_zoom * factor))
            if abs(new_zoom - old_zoom) < 1e-9:
                return
            ix = (sx - self.offset_x) / old_zoom
            iy = (sy - self.offset_y) / old_zoom
            self.zoom = new_zoom
            self.offset_x = sx - ix * new_zoom
            self.offset_y = sy - iy * new_zoom
            self._clamp_view()
            self._redraw()

        def _on_canvas_resize(self, _event: tk.Event) -> None:
            if self.pil_source is not None:
                self.root.after_idle(self._clamp_view)
                self.root.after_idle(self._redraw)

        def clear_selection(self) -> None:
            self.selection = None
            self.drag_mode = None
            self.select_start = None
            self.confirm_button.configure(state=tk.DISABLED)
            self.hint_label.configure(text="请重新框选")
            self._draw_selection_item()
            self._update_preview()
            self._update_status()

        def confirm(self) -> None:
            if self.current_task is None or self.canonical_bgr is None or self.feature is None:
                return
            if self.selection is None:
                self.root.bell()
                self.hint_label.configure(text="请先拖动左键框选当前图标")
                return

            h, w = self.canonical_bgr.shape[:2]
            x1, y1, x2, y2 = self.selection.as_ints(w, h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                self.root.bell()
                self.hint_label.configure(text="选区太小，请重新框选")
                return

            bbox = (x1, y1, x2, y2)
            try:
                template, _ = build_gradient_template(self.feature, bbox)
                raw_crop = self.canonical_bgr[y1:y2, x1:x2]
                template_path, metadata_path = save_selection(
                    out_dir=self.out_dir,
                    variant=self.current_task.variant,
                    image_path=self.current_task.image_path,
                    image_label=self.current_task.image_label,
                    image_ref=self.current_task.image_ref,
                    anchor=self.current_task.anchor,
                    bbox=bbox,
                    raw_crop=raw_crop,
                    template=template,
                )
            except Exception as exc:
                self.root.bell()
                self.hint_label.configure(text=f"保存失败: {exc}")
                return

            done_name = f"{self.current_task.variant}:{self.current_task.anchor}"
            self.completed.append(done_name)
            print(
                f"[saved] {done_name} bbox={bbox} -> {template_path} "
                f"(metadata: {metadata_path})"
            )
            self._load_task(self.index + 1)

        def skip_current(self) -> None:
            if self.current_task is None:
                return
            name = f"{self.current_task.variant}:{self.current_task.anchor}"
            self.skipped.append(name)
            print(f"[skipped] {name}")
            self._load_task(self.index + 1)

        def _finish(self) -> None:
            saved_text = "\n".join(self.completed) if self.completed else "（无）"
            skipped_text = "\n".join(self.skipped) if self.skipped else "（无）"
            message = (
                "模板框选完成。\n\n"
                f"保存目录:\n{self.out_dir}\n\n"
                f"已保存:\n{saved_text}\n\n"
                f"已跳过:\n{skipped_text}"
            )
            messagebox.showinfo("框选完成", message, parent=self.root)
            self.root.destroy()

        def quit(self) -> None:
            self.root.destroy()

    root = tk.Tk()
    app = TemplatePickerApp(root, tasks)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
