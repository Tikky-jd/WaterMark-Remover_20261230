# -*- coding: utf-8 -*-
"""
去水印小工具 —— 框选水印区域，LaMa AI 内容识别填充（默认）/ OpenCV 快速模式，原路径覆盖原图。
流程：选择一张/多张图片 -> 鼠标拖拽框选水印 -> 点击「处理水印」-> 覆盖原图（默认自动备份）。
"""

import os
import sys
import shutil
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageTk

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
FILE_TYPES = [("图片文件", " ".join("*" + e for e in SUPPORTED_EXTS)), ("所有文件", "*.*")]
BACKUP_DIRNAME = "_watermark_backup"


def app_dir():
    """兼容源码运行与 PyInstaller 打包后（onefile 解压到 _MEIPASS）的资源定位。"""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


MODEL_PATH = os.path.join(app_dir(), "models", "lama_fp32.onnx")
_LAMA_SESS = None


# ---------------------------------------------------------------------------
# 核心图像处理（与界面解耦，便于单独测试）
# ---------------------------------------------------------------------------

def imread_unicode(path):
    """支持中文路径读取，保留 alpha 通道。返回 BGR 或 BGRA ndarray。"""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise IOError("无法读取文件：%s" % path)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError("无法解码图片（格式可能不受支持）：%s" % path)
    return img


def imwrite_unicode(path, img):
    """支持中文路径写回，按扩展名设置合理编码质量。"""
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        ext = ".png"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError("编码图片失败：%s" % path)
    buf.tofile(path)


def build_mask(shape, rects, expand=2):
    """根据一组 (x0,y0,x1,y1) 矩形构造 inpaint mask（0/255）。"""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        x0 = max(0, min(w, int(x0) - int(expand)))
        y0 = max(0, min(h, int(y0) - int(expand)))
        x1 = max(0, min(w, int(x1) + int(expand)))
        y1 = max(0, min(h, int(y1) + int(expand)))
        if x1 > x0 and y1 > y0:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    return mask


def inpaint_regions(img, rects, radius=3, method="telea", expand=2):
    """
    对给定矩形区域做内容识别填充。
    支持 3 通道 BGR 与 4 通道 BGRA（alpha 通道原样保留）。
    """
    flags = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    mask = build_mask(img.shape, rects, expand)
    if not np.any(mask):
        return img.copy()
    if img.ndim == 2:
        return cv2.inpaint(img, mask, int(radius), flags)
    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        filled = cv2.inpaint(bgr, mask, int(radius), flags)
        return np.dstack([filled, alpha])
    return cv2.inpaint(img, mask, int(radius), flags)


def get_lama_session():
    """懒加载 LaMa ONNX 推理会话（单例，首次使用时加载约 1~2 秒）。"""
    global _LAMA_SESS
    if _LAMA_SESS is None:
        if not os.path.isfile(MODEL_PATH):
            raise IOError("找不到 LaMa 模型文件：%s" % MODEL_PATH)
        import onnxruntime as ort
        opts = ort.SessionOptions()
        _LAMA_SESS = ort.InferenceSession(MODEL_PATH, sess_options=opts,
                                          providers=["CPUExecutionProvider"])
    return _LAMA_SESS


def lama_inpaint_single(bgr, rect, expand=3):
    """对单个矩形框做 LaMa 生成式修复（局部裁剪 -> 512 推理 -> 羽化贴回）。"""
    sess = get_lama_session()
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = rect
    x0 = max(0, min(w, int(x0) - int(expand)))
    y0 = max(0, min(h, int(y0) - int(expand)))
    x1 = max(0, min(w, int(x1) + int(expand)))
    y1 = max(0, min(h, int(y1) + int(expand)))
    if x1 <= x0 or y1 <= y0:
        return bgr.copy()

    # 围绕选框裁一块足够大的正方形上下文（给模型提供周围纹理）
    bw, bh = x1 - x0, y1 - y0
    pad = min(int(max(bw, bh) * 1.2) + 64, 480)
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    side = max(cx1 - cx0, cy1 - cy0)
    if cx1 - cx0 < side:
        cx0 = max(0, cx1 - side)
    if cy1 - cy0 < side:
        cy0 = max(0, cy1 - side)

    roi = bgr[cy0:cy1, cx0:cx1]
    mroi = np.zeros(roi.shape[:2], dtype=np.uint8)
    mroi[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = 255
    rh, rw = roi.shape[:2]

    inp = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_CUBIC)
    m_in = cv2.resize(mroi, (512, 512), interpolation=cv2.INTER_NEAREST)
    inp_rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp_chw = np.transpose(inp_rgb, (2, 0, 1))[None, ...]
    m_chw = ((m_in > 0).astype(np.float32))[None, None, ...]
    out = sess.run(None, {"image": inp_chw, "mask": m_chw})[0][0]
    out = np.transpose(out, (1, 2, 0))
    if out.max() <= 1.5:
        out = out * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (rw, rh), interpolation=cv2.INTER_CUBIC)

    alpha = cv2.GaussianBlur((mroi > 0).astype(np.float32), (0, 0), 2.0)[:, :, None]
    blended = (roi.astype(np.float32) * (1 - alpha) +
               out_bgr.astype(np.float32) * alpha).astype(np.uint8)
    res = bgr.copy()
    res[cy0:cy1, cx0:cx1] = blended
    return res


def lama_inpaint(img, rects, expand=3):
    """LaMa 批量修复：逐框独立推理，支持 BGR / BGRA（alpha 原样保留）。"""
    if img.ndim == 2:
        return lama_inpaint_single(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), rects[0], expand)[:, :, 0]
    has_alpha = (img.ndim == 3 and img.shape[2] == 4)
    work = img[:, :, :3].copy() if has_alpha else img.copy()
    for rect in rects:
        work = lama_inpaint_single(work, rect, expand)
    if has_alpha:
        return np.dstack([work, img[:, :, 3]])
    return work


def remove_watermark(img, rects, method="lama", radius=3, expand=None):
    """统一入口：method='lama' 用生成式修复；'telea'/'ns' 用 OpenCV 快速模式。"""
    if method == "lama":
        return lama_inpaint(img, rects, expand=3 if expand is None else expand)
    return inpaint_regions(img, rects, radius=radius, method=method,
                           expand=2 if expand is None else expand)


def backup_file(path):
    """把原图备份到同目录的 _watermark_backup 文件夹，避免覆盖冲突。"""
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), BACKUP_DIRNAME)
    os.makedirs(folder, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(path))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(folder, "%s_%s%s" % (base, stamp, ext))
    idx = 1
    while os.path.exists(dst):
        dst = os.path.join(folder, "%s_%s_%d%s" % (base, stamp, idx, ext))
        idx += 1
    shutil.copy2(path, dst)
    return dst


# ---------------------------------------------------------------------------
# 图形界面
# ---------------------------------------------------------------------------

class WatermarkRemoverApp:
    def __init__(self, root):
        self.root = root
        self.root.title("去水印小工具  ·  框选 + 内容识别填充")
        self.root.geometry("1120x760")
        self.root.minsize(880, 620)
        self.root.configure(bg="#f4f6f9")

        self.files = []                 # 图片路径列表
        self.current_index = -1
        self.boxes = {}                 # path -> [(x0,y0,x1,y1), ...] 原图坐标
        self.photo = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.drag_start = None
        self.drag_rect = None
        self.busy = False
        self.preview_original = False

        self._build_ui()
        self._bind_events()

    # ---------- 界面搭建 ----------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except Exception:
            pass

        # 顶部标题条
        header = tk.Frame(self.root, bg="#1f2a44", height=54)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="去水印小工具", fg="white", bg="#1f2a44",
                 font=("Microsoft YaHei UI", 15, "bold")).pack(side="left", padx=18)
        tk.Label(header, text="框选水印 → AI 内容识别填充 → 原位置替换原图",
                 fg="#aebbd4", bg="#1f2a44", font=("Microsoft YaHei UI", 9)).pack(side="left", pady=4)

        # 主体左右分栏
        body = tk.Frame(self.root, bg="#f4f6f9")
        body.pack(fill="both", expand=True, padx=12, pady=10)

        # 左栏：文件列表
        left = tk.Frame(body, bg="#ffffff", width=250, bd=1, relief="solid",
                        highlightbackground="#dfe4ec")
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        bar = tk.Frame(left, bg="#ffffff")
        bar.pack(fill="x", padx=8, pady=8)
        ttk.Button(bar, text="添加图片", command=self.add_files).pack(side="left")
        ttk.Button(bar, text="移除", command=self.remove_selected, width=6).pack(side="left", padx=4)

        self.listbox = tk.Listbox(left, selectmode="extended", activestyle="none",
                                  font=("Microsoft YaHei UI", 9), bd=0,
                                  highlightthickness=0, bg="#ffffff", fg="#26324a")
        self.listbox.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        self.count_var = tk.StringVar(value="未选择图片")
        tk.Label(left, textvariable=self.count_var, fg="#66738c", bg="#ffffff",
                 font=("Microsoft YaHei UI", 8), anchor="w").pack(fill="x", padx=10, pady=(0, 8))

        # 右栏：画布 + 控制区
        right = tk.Frame(body, bg="#f4f6f9")
        right.pack(side="left", fill="both", expand=True)

        # 画布容器
        canvas_wrap = tk.Frame(right, bg="#e9edf3", bd=1, relief="solid",
                               highlightbackground="#d8dee8")
        canvas_wrap.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_wrap, bg="#e9edf3", highlightthickness=0,
                                cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(20, 20, anchor="nw", fill="#8b97ad",
                                text="先添加图片，然后在图上按住鼠标左键拖拽框选水印区域",
                                font=("Microsoft YaHei UI", 10), tags="hint")

        # 导航条
        nav = tk.Frame(right, bg="#f4f6f9")
        nav.pack(fill="x", pady=(8, 0))
        ttk.Button(nav, text="◀ 上一张", command=self.prev_image, width=10).pack(side="left")
        self.nav_var = tk.StringVar(value="")
        tk.Label(nav, textvariable=self.nav_var, bg="#f4f6f9", fg="#26324a",
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=8)
        ttk.Button(nav, text="下一张 ▶", command=self.next_image, width=10).pack(side="left")
        ttk.Button(nav, text="清空本图框选", command=self.clear_boxes, width=14).pack(side="right")
        ttk.Button(nav, text="撤销上一框", command=self.undo_box, width=12).pack(side="right", padx=6)
        self.orig_btn = ttk.Button(nav, text="预览原图", command=self.toggle_original, width=10)
        self.orig_btn.pack(side="right", padx=6)

        # 参数与执行区
        ctrl = tk.LabelFrame(right, text="修复参数与执行", bg="#ffffff", fg="#26324a",
                             font=("Microsoft YaHei UI", 9, "bold"), padx=10, pady=8)
        ctrl.pack(fill="x", pady=(8, 0))

        row1 = tk.Frame(ctrl, bg="#ffffff")
        row1.pack(fill="x", pady=(0, 6))
        tk.Label(row1, text="修复引擎：", bg="#ffffff", font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.method_var = tk.StringVar(value="AI 内容识别填充 (LaMa，推荐)")
        self.method_combo = ttk.Combobox(row1, textvariable=self.method_var, width=28, state="readonly",
                                         values=["AI 内容识别填充 (LaMa，推荐)",
                                                 "快速扩散 (Telea)",
                                                 "快速扩散 (Navier-Stokes)"])
        self.method_combo.pack(side="left")
        self.method_combo.current(0)
        self.method_combo.bind("<<ComboboxSelected>>", self._on_method_change)

        self.radius_label = tk.Label(row1, text="  填充半径：", bg="#ffffff", font=("Microsoft YaHei UI", 9))
        self.radius_label.pack(side="left", padx=(14, 0))
        self.radius_var = tk.IntVar(value=3)
        self.radius_spin = ttk.Spinbox(row1, from_=1, to=20, width=4, textvariable=self.radius_var)
        self.radius_spin.pack(side="left")

        tk.Label(row1, text="  边缘扩张(px)：", bg="#ffffff", font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(14, 0))
        self.expand_var = tk.IntVar(value=3)
        ttk.Spinbox(row1, from_=0, to=15, width=4, textvariable=self.expand_var).pack(side="left")
        self._on_method_change()

        row2 = tk.Frame(ctrl, bg="#ffffff")
        row2.pack(fill="x")
        self.backup_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2, text="处理前自动备份原图（推荐）", variable=self.backup_var,
                       bg="#ffffff", font=("Microsoft YaHei UI", 9),
                       activebackground="#ffffff").pack(side="left")
        self.apply_all_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row2, text="把当前框选套用到全部图片", variable=self.apply_all_var,
                       bg="#ffffff", font=("Microsoft YaHei UI", 9),
                       activebackground="#ffffff").pack(side="left", padx=16)

        self.run_btn = tk.Button(ctrl, text="处理水印", command=self.process,
                                 bg="#e53935", fg="white", activebackground="#c62828",
                                 activeforeground="white", relief="flat", padx=26, pady=6,
                                 font=("Microsoft YaHei UI", 10, "bold"), cursor="hand2")
        self.run_btn.pack(side="right")

        # 状态栏
        self.status_var = tk.StringVar(value="就绪：添加图片后，在图上拖拽框选要去除的水印")
        status = tk.Label(self.root, textvariable=self.status_var, bg="#e9edf3", fg="#55637d",
                          anchor="w", font=("Microsoft YaHei UI", 8), padx=12, pady=4)
        status.pack(fill="x", side="bottom")

    def _bind_events(self):
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.root.bind("<Delete>", lambda e: self.clear_boxes())
        self.root.bind("<Control-z>", lambda e: self.undo_box())
        self.root.bind("<Return>", lambda e: self.process())

    # ---------- 文件管理 ----------
    def add_files(self):
        paths = filedialog.askopenfilename(
            title="选择一张或多张图片", multiple=True, filetypes=FILE_TYPES)
        if not paths:
            return
        added = 0
        for p in paths:
            if os.path.isfile(p) and p not in self.files:
                self.files.append(p)
                self.listbox.insert("end", os.path.basename(p))
                added += 1
        if added:
            if self.current_index < 0:
                self.current_index = 0
                self.listbox.selection_set(0)
                self.show_current()
            self._update_labels()
            self.status("已添加 %d 张图片" % added)

    def remove_selected(self):
        sel = list(self.listbox.curselection())
        if not sel:
            return
        for i in sorted(sel, reverse=True):
            p = self.files.pop(i)
            self.boxes.pop(p, None)
            self.listbox.delete(i)
        if not self.files:
            self.current_index = -1
            self._clear_canvas()
        elif self.current_index >= len(self.files):
            self.current_index = len(self.files) - 1
            self.listbox.selection_set(self.current_index)
            self.show_current()
        self._update_labels()

    def on_list_select(self, event):
        sel = self.listbox.curselection()
        if sel:
            self.current_index = sel[0]
            self.show_current()
            self._update_labels()

    def prev_image(self):
        if not self.files:
            return
        self.current_index = (self.current_index - 1) % len(self.files)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(self.current_index)
        self.listbox.see(self.current_index)
        self.show_current()
        self._update_labels()

    def next_image(self):
        if not self.files:
            return
        self.current_index = (self.current_index + 1) % len(self.files)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(self.current_index)
        self.listbox.see(self.current_index)
        self.show_current()
        self._update_labels()

    def _update_labels(self):
        n = len(self.files)
        total_boxes = sum(len(v) for v in self.boxes.values())
        self.count_var.set("共 %d 张图片 · 已框选 %d 处" % (n, total_boxes))
        if n:
            self.nav_var.set("第 %d / %d 张" % (self.current_index + 1, n))
        else:
            self.nav_var.set("")
        if self.current_index >= 0:
            p = self.files[self.current_index]
            self.status("当前：%s  |  本图框选 %d 处" % (os.path.basename(p), len(self.boxes.get(p, []))))

    # ---------- 画布绘制 ----------
    def _clear_canvas(self):
        self.canvas.delete("all")
        self.photo = None

    def show_current(self):
        if self.current_index < 0 or self.current_index >= len(self.files):
            self._clear_canvas()
            return
        path = self.files[self.current_index]
        try:
            bgr = imread_unicode(path)
        except Exception as e:
            self.status("读取失败：%s" % e)
            return
        h, w = bgr.shape[:2]
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        scale = min(cw / w, ch / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        self.scale = scale
        self.offset = ((cw - new_w) // 2, (ch - new_h) // 2)

        rgb = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((new_w, new_h), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil)

        self.canvas.delete("all")
        ox, oy = self.offset
        self.canvas.create_image(ox, oy, anchor="nw", image=self.photo, tags="bg")
        self._draw_boxes()
        self._update_labels()

    def _draw_boxes(self):
        self.canvas.delete("box")
        if self.current_index < 0:
            return
        path = self.files[self.current_index]
        ox, oy = self.offset
        s = self.scale
        for idx, (x0, y0, x1, y1) in enumerate(self.boxes.get(path, []), 1):
            sx0, sy0 = ox + x0 * s, oy + y0 * s
            sx1, sy1 = ox + x1 * s, oy + y1 * s
            self.canvas.create_rectangle(sx0, sy0, sx1, sy1, outline="#e53935",
                                         fill="#e53935", stipple="gray50", width=2, tags="box")
            self.canvas.create_text(sx0 + 4, sy0 + 2, anchor="nw", text=str(idx),
                                    fill="white", font=("Microsoft YaHei UI", 8, "bold"),
                                    tags="box")

    def _canvas_to_img(self, cx, cy):
        ox, oy = self.offset
        return ((cx - ox) / self.scale, (cy - oy) / self.scale)

    def _clamp_rect(self, a, b):
        if self.current_index < 0:
            return None
        path = self.files[self.current_index]
        h, w = imread_unicode(path).shape[:2]
        x0, y0 = self._canvas_to_img(*a)
        x1, y1 = self._canvas_to_img(*b)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x0 = max(0, min(w, int(round(x0))))
        y0 = max(0, min(h, int(round(y0))))
        x1 = max(0, min(w, int(round(x1))))
        y1 = max(0, min(h, int(round(y1))))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        return (x0, y0, x1, y1)

    def on_press(self, event):
        if self.busy or self.current_index < 0:
            return
        self.drag_start = (event.x, event.y)
        self.drag_rect = None

    def on_drag(self, event):
        if self.drag_start is None:
            return
        self.canvas.delete("drag")
        self.drag_rect = (self.drag_start[0], self.drag_start[1], event.x, event.y)
        self.canvas.create_rectangle(*self.drag_rect, outline="#ff5252",
                                     fill="#ff5252", stipple="gray50", width=2, tags="drag")

    def on_release(self, event):
        if self.drag_start is None:
            return
        self.canvas.delete("drag")
        rect = self._clamp_rect(self.drag_start, (event.x, event.y))
        self.drag_start = None
        if rect and self.current_index >= 0:
            path = self.files[self.current_index]
            self.boxes.setdefault(path, []).append(rect)
            self._draw_boxes()
            self._update_labels()

    def on_right_click(self, event):
        """右键点击某个框可删除该框。"""
        if self.current_index < 0:
            return
        path = self.files[self.current_index]
        rects = self.boxes.get(path, [])
        ox, oy = self.offset
        s = self.scale
        for i, (x0, y0, x1, y1) in enumerate(rects):
            if (ox + x0 * s <= event.x <= ox + x1 * s and
                    oy + y0 * s <= event.y <= oy + y1 * s):
                rects.pop(i)
                self._draw_boxes()
                self._update_labels()
                return

    def on_canvas_resize(self, event):
        if self.current_index >= 0:
            self.show_current()

    def clear_boxes(self):
        if self.current_index < 0:
            return
        path = self.files[self.current_index]
        self.boxes.pop(path, None)
        self._draw_boxes()
        self._update_labels()

    def undo_box(self):
        if self.current_index < 0:
            return
        path = self.files[self.current_index]
        rects = self.boxes.get(path, [])
        if rects:
            rects.pop()
            self._draw_boxes()
            self._update_labels()

    def toggle_original(self):
        """点一次隐藏框看原图，再点一次恢复框选显示。"""
        self.preview_original = not self.preview_original
        if self.preview_original:
            self.canvas.delete("box")
            self.orig_btn.config(text="显示框选")
        else:
            self._draw_boxes()
            self.orig_btn.config(text="预览原图")

    def _on_method_change(self, event=None):
        """LaMa 不需要填充半径，仅在快速扩散模式下启用该参数。"""
        text = self.method_var.get()
        is_lama = "LaMa" in text
        state = "disabled" if is_lama else "normal"
        self.radius_spin.config(state=state)
        self.radius_label.config(fg="#9aa5b8" if is_lama else "#26324a")

    # ---------- 执行处理 ----------
    def process(self):
        if self.busy:
            return
        if not self.files:
            messagebox.showinfo("提示", "请先添加图片")
            return

        method_text = self.method_var.get()
        if "LaMa" in method_text:
            method = "lama"
        elif "Navier" in method_text:
            method = "ns"
        else:
            method = "telea"
        radius = self.radius_var.get()
        expand = self.expand_var.get()
        backup = self.backup_var.get()
        apply_all = self.apply_all_var.get()

        if apply_all:
            cur_boxes = self.boxes.get(self.files[self.current_index], [])
            if not cur_boxes:
                messagebox.showwarning("提示", "当前图片还没有框选水印区域")
                return
            targets = [(p, list(cur_boxes)) for p in self.files]
        else:
            targets = [(p, list(b)) for p, b in self.boxes.items() if b]
            if not targets:
                messagebox.showwarning("提示", "请先在图片上拖拽框选要去除的水印区域")
                return

        msg = "将用「%s」处理 %d 张图片，直接替换原文件。" % (method_text, len(targets))
        if method == "lama":
            msg += "\n（首次使用需加载约 200MB 的 AI 模型，每张约 2~5 秒）"
        if backup:
            msg += "\n原图会自动备份到各图片目录的 _%s 文件夹。" % BACKUP_DIRNAME
        msg += "\n\n确认开始？"
        if not messagebox.askyesno("确认处理水印", msg):
            return

        self.busy = True
        self.run_btn.config(state="disabled", text="处理中...")
        self.status("正在处理 %d 张图片（%s）..." % (len(targets), "AI 模型加载中" if method == "lama" else "快速模式"))

        def worker():
            done, failed = [], []
            total = len(targets)
            for i, (path, rects) in enumerate(targets, 1):
                self.root.after(0, lambda i=i, p=path: self.status(
                    "正在处理 %d/%d：%s" % (i, total, os.path.basename(p))))
                try:
                    if backup:
                        backup_file(path)
                    img = imread_unicode(path)
                    out = remove_watermark(img, rects, method=method, radius=radius, expand=expand)
                    imwrite_unicode(path, out)
                    done.append(path)
                except Exception as e:
                    failed.append((path, str(e)))
            self.root.after(0, lambda: self._on_done(done, failed, backup))

        threading.Thread(target=worker, daemon=True).start()

    def _on_done(self, done, failed, backup):
        self.busy = False
        self.run_btn.config(state="normal", text="处理水印")
        for p in done:
            self.boxes.pop(p, None)
        self.preview_original = False
        self.orig_btn.config(text="预览原图")
        self.show_current()
        if failed:
            detail = "\n".join("%s：%s" % (os.path.basename(p), e) for p, e in failed)
            messagebox.showerror("部分处理失败", "成功 %d 张，失败 %d 张：\n\n%s" % (len(done), len(failed), detail))
            self.status("完成：成功 %d 张，失败 %d 张" % (len(done), len(failed)))
        else:
            tip = "已处理并替换 %d 张原图" % len(done)
            if backup:
                tip += "（原图已备份）"
            self.status(tip)
            messagebox.showinfo("处理完成", tip)

    def status(self, text):
        self.status_var.set(text)


def main():
    # 打包自检：python watermark_tool.py --selftest
    # 验证内嵌模型能加载并完成一次推理，结果写到 exe 同目录的 _selftest.txt
    if "--selftest" in sys.argv:
        try:
            img = np.full((128, 128, 3), [130, 160, 200], dtype=np.uint8)
            cv2.putText(img, "WM", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 3, cv2.LINE_AA)
            out = lama_inpaint(img, [(10, 45, 115, 90)], expand=3)
            base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else app_dir()
            with open(os.path.join(base, "_selftest.txt"), "w", encoding="utf-8") as f:
                f.write("OK model=%s shape=%s\n" % (MODEL_PATH, out.shape))
        except Exception as e:
            base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else app_dir()
            with open(os.path.join(base, "_selftest.txt"), "w", encoding="utf-8") as f:
                f.write("FAIL %s\n" % e)
        return
    root = tk.Tk()
    WatermarkRemoverApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
