#!/usr/bin/env python3
"""
Gemini Watermark Remover — GUI
==============================
Drag images into the window to remove Gemini AI watermarks.

Algorithm: Reverse Alpha Blending
  original = (watermarked − α × 255) / (1 − α)

Based on: https://github.com/GargantuaX/gemini-watermark-remover (MIT)

Requirements:
    pip install customtkinter tkinterdnd2 pillow numpy
"""

import sys, os, threading, urllib.request
from pathlib import Path

# ── dependency check ─────────────────────────────────────────────────────────

def _check():
    missing = []
    for pkg, imp in [("customtkinter","customtkinter"),
                     ("tkinterdnd2","tkinterdnd2"),
                     ("pillow","PIL"),
                     ("numpy","numpy"),
]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("Missing packages. Run:")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)

_check()

import customtkinter as ctk
from tkinterdnd2 import TkinterDnD, DND_FILES
from PIL import Image, ImageTk
import numpy as np

# ── constants ─────────────────────────────────────────────────────────────────

MASK_DIR  = Path(__file__).parent / "gemini_masks"
MASK_URLS = {
    48: "https://cdn.jsdelivr.net/gh/GargantuaX/gemini-watermark-remover@main/src/assets/bg_48.png",
    96: "https://cdn.jsdelivr.net/gh/GargantuaX/gemini-watermark-remover@main/src/assets/bg_96.png",
}
MASK_PATHS = {48: MASK_DIR / "bg_48.png", 96: MASK_DIR / "bg_96.png"}
SUPPORTED  = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
MAX_ALPHA  = 0.999

PALETTE = {
    "bg":        "#0f0f13",
    "surface":   "#1a1a22",
    "border":    "#2e2e3e",
    "accent":    "#7c6af7",
    "accent_dim":"#4a3faa",
    "text":      "#e8e6ff",
    "subtext":   "#7a78a0",
    "success":   "#4ade80",
    "error":     "#f87171",
    "warning":   "#fbbf24",
}

# ── algorithm ─────────────────────────────────────────────────────────────────

def download_masks(log_fn=print):
    MASK_DIR.mkdir(exist_ok=True)
    for size, url in MASK_URLS.items():
        p = MASK_PATHS[size]
        if not p.exists():
            log_fn(f"Downloading {size}×{size} mask…")
            urllib.request.urlretrieve(url, p)

def load_alpha_maps():
    maps = {}
    for size in (48, 96):
        img  = Image.open(MASK_PATHS[size]).convert("RGBA")
        arr  = np.array(img, dtype=np.float32)
        maps[size] = np.max(arr[:, :, :3], axis=2) / 255.0
    return maps

def detect_cfg(w, h):
    size   = 96 if (w > 1024 and h > 1024) else 48
    margin = 64 if size == 96 else 32
    return size, w - margin - size, h - margin - size

def process_image(src: Path, alpha_maps: dict) -> Path:
    img  = Image.open(src)
    had_alpha = img.mode in ("RGBA", "LA", "PA")
    img  = img.convert("RGBA")
    arr  = np.array(img, dtype=np.float32)
    W, H = img.size
    s, x0, y0 = detect_cfg(W, H)
    region     = arr[y0:y0+s, x0:x0+s, :]
    a3         = np.clip(alpha_maps[s], 0, MAX_ALPHA)[:, :, np.newaxis]
    region[:, :, :3] = np.clip((region[:, :, :3] - a3*255) / (1-a3), 0, 255)
    arr[y0:y0+s, x0:x0+s, :] = region
    out_dir = src.parent / "no_watermark"
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / src.name
    result = Image.fromarray(arr.astype(np.uint8), "RGBA")
    if not had_alpha:
        result = result.convert("RGB")
    fmt = src.suffix.lower()
    if fmt in (".jpg", ".jpeg"):
        result.save(dst, "JPEG", quality=95, subsampling=0)
    elif fmt == ".webp":
        result.save(dst, "WEBP", lossless=True)
    else:
        result.save(dst, "PNG", compress_level=9, optimize=True)
    return dst

# ── GUI ───────────────────────────────────────────────────────────────────────

class App(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("Gemini Watermark Remover")
        self.geometry("620x680")
        self.minsize(500, 560)
        self.configure(bg=PALETTE["bg"])

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self._files: list[Path] = []
        self._alpha_maps = None
        self._busy = False

        self._build_ui()
        self._init_masks()

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # header
        hdr = ctk.CTkFrame(self, fg_color=PALETTE["surface"],
                           corner_radius=0, height=56)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.grid_propagate(False)
        ctk.CTkLabel(hdr, text="✦  Gemini Watermark Remover",
                     font=("Georgia", 17, "bold"),
                     text_color=PALETTE["text"]).place(relx=0.5, rely=0.5, anchor="center")

        # drop zone
        drop_outer = ctk.CTkFrame(self, fg_color=PALETTE["surface"],
                                  corner_radius=14, border_width=2,
                                  border_color=PALETTE["border"])
        drop_outer.grid(row=1, column=0, padx=20, pady=(18, 6), sticky="ew")
        drop_outer.grid_columnconfigure(0, weight=1)

        self.drop_label = ctk.CTkLabel(
            drop_outer,
            text="Drop images here\n\nor click  +  to browse",
            font=("Georgia", 14),
            text_color=PALETTE["subtext"],
            height=130,
        )
        self.drop_label.grid(row=0, column=0, padx=20, pady=4, sticky="ew")

        btn_row = ctk.CTkFrame(drop_outer, fg_color="transparent")
        btn_row.grid(row=1, column=0, pady=(0, 14))

        self.add_btn = ctk.CTkButton(
            btn_row, text="+ Add Files", width=130, height=34,
            fg_color=PALETTE["accent_dim"], hover_color=PALETTE["accent"],
            text_color=PALETTE["text"], font=("Helvetica", 12),
            corner_radius=8, command=self._browse)
        self.add_btn.pack(side="left", padx=6)

        self.clear_btn = ctk.CTkButton(
            btn_row, text="Clear", width=80, height=34,
            fg_color=PALETTE["border"], hover_color="#3a3a50",
            text_color=PALETTE["subtext"], font=("Helvetica", 12),
            corner_radius=8, command=self._clear)
        self.clear_btn.pack(side="left", padx=6)

        # wire up drag-and-drop on the whole window
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", self._on_drop)

        # file list
        list_frame = ctk.CTkFrame(self, fg_color=PALETTE["surface"],
                                  corner_radius=12)
        list_frame.grid(row=2, column=0, padx=20, pady=6, sticky="nsew")
        list_frame.grid_columnconfigure(0, weight=1)
        list_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(list_frame, text="Queue",
                     font=("Helvetica", 11, "bold"),
                     text_color=PALETTE["subtext"]).grid(
            row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        self.file_box = ctk.CTkScrollableFrame(
            list_frame, fg_color=PALETTE["bg"],
            corner_radius=8, scrollbar_button_color=PALETTE["border"])
        self.file_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0,10))
        self.file_box.grid_columnconfigure(0, weight=1)

        self._empty_label = ctk.CTkLabel(
            self.file_box, text="No files yet",
            text_color=PALETTE["subtext"], font=("Helvetica", 12))
        self._empty_label.grid(row=0, column=0, pady=30)

        # log
        log_frame = ctk.CTkFrame(self, fg_color=PALETTE["surface"],
                                 corner_radius=12, height=110)
        log_frame.grid(row=3, column=0, padx=20, pady=6, sticky="ew")
        log_frame.grid_propagate(False)
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(log_frame, text="Log",
                     font=("Helvetica", 11, "bold"),
                     text_color=PALETTE["subtext"]).grid(
            row=0, column=0, sticky="w", padx=14, pady=(8, 2))

        self.log_box = ctk.CTkTextbox(
            log_frame, fg_color=PALETTE["bg"],
            text_color=PALETTE["subtext"], font=("Courier", 11),
            corner_radius=8, state="disabled", wrap="word")
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0,10))

        # bottom bar
        bar = ctk.CTkFrame(self, fg_color=PALETTE["surface"],
                           corner_radius=0, height=60)
        bar.grid(row=4, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(0, weight=1)

        self.progress = ctk.CTkProgressBar(
            bar, fg_color=PALETTE["border"],
            progress_color=PALETTE["accent"], height=6, corner_radius=3)
        self.progress.set(0)
        self.progress.grid(row=0, column=0, columnspan=2,
                           sticky="ew", padx=16, pady=(10, 4))

        self.run_btn = ctk.CTkButton(
            bar, text="Remove Watermarks", width=200, height=34,
            fg_color=PALETTE["accent"], hover_color=PALETTE["accent_dim"],
            text_color="#ffffff", font=("Helvetica", 13, "bold"),
            corner_radius=8, command=self._run)
        self.run_btn.grid(row=1, column=0, pady=(0, 10))

    # ── mask init ─────────────────────────────────────────────────────────────

    def _init_masks(self):
        self._log("Checking watermark masks…")
        def _worker():
            try:
                download_masks(self._log)
                self._alpha_maps = load_alpha_maps()
                self._log("Ready.", color=PALETTE["success"])
            except Exception as e:
                self._log(f"Mask error: {e}", color=PALETTE["error"])
        threading.Thread(target=_worker, daemon=True).start()

    # ── file management ───────────────────────────────────────────────────────

    def _on_drop(self, event):
        # tkinterdnd2 gives us a space-separated string; braces for paths with spaces
        raw = event.data.strip()
        paths = self.tk.splitlist(raw)
        added = 0
        for p in paths:
            path = Path(p)
            if path.is_dir():
                for child in path.rglob("*"):
                    if child.suffix.lower() in SUPPORTED:
                        added += self._add_file(child)
            else:
                added += self._add_file(path)
        if added:
            self._refresh_list()
            self._log(f"Added {added} file(s).")

    def _browse(self):
        from tkinter import filedialog
        files = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tiff *.tif"),
                       ("All", "*.*")])
        added = sum(self._add_file(Path(f)) for f in files)
        if added:
            self._refresh_list()
            self._log(f"Added {added} file(s).")

    def _add_file(self, path: Path) -> int:
        if path.suffix.lower() not in SUPPORTED:
            return 0
        if path not in self._files:
            self._files.append(path)
            return 1
        return 0

    def _clear(self):
        self._files.clear()
        self._refresh_list()
        self.progress.set(0)

    def _refresh_list(self):
        for w in self.file_box.winfo_children():
            w.destroy()
        if not self._files:
            self._empty_label = ctk.CTkLabel(
                self.file_box, text="No files yet",
                text_color=PALETTE["subtext"], font=("Helvetica", 12))
            self._empty_label.grid(row=0, column=0, pady=30)
            return
        for i, p in enumerate(self._files):
            row = ctk.CTkFrame(self.file_box, fg_color="transparent")
            row.grid(row=i, column=0, sticky="ew", pady=1)
            row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(row, text="▸", text_color=PALETTE["accent"],
                         font=("Courier", 11), width=18).grid(row=0, column=0, padx=(4,2))
            ctk.CTkLabel(row, text=p.name, text_color=PALETTE["text"],
                         font=("Helvetica", 11), anchor="w").grid(row=0, column=1, sticky="w")
            ctk.CTkLabel(row, text=str(p.parent), text_color=PALETTE["subtext"],
                         font=("Helvetica", 9), anchor="w").grid(row=1, column=1, sticky="w", pady=(0,2))

    # ── processing ────────────────────────────────────────────────────────────

    def _run(self):
        if self._busy:
            return
        if not self._files:
            self._log("No files in queue.", color=PALETTE["warning"])
            return
        if not self._alpha_maps:
            self._log("Masks not ready yet — please wait.", color=PALETTE["warning"])
            return
        self._busy = True
        self.run_btn.configure(state="disabled", text="Processing…")
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        total = len(self._files)
        ok = 0
        for i, path in enumerate(self._files):
            self._log(f"[{i+1}/{total}] {path.name}")
            try:
                dst = process_image(path, self._alpha_maps)
                self._log(f"  → {dst.name}", color=PALETTE["success"])
                ok += 1
            except Exception as e:
                self._log(f"  ✗ {e}", color=PALETTE["error"])
            self.after(0, self.progress.set, (i+1)/total)

        self._log(f"\nDone — {ok}/{total} processed.", color=PALETTE["success"])
        self.after(0, self._finish)

    def _finish(self):
        self._busy = False
        self.run_btn.configure(state="normal", text="Remove Watermarks")

    # ── logging ───────────────────────────────────────────────────────────────

    def _log(self, msg: str, color: str = None):
        def _do():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(0, _do)


# ── entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()
