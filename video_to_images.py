import argparse
import json
from collections import OrderedDict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk


class KeyframeROIApp:

    def __init__(self, root: tk.Tk, initial_video_dir: Path | None = None):
        self.root = root
        self.root.title("MP4 Key Frame ROI Extractor")
        self.root.geometry("1320x860")

        # Video & playback state
        self.video_dir: Path | None = None
        self.video_files: list[Path] = []
        self.current_video_path: Path | None = None
        self.cap: cv2.VideoCapture | None = None
        self.decoder_pos: int = 0  # Index of next frame that cap.read() would return
        self.total_frames: int = 0
        self.fps: float = 30.0
        self.raw_w: int = 0
        self.raw_h: int = 0
        self.orig_w: int = 0  # Effective dimensions after rotation
        self.orig_h: int = 0
        self.rotation_deg: int = 0  # One of {0, 90, 180, 270}
        self.current_frame_idx: int = 0
        self.current_raw_frame_bgr = None
        self.current_frame_bgr = None

        # Step coalescing state for smooth fast stepping / key-hold
        self._pending_step_delta: int = 0
        self._step_after_id: str | None = None
        self._is_seeking: bool = False

        # Recently decoded frames, so stepping backward avoids a GOP seek per frame
        self._frame_cache: OrderedDict[int, object] = OrderedDict()
        self._cache_max_frames = 48
        self._back_block = 24

        # Canvas scaling state (display <-> rotated frame coordinates)
        self.canvas_w: int = 860
        self.canvas_h: int = 540
        self.disp_w: int = 860
        self.disp_h: int = 540
        self.offset_x: int = 0
        self.offset_y: int = 0
        self.scale: float = 1.0  # frame_pixels / disp_pixels
        self.photo_image = None

        # ROI state (in rotated frame pixel coordinates)
        self.roi_w: int = 320
        self.roi_h: int = 240
        self.roi_x: int = 100
        self.roi_y: int = 100
        self.dragging_roi: bool = False
        self.drag_start_orig = (0, 0)
        self.roi_start_pos = (0, 0)

        # Key frames: dict[frame_idx, dict(x, y, w, h, rotation_deg)]
        self.keyframes: dict[int, dict[str, int]] = {}
        # Maps listbox row index -> frame_idx (for single-frame rows) or None (for pair summary rows)
        self._listbox_frame_map: list[int | None] = []

        # Tkinter control variables
        self.folder_var = tk.StringVar(value="No folder selected")
        self.video_var = tk.StringVar(value="")
        self.step_var = tk.IntVar(value=10)
        self.roi_w_var = tk.IntVar(value=320)
        self.roi_h_var = tk.IntVar(value=240)
        self.rotation_var = tk.StringVar(value="Rotation: 0°")
        self.next_role_var = tk.StringVar(value="Next Flag Role: START")
        self.pairs_summary_var = tk.StringVar(value="Pairs: None")
        self.downsample_var = tk.IntVar(value=1)
        self.frame_info_var = tk.StringVar(value="Frame: 0 / 0")
        self.status_var = tk.StringVar(value="Select a folder containing .mp4 files to begin.")

        self._build_ui()
        self._bind_events()

        if initial_video_dir is not None:
            self.load_folder(initial_video_dir)

    @staticmethod
    def _rotate_frame(frame_bgr, rotation_deg: int):
        deg = rotation_deg % 360
        if deg == 90:
            return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(frame_bgr, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame_bgr

    def _update_effective_dimensions(self):
        deg = self.rotation_deg % 360
        if deg in (90, 270):
            self.orig_w = self.raw_h
            self.orig_h = self.raw_w
        else:
            self.orig_w = self.raw_w
            self.orig_h = self.raw_h
        self.rotation_var.set(f"Rotation: {deg}°")

    def _update_next_role_label(self):
        count = len(self.keyframes)
        role = "START" if count % 2 == 0 else "STOP"
        self.next_role_var.set(f"Next Flag Role: {role} (Flagged: {count})")

    def _build_ui(self):
        top_bar = ttk.Frame(self.root, padding=8)
        top_bar.pack(fill=tk.X)

        ttk.Button(top_bar, text="Select MP4 Folder", command=self.select_folder).pack(side=tk.LEFT)
        ttk.Label(top_bar, textvariable=self.folder_var, width=42).pack(side=tk.LEFT, padx=8)

        ttk.Label(top_bar, text="Video:").pack(side=tk.LEFT, padx=(8, 4))
        self.video_combo = ttk.Combobox(top_bar, textvariable=self.video_var, state="readonly", width=34)
        self.video_combo.pack(side=tk.LEFT)
        self.video_combo.bind("<<ComboboxSelected>>", self._on_video_selected)

        ttk.Button(top_bar, text="< Prev Video", command=self.prev_video).pack(side=tk.LEFT, padx=(8, 2))
        ttk.Button(top_bar, text="Next Video >", command=self.next_video).pack(side=tk.LEFT, padx=2)

        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # Left: Frame preview canvas & navigation controls
        left_frame = ttk.Frame(main_pane, padding=6)
        main_pane.add(left_frame, weight=3)

        self.canvas = tk.Canvas(left_frame, bg="#181818", highlightthickness=1, highlightbackground="#444")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        nav_frame = ttk.Frame(left_frame, padding=(0, 8, 0, 0))
        nav_frame.pack(fill=tk.X)

        ttk.Button(nav_frame, text="<< -Step", command=lambda: self.queue_step(-1)).pack(side=tk.LEFT)
        ttk.Button(nav_frame, text="Step >>", command=lambda: self.queue_step(1)).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(nav_frame, text="Frame Step Size:").pack(side=tk.LEFT)
        step_spin = ttk.Spinbox(
            nav_frame,
            from_=1,
            to=100000,
            textvariable=self.step_var,
            width=7,
            command=self._validate_step,
        )
        step_spin.pack(side=tk.LEFT, padx=(4, 14))
        step_spin.bind("<Return>", lambda _e: self._validate_step())

        ttk.Label(nav_frame, textvariable=self.frame_info_var).pack(side=tk.LEFT, padx=8)

        self.scrubber = ttk.Scale(
            nav_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            command=self._on_scrub,
        )
        self.scrubber.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 0))

        # Right: Rotation, ROI configuration, key frame pairs & extraction controls
        right_frame = ttk.Frame(main_pane, padding=8)
        main_pane.add(right_frame, weight=1)

        rot_box = ttk.LabelFrame(right_frame, text="Frame Rotation", padding=10)
        rot_box.pack(fill=tk.X, pady=(0, 10))

        rot_btn_row = ttk.Frame(rot_box)
        rot_btn_row.pack(fill=tk.X)
        ttk.Button(rot_btn_row, text="Rotate -90°", command=lambda: self.rotate_by(-90)).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(rot_btn_row, text="Rotate +90°", command=lambda: self.rotate_by(90)).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=4
        )
        ttk.Button(rot_btn_row, text="Rotate 180°", command=lambda: self.rotate_by(180)).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        ttk.Label(rot_box, textvariable=self.rotation_var, foreground="#444").pack(anchor=tk.W, pady=(6, 0))

        roi_box = ttk.LabelFrame(right_frame, text="ROI Configuration (Frame Pixels)", padding=10)
        roi_box.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(roi_box, text="Width (px):").grid(row=0, column=0, sticky=tk.W, pady=3)
        w_entry = ttk.Spinbox(roi_box, from_=8, to=16000, textvariable=self.roi_w_var, width=10)
        w_entry.grid(row=0, column=1, sticky=tk.W, padx=6, pady=3)

        ttk.Label(roi_box, text="Height (px):").grid(row=1, column=0, sticky=tk.W, pady=3)
        h_entry = ttk.Spinbox(roi_box, from_=8, to=16000, textvariable=self.roi_h_var, width=10)
        h_entry.grid(row=1, column=1, sticky=tk.W, padx=6, pady=3)

        ttk.Button(roi_box, text="Apply ROI Size (Keep Ratio)", command=self.apply_roi_size).grid(
            row=2, column=0, columnspan=2, sticky=tk.EW, pady=(6, 2)
        )
        ttk.Button(roi_box, text="Center ROI", command=self.center_roi).grid(
            row=3, column=0, columnspan=2, sticky=tk.EW, pady=2
        )

        w_entry.bind("<Return>", lambda _e: self.apply_roi_size())
        h_entry.bind("<Return>", lambda _e: self.apply_roi_size())

        ttk.Label(
            roi_box,
            text="Drag the yellow box on the frame to position ROI.\nAspect ratio is locked to Height x Width.",
            foreground="#444",
            font=("TkDefaultFont", 8),
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))

        kf_box = ttk.LabelFrame(right_frame, text="Key Frame Start/Stop Pairs & Sampling", padding=10)
        kf_box.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        ttk.Label(
            kf_box,
            textvariable=self.next_role_var,
            font=("TkDefaultFont", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 2))

        ttk.Label(
            kf_box,
            textvariable=self.pairs_summary_var,
            foreground="#222",
            font=("TkDefaultFont", 8),
        ).pack(anchor=tk.W, pady=(0, 6))

        kf_btn_row = ttk.Frame(kf_box)
        kf_btn_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(kf_btn_row, text="Flag Key Frame", command=self.flag_keyframe).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(kf_btn_row, text="Remove Selected", command=self.remove_selected_keyframe).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0)
        )

        self.kf_listbox = tk.Listbox(kf_box, height=11, font=("TkFixedFont", 9))
        self.kf_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.kf_listbox.bind("<<ListboxSelect>>", self._on_keyframe_select)
        self.kf_listbox.bind("<Double-Button-1>", self._jump_to_selected_keyframe)

        ds_row = ttk.Frame(kf_box)
        ds_row.pack(fill=tk.X)
        ttk.Label(ds_row, text="Downsample Rate (every Nth frame):").pack(side=tk.LEFT)
        ds_spin = ttk.Spinbox(ds_row, from_=1, to=10000, textvariable=self.downsample_var, width=7)
        ds_spin.pack(side=tk.RIGHT)
        ds_spin.bind("<Return>", lambda _e: self._validate_downsample())

        ttk.Label(
            kf_box,
            text="Extracts only inside (start, stop) pairs using their ROIs.\nRate = 1 extracts every frame; Rate = 5 every 5th frame.",
            foreground="#444",
            font=("TkDefaultFont", 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        extract_box = ttk.LabelFrame(right_frame, text="Export", padding=10)
        extract_box.pack(fill=tk.X)

        self.extract_btn = ttk.Button(
            extract_box,
            text="Extract Images",
            command=self.extract_images,
        )
        self.extract_btn.pack(fill=tk.X, ipady=6)

        self.progress_bar = ttk.Progressbar(extract_box, mode="determinate", maximum=100, value=0)
        self.progress_bar.pack(fill=tk.X, pady=(8, 0))

        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 4))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _bind_events(self):
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.root.bind("<Left>", lambda _e: self.queue_step(-1))
        self.root.bind("<Right>", lambda _e: self.queue_step(1))
        self.root.bind("<f>", lambda _e: self.flag_keyframe())
        self.root.bind("<F>", lambda _e: self.flag_keyframe())

    def _validate_step(self) -> int:
        try:
            val = int(self.step_var.get())
        except (tk.TclError, ValueError):
            val = 10
        val = max(1, val)
        self.step_var.set(val)
        return val

    def _validate_downsample(self) -> int:
        try:
            val = int(self.downsample_var.get())
        except (tk.TclError, ValueError):
            val = 1
        val = max(1, val)
        self.downsample_var.set(val)
        return val

    def rotate_by(self, delta_deg: int):
        self.rotation_deg = (self.rotation_deg + delta_deg) % 360
        self._update_effective_dimensions()

        if self.current_raw_frame_bgr is not None:
            self.current_frame_bgr = self._rotate_frame(self.current_raw_frame_bgr, self.rotation_deg)

        if self.orig_w > 0 and self.orig_h > 0:
            self._set_roi_size_clamped(self.roi_w, self.roi_h, keep_ratio=True)
            self._clamp_roi_position()

        self.render_canvas()
        self.status_var.set(f"Frame rotation set to {self.rotation_deg}° ({self.orig_w}x{self.orig_h}).")

    def load_folder(self, folder_path: Path):
        resolved = folder_path.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            self.status_var.set(f"Video directory not found: {resolved}")
            messagebox.showwarning("Invalid Directory", f"Directory does not exist:\n{resolved}")
            return

        self.video_dir = resolved
        self.video_files = sorted(
            [p for p in self.video_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
        )
        self.folder_var.set(str(self.video_dir))

        names = [p.name for p in self.video_files]
        self.video_combo["values"] = names

        if not self.video_files:
            self.video_var.set("")
            self.status_var.set(f"No .mp4 files found in {self.video_dir}")
            return

        self.video_combo.current(0)
        self.load_video(self.video_files[0])

    def select_folder(self):
        folder = filedialog.askdirectory(
            title="Select Folder Containing MP4 Videos",
            initialdir=str(self.video_dir) if self.video_dir else None,
        )
        if not folder:
            return
        self.load_folder(Path(folder))

    def prev_video(self):
        if not self.video_files or self.current_video_path is None:
            return
        idx = self.video_files.index(self.current_video_path)
        new_idx = (idx - 1) % len(self.video_files)
        self.video_combo.current(new_idx)
        self.load_video(self.video_files[new_idx])

    def next_video(self):
        if not self.video_files or self.current_video_path is None:
            return
        idx = self.video_files.index(self.current_video_path)
        new_idx = (idx + 1) % len(self.video_files)
        self.video_combo.current(new_idx)
        self.load_video(self.video_files[new_idx])

    def _on_video_selected(self, _event=None):
        idx = self.video_combo.current()
        if 0 <= idx < len(self.video_files):
            self.load_video(self.video_files[idx])

    def load_video(self, path: Path):
        if self._step_after_id is not None:
            self.root.after_cancel(self._step_after_id)
            self._step_after_id = None
        self._pending_step_delta = 0

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            messagebox.showerror("Error", f"Could not open video:\n{path}")
            return

        self.cap = cap
        self.decoder_pos = 0
        self._frame_cache.clear()
        self.current_video_path = path
        self.video_var.set(path.name)
        self.total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.rotation_deg = 0
        self._update_effective_dimensions()

        self.keyframes.clear()
        self._refresh_keyframe_listbox()
        self.progress_bar.configure(value=0)

        # Clamp ROI dimensions to frame size while keeping aspect ratio
        self._set_roi_size_clamped(self.roi_w_var.get(), self.roi_h_var.get(), keep_ratio=True)
        self.center_roi()

        self.scrubber.configure(from_=0, to=max(0, self.total_frames - 1))
        self.seek_frame(0)
        self.status_var.set(
            f"Loaded {path.name} ({self.orig_w}x{self.orig_h}, {self.total_frames} frames, {self.fps:.2f} fps)"
        )

    def _read_frame_fast(self, target_idx: int):
        """
        Reads frame at `target_idx` while minimizing slow GOP seeks:
        - If decoder is already at `target_idx`, call cap.read().
        - If `target_idx` is slightly ahead (`1..45` frames), grab intermediate frames without decoding
          and call cap.retrieve() on the target frame.
        - Otherwise, seek via CAP_PROP_POS_FRAMES and call cap.read().
        """
        assert self.cap is not None
        cached = self._frame_cache.get(target_idx)
        if cached is not None:
            self._frame_cache.move_to_end(target_idx)
            return True, cached

        delta = target_idx - self.decoder_pos

        if delta < 0:
            return self._read_block_ending_at(target_idx)

        ok, frame = self._read_forward(target_idx, delta)
        if ok:
            self._cache_put(target_idx, frame)
        return ok, frame

    def _cache_put(self, idx: int, frame):
        self._frame_cache[idx] = frame
        self._frame_cache.move_to_end(idx)
        while len(self._frame_cache) > self._cache_max_frames:
            self._frame_cache.popitem(last=False)

    def _read_block_ending_at(self, target_idx: int):
        """Decodes a block of frames ending at target_idx with one seek and caches them."""
        start = max(0, target_idx - self._back_block + 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self.decoder_pos = start
        frame = None
        for idx in range(start, target_idx + 1):
            ok, f = self.cap.read()
            if not ok or f is None:
                self.decoder_pos = -1  # force a re-seek next time
                return False, None
            self.decoder_pos = idx + 1
            self._cache_put(idx, f)
            frame = f
        return True, frame

    def _read_forward(self, target_idx: int, delta: int):
        if delta == 0:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.decoder_pos = target_idx + 1
                return True, frame
            return False, None

        if 0 < delta <= 45:
            for _ in range(delta):
                if not self.cap.grab():
                    break
            if self.cap.grab():
                ok, frame = self.cap.retrieve()
                if ok and frame is not None:
                    self.decoder_pos = target_idx + 1
                    return True, frame

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.decoder_pos = target_idx + 1
            return True, frame
        return False, None

    def seek_frame(self, frame_idx: int):
        if self.cap is None or self._is_seeking:
            return
        self._is_seeking = True
        try:
            clamped = max(0, min(self.total_frames - 1, int(frame_idx)))
            ok, frame = self._read_frame_fast(clamped)
            if not ok or frame is None:
                return

            self.current_frame_idx = clamped
            self.current_raw_frame_bgr = frame
            self.current_frame_bgr = self._rotate_frame(frame, self.rotation_deg)
            self.scrubber.set(clamped)
            role = self._frame_role_label(clamped)
            self.frame_info_var.set(f"Frame: {clamped} / {max(0, self.total_frames - 1)}{role}")
            self.render_canvas()
        finally:
            self._is_seeking = False

    def _frame_role_label(self, frame_idx: int) -> str:
        sorted_keys = sorted(self.keyframes.keys())
        if frame_idx not in self.keyframes:
            return ""
        pos = sorted_keys.index(frame_idx)
        pair_num = pos // 2 + 1
        return f" [PAIR {pair_num} START]" if pos % 2 == 0 else f" [PAIR {pair_num} STOP]"

    def queue_step(self, direction: int):
        """Coalesces rapid key-repeat or button clicks so stepping stays responsive."""
        if self.cap is None:
            return
        step = self._validate_step()
        if direction < 0:
            # Backward seeks are slow; accumulating key repeats would keep stepping after release.
            # Keep at most one pending step so motion stops when the user stops pressing.
            self._pending_step_delta = direction * step
        else:
            if self._pending_step_delta < 0:
                self._pending_step_delta = 0
            self._pending_step_delta += direction * step
        if self._step_after_id is None:
            self._step_after_id = self.root.after_idle(self._flush_queued_step)

    def _flush_queued_step(self):
        self._step_after_id = None
        delta = self._pending_step_delta
        self._pending_step_delta = 0
        if delta != 0 and self.cap is not None:
            self.seek_frame(self.current_frame_idx + delta)

    def _on_scrub(self, value):
        if self.cap is None:
            return
        target = int(float(value))
        if target != self.current_frame_idx:
            self.seek_frame(target)

    def _set_roi_size_clamped(self, new_w: int, new_h: int, keep_ratio: bool = True):
        if self.orig_w <= 0 or self.orig_h <= 0:
            self.roi_w = max(8, new_w)
            self.roi_h = max(8, new_h)
            return

        new_w = max(8, min(self.orig_w, int(new_w)))
        new_h = max(8, min(self.orig_h, int(new_h)))

        if keep_ratio:
            ratio = new_h / new_w
            if new_w > self.orig_w:
                new_w = self.orig_w
                new_h = max(8, int(round(new_w * ratio)))
            if new_h > self.orig_h:
                new_h = self.orig_h
                new_w = max(8, int(round(new_h / ratio)))

        self.roi_w = max(8, min(self.orig_w, new_w))
        self.roi_h = max(8, min(self.orig_h, new_h))
        self.roi_w_var.set(self.roi_w)
        self.roi_h_var.set(self.roi_h)
        self._clamp_roi_position()

    def _clamp_roi_position(self):
        if self.orig_w <= 0 or self.orig_h <= 0:
            return
        max_x = max(0, self.orig_w - self.roi_w)
        max_y = max(0, self.orig_h - self.roi_h)
        self.roi_x = max(0, min(max_x, int(self.roi_x)))
        self.roi_y = max(0, min(max_y, int(self.roi_y)))

    def apply_roi_size(self):
        try:
            w = int(self.roi_w_var.get())
            h = int(self.roi_h_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Invalid ROI Size", "Please enter valid integer width and height values.")
            return
        self._set_roi_size_clamped(w, h, keep_ratio=True)
        self.render_canvas()

    def center_roi(self):
        if self.orig_w <= 0 or self.orig_h <= 0:
            return
        self.roi_x = (self.orig_w - self.roi_w) // 2
        self.roi_y = (self.orig_h - self.roi_h) // 2
        self._clamp_roi_position()
        self.render_canvas()

    def _on_canvas_resize(self, event):
        self.canvas_w = max(100, event.width)
        self.canvas_h = max(100, event.height)
        self.render_canvas()

    def render_canvas(self):
        self.canvas.delete("all")
        if self.current_frame_bgr is None or self.orig_w <= 0 or self.orig_h <= 0:
            return

        # Compute aspect-preserving fit inside canvas
        fit_scale = min(self.canvas_w / self.orig_w, self.canvas_h / self.orig_h)
        self.disp_w = max(1, int(self.orig_w * fit_scale))
        self.disp_h = max(1, int(self.orig_h * fit_scale))
        self.offset_x = (self.canvas_w - self.disp_w) // 2
        self.offset_y = (self.canvas_h - self.disp_h) // 2
        self.scale = self.orig_w / self.disp_w

        rgb = cv2.cvtColor(self.current_frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.disp_w, self.disp_h), interpolation=cv2.INTER_NEAREST)
        pil_img = Image.fromarray(resized)
        self.photo_image = ImageTk.PhotoImage(pil_img)

        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.photo_image)

        # Draw ROI rectangle in display coordinates (exact same height:width ratio)
        rx1 = self.offset_x + self.roi_x / self.scale
        ry1 = self.offset_y + self.roi_y / self.scale
        rx2 = self.offset_x + (self.roi_x + self.roi_w) / self.scale
        ry2 = self.offset_y + (self.roi_y + self.roi_h) / self.scale

        outline_color = "#00FF88" if self.current_frame_idx in self.keyframes else "#FFD400"
        self.canvas.create_rectangle(rx1, ry1, rx2, ry2, outline=outline_color, width=2)
        self.canvas.create_text(
            rx1 + 4,
            max(self.offset_y + 10, ry1 - 10),
            anchor=tk.W,
            text=f"ROI ({self.roi_w}x{self.roi_h}) @ ({self.roi_x}, {self.roi_y}) [{self.rotation_deg}°]",
            fill=outline_color,
            font=("TkDefaultFont", 9, "bold"),
        )

    def _canvas_to_orig(self, cx: float, cy: float) -> tuple[float, float]:
        ox = (cx - self.offset_x) * self.scale
        oy = (cy - self.offset_y) * self.scale
        return ox, oy

    def _on_mouse_down(self, event):
        if self.current_frame_bgr is None:
            return
        ox, oy = self._canvas_to_orig(event.x, event.y)
        if self.roi_x <= ox <= self.roi_x + self.roi_w and self.roi_y <= oy <= self.roi_y + self.roi_h:
            self.dragging_roi = True
            self.drag_start_orig = (ox, oy)
            self.roi_start_pos = (self.roi_x, self.roi_y)
        else:
            # Click outside moves ROI center to click location
            self.roi_x = int(round(ox - self.roi_w / 2))
            self.roi_y = int(round(oy - self.roi_h / 2))
            self._clamp_roi_position()
            self.dragging_roi = True
            self.drag_start_orig = (ox, oy)
            self.roi_start_pos = (self.roi_x, self.roi_y)
            self.render_canvas()

    def _on_mouse_drag(self, event):
        if not self.dragging_roi or self.current_frame_bgr is None:
            return
        ox, oy = self._canvas_to_orig(event.x, event.y)
        dx = ox - self.drag_start_orig[0]
        dy = oy - self.drag_start_orig[1]
        self.roi_x = int(round(self.roi_start_pos[0] + dx))
        self.roi_y = int(round(self.roi_start_pos[1] + dy))
        self._clamp_roi_position()
        self.render_canvas()

    def _on_mouse_up(self, _event):
        self.dragging_roi = False

    def flag_keyframe(self):
        if self.current_frame_bgr is None:
            return
        self.apply_roi_size()
        self.keyframes[self.current_frame_idx] = {
            "x": int(self.roi_x),
            "y": int(self.roi_y),
            "w": int(self.roi_w),
            "h": int(self.roi_h),
            "rotation_deg": int(self.rotation_deg),
        }
        self._refresh_keyframe_listbox()
        self.seek_frame(self.current_frame_idx)
        self.status_var.set(
            f"Flagged key frame {self.current_frame_idx} with ROI ({self.roi_w}x{self.roi_h}) "
            f"@ ({self.roi_x}, {self.roi_y}), rot={self.rotation_deg}°."
        )

    def remove_selected_keyframe(self):
        sel = self.kf_listbox.curselection()
        if not sel:
            return
        row_idx = sel[0]
        if row_idx >= len(self._listbox_frame_map):
            return
        frame_idx = self._listbox_frame_map[row_idx]
        if frame_idx is None:
            messagebox.showinfo(
                "Select Start or Stop Line",
                "Select a specific Start or Stop key frame line to remove it.",
            )
            return
        del self.keyframes[frame_idx]
        self._refresh_keyframe_listbox()
        if self.current_frame_idx == frame_idx:
            self.seek_frame(self.current_frame_idx)
        self.status_var.set(f"Removed key frame {frame_idx}.")

    def _on_keyframe_select(self, _event=None):
        sel = self.kf_listbox.curselection()
        if not sel:
            return
        row_idx = sel[0]
        if row_idx >= len(self._listbox_frame_map):
            return
        frame_idx = self._listbox_frame_map[row_idx]
        if frame_idx is None or frame_idx not in self.keyframes:
            return
        roi = self.keyframes[frame_idx]
        kf_rot = roi.get("rotation_deg", self.rotation_deg) % 360
        if kf_rot != self.rotation_deg:
            self.rotation_deg = kf_rot
            self._update_effective_dimensions()
            if self.current_raw_frame_bgr is not None:
                self.current_frame_bgr = self._rotate_frame(self.current_raw_frame_bgr, self.rotation_deg)

        self.roi_x, self.roi_y, self.roi_w, self.roi_h = roi["x"], roi["y"], roi["w"], roi["h"]
        self.roi_w_var.set(self.roi_w)
        self.roi_h_var.set(self.roi_h)
        self._clamp_roi_position()
        self.render_canvas()

    def _jump_to_selected_keyframe(self, _event=None):
        sel = self.kf_listbox.curselection()
        if not sel:
            return
        row_idx = sel[0]
        if row_idx >= len(self._listbox_frame_map):
            return
        frame_idx = self._listbox_frame_map[row_idx]
        if frame_idx is not None and frame_idx in self.keyframes:
            self.seek_frame(frame_idx)

    def _refresh_keyframe_listbox(self):
        self.kf_listbox.delete(0, tk.END)
        self._listbox_frame_map.clear()
        self._update_next_role_label()

        sorted_keys = sorted(self.keyframes.keys())
        summary_parts: list[str] = []
        pair_num = 1
        i = 0
        while i + 1 < len(sorted_keys):
            s_idx = sorted_keys[i]
            e_idx = sorted_keys[i + 1]
            s_roi = self.keyframes[s_idx]
            e_roi = self.keyframes[e_idx]
            s_rot = s_roi.get("rotation_deg", 0)
            e_rot = e_roi.get("rotation_deg", 0)
            summary_parts.append(f"({s_idx},{e_idx})")

            self.kf_listbox.insert(tk.END, f"=== Pair {pair_num}: ({s_idx}, {e_idx}) ===")
            self._listbox_frame_map.append(None)

            self.kf_listbox.insert(
                tk.END,
                f"  START f{s_idx}: {s_roi['w']}x{s_roi['h']} @ ({s_roi['x']},{s_roi['y']}) [{s_rot}°]",
            )
            self._listbox_frame_map.append(s_idx)

            self.kf_listbox.insert(
                tk.END,
                f"  STOP  f{e_idx}: {e_roi['w']}x{e_roi['h']} @ ({e_roi['x']},{e_roi['y']}) [{e_rot}°]",
            )
            self._listbox_frame_map.append(e_idx)

            pair_num += 1
            i += 2

        if i < len(sorted_keys):
            u_idx = sorted_keys[i]
            u_roi = self.keyframes[u_idx]
            u_rot = u_roi.get("rotation_deg", 0)
            summary_parts.append(f"({u_idx},UNPAIRED)")

            self.kf_listbox.insert(tk.END, f"=== Pair {pair_num}: ({u_idx}, UNPAIRED) ===")
            self._listbox_frame_map.append(None)
            self.kf_listbox.insert(
                tk.END,
                f"  START f{u_idx}: {u_roi['w']}x{u_roi['h']} @ ({u_roi['x']},{u_roi['y']}) [{u_rot}°]",
            )
            self._listbox_frame_map.append(u_idx)

        self.pairs_summary_var.set(f"Pairs: {', '.join(summary_parts)}" if summary_parts else "Pairs: None")

    @staticmethod
    def _interpolate_roi(start_roi: dict[str, int], stop_roi: dict[str, int], alpha: float) -> dict[str, int]:
        alpha = max(0.0, min(1.0, alpha))
        s_rot = start_roi.get("rotation_deg", 0) % 360
        e_rot = stop_roi.get("rotation_deg", 0) % 360
        rot = s_rot if alpha < 0.5 else e_rot
        return {
            "x": int(round(start_roi["x"] + (stop_roi["x"] - start_roi["x"]) * alpha)),
            "y": int(round(start_roi["y"] + (stop_roi["y"] - start_roi["y"]) * alpha)),
            "w": int(round(start_roi["w"] + (stop_roi["w"] - start_roi["w"]) * alpha)),
            "h": int(round(start_roi["h"] + (stop_roi["h"] - start_roi["h"]) * alpha)),
            "rotation_deg": int(rot),
        }

    def _compute_extraction_plan(
        self, downsample_rate: int
    ) -> tuple[list[tuple[int, int, dict[str, int]]], list[tuple[int, int]]]:
        """
        Extracts ONLY inside completed (start, stop) key frame pairs:
        (start1, stop1), (start2, stop2), ...
        Returns:
          plan: sorted list of (frame_idx, pair_num, roi_dict)
          pairs: list of (start_frame_idx, stop_frame_idx)
        """
        sorted_kfs = sorted(self.keyframes.keys())
        pairs: list[tuple[int, int]] = []
        plan_map: dict[int, tuple[int, dict[str, int]]] = {}

        pair_num = 1
        i = 0
        while i + 1 < len(sorted_kfs):
            start_idx = sorted_kfs[i]
            stop_idx = sorted_kfs[i + 1]
            start_roi = self.keyframes[start_idx]
            stop_roi = self.keyframes[stop_idx]
            pairs.append((start_idx, stop_idx))

            span = stop_idx - start_idx
            for f_idx in range(start_idx, stop_idx + 1, downsample_rate):
                alpha = 0.0 if span <= 0 else (f_idx - start_idx) / span
                roi = self._interpolate_roi(start_roi, stop_roi, alpha)
                plan_map[f_idx] = (pair_num, roi)

            pair_num += 1
            i += 2

        plan = [(f_idx, item[0], item[1]) for f_idx, item in sorted(plan_map.items(), key=lambda x: x[0])]
        return plan, pairs

    def extract_images(self):
        if self.cap is None or self.current_video_path is None:
            messagebox.showwarning("No Video", "Please load an MP4 video first.")
            return
        if len(self.keyframes) < 2:
            messagebox.showwarning(
                "Need Start/Stop Pair",
                "Please flag at least one start and stop key frame pair before extracting images.",
            )
            return

        rate = self._validate_downsample()
        plan, pairs = self._compute_extraction_plan(rate)
        if not plan:
            messagebox.showinfo("Nothing to Extract", "No frames matched the extraction criteria.")
            return

        out_base = filedialog.askdirectory(
            title="Select Output Folder for Extracted ROI Images",
            initialdir=str(self.video_dir) if self.video_dir else None,
        )
        if not out_base:
            return

        video_out_dir = Path(out_base) / self.current_video_path.stem
        video_out_dir.mkdir(parents=True, exist_ok=True)

        temp_cap = cv2.VideoCapture(str(self.current_video_path))
        if not temp_cap.isOpened():
            messagebox.showerror("Error", "Failed to reopen video for extraction.")
            return

        total_planned = len(plan)
        saved_count = 0
        temp_decoder_pos = 0
        pairs_str = ", ".join(f"({s},{e})" for s, e in pairs)

        self.extract_btn.configure(state=tk.DISABLED)
        self.progress_bar.configure(maximum=max(1, total_planned), value=0)
        self.status_var.set(f"Extracting pairs {pairs_str}: 0 / {total_planned}...")
        self.root.update_idletasks()

        metadata = {
            "video": self.current_video_path.name,
            "raw_resolution": {"width": self.raw_w, "height": self.raw_h},
            "pairs": [{"pair": idx + 1, "start": s, "stop": e} for idx, (s, e) in enumerate(pairs)],
            "downsample_rate": rate,
            "keyframes": self.keyframes,
            "extracted": [],
        }

        try:
            for idx_in_plan, (f_idx, pair_num, roi) in enumerate(plan, start=1):
                delta = f_idx - temp_decoder_pos
                if delta == 0:
                    ok, frame = temp_cap.read()
                elif 0 < delta <= 45:
                    for _ in range(delta):
                        if not temp_cap.grab():
                            break
                    if temp_cap.grab():
                        ok, frame = temp_cap.retrieve()
                    else:
                        ok, frame = False, None
                else:
                    temp_cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = temp_cap.read()

                if ok and frame is not None:
                    temp_decoder_pos = f_idx + 1

                    rot = roi.get("rotation_deg", self.rotation_deg) % 360
                    rotated = self._rotate_frame(frame, rot)
                    rot_h, rot_w = rotated.shape[:2]

                    x1 = max(0, roi["x"])
                    y1 = max(0, roi["y"])
                    x2 = min(rot_w, x1 + roi["w"])
                    y2 = min(rot_h, y1 + roi["h"])
                    crop = rotated[y1:y2, x1:x2]

                    if crop.size > 0:
                        filename = f"{self.current_video_path.stem}_p{pair_num:02d}_frame_{f_idx:06d}.png"
                        out_file = video_out_dir / filename
                        cv2.imwrite(str(out_file), crop)
                        saved_count += 1
                        metadata["extracted"].append(
                            {
                                "pair": pair_num,
                                "frame": f_idx,
                                "file": filename,
                                "rotation_deg": rot,
                                "roi": roi,
                            }
                        )

                if idx_in_plan % 5 == 0 or idx_in_plan == total_planned:
                    self.progress_bar.configure(value=idx_in_plan)
                    self.status_var.set(
                        f"Extracting pairs {pairs_str}: {idx_in_plan} / {total_planned} "
                        f"(frame {f_idx}, saved {saved_count})..."
                    )
                    self.root.update_idletasks()
        finally:
            temp_cap.release()
            self.extract_btn.configure(state=tk.NORMAL)

        meta_path = video_out_dir / "extraction_metadata.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        self.progress_bar.configure(value=total_planned)
        self.status_var.set(
            f"Done: extracted {saved_count} / {total_planned} images across pairs {pairs_str} to {video_out_dir}"
        )
        messagebox.showinfo(
            "Extraction Complete",
            f"Pairs extracted: {pairs_str}\nSaved {saved_count} cropped ROI images to:\n{video_out_dir}",
        )

    def close(self):
        if self._step_after_id is not None:
            self.root.after_cancel(self._step_after_id)
            self._step_after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MP4 Key Frame ROI Extractor")
    parser.add_argument(
        "-d",
        "--video-dir",
        type=Path,
        default=None,
        help="Path to folder containing .mp4 video files",
    )
    parser.add_argument(
        "positional_video_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional path to folder containing .mp4 video files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_dir = args.video_dir if args.video_dir is not None else args.positional_video_dir

    root = tk.Tk()
    app = KeyframeROIApp(root, initial_video_dir=video_dir)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.close(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()