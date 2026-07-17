"""
Industrial Safety Monitoring — GUI Dashboard

Upload a video (or use webcam), watch live PPE / zone detections,
and review alerts in one window.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
from PIL import Image

import config
from safety import SafetyPipeline
from safety.alerts import AlertManager
from safety.detector import SafetyDetector
from safety.pipeline import FrameResult

# Industrial palette (slate + amber)
BG = "#14181d"
PANEL = "#1c232b"
PANEL_2 = "#242d38"
TEXT = "#e8edf2"
MUTED = "#8b97a5"
ACCENT = "#e8a317"
SAFE = "#3dbe7a"
DANGER = "#e85d5d"
BORDER = "#323c48"


class StatCard(ctk.CTkFrame):
    def __init__(self, master, title: str, value: str = "0", color: str = ACCENT, **kwargs):
        super().__init__(master, fg_color=PANEL_2, corner_radius=10, **kwargs)
        self.title_lbl = ctk.CTkLabel(
            self, text=title.upper(), font=ctk.CTkFont(size=11, weight="bold"), text_color=MUTED
        )
        self.title_lbl.pack(anchor="w", padx=14, pady=(12, 0))
        self.value_lbl = ctk.CTkLabel(
            self, text=value, font=ctk.CTkFont(size=28, weight="bold"), text_color=color
        )
        self.value_lbl.pack(anchor="w", padx=14, pady=(2, 12))

    def set(self, value: str, color: str | None = None) -> None:
        self.value_lbl.configure(text=value)
        if color:
            self.value_lbl.configure(text_color=color)


class SafetyDashboard(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Industrial Safety Monitor")
        self.geometry("1280x780")
        self.minsize(1100, 680)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.configure(fg_color=BG)

        self.video_path: str | None = None
        self.source_mode = "file"  # file | webcam
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._frame_queue: Queue = Queue(maxsize=2)
        self._alert_queue: Queue = Queue()
        self._pipeline: SafetyPipeline | None = None
        self._writer: cv2.VideoWriter | None = None
        self._export_path: str | None = None
        self._running = False
        self._total_alerts = 0
        self._session_people_peak = 0
        self._photo = None
        self._model_ready = False

        self._build_ui()
        self.after(80, self._poll_queues)
        self.after(200, self._warmup_model)

    # ── UI ──────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        header = ctk.CTkFrame(self, fg_color=PANEL, height=64, corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header,
            text="INDUSTRIAL SAFETY MONITOR",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=ACCENT,
        ).pack(side="left", padx=20)

        self.status_chip = ctk.CTkLabel(
            header,
            text="● IDLE",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=MUTED,
        )
        self.status_chip.pack(side="right", padx=20)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=14)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # Left: video + controls
        left = ctk.CTkFrame(body, fg_color=PANEL, corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.video_panel = ctk.CTkFrame(left, fg_color="#0b0e12", corner_radius=10)
        self.video_panel.grid(row=0, column=0, sticky="nsew", padx=12, pady=(12, 8))
        self.video_label = ctk.CTkLabel(
            self.video_panel,
            text="Upload a video to begin monitoring",
            font=ctk.CTkFont(size=16),
            text_color=MUTED,
        )
        self.video_label.pack(expand=True, fill="both", padx=8, pady=8)

        controls = ctk.CTkFrame(left, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

        self.btn_upload = ctk.CTkButton(
            controls, text="Upload Video", width=130, fg_color=ACCENT,
            hover_color="#c48a10", text_color="#1a1200", command=self._upload_video,
        )
        self.btn_upload.pack(side="left", padx=(0, 6))

        self.btn_webcam = ctk.CTkButton(
            controls, text="Webcam", width=100, fg_color=PANEL_2,
            hover_color=BORDER, command=self._use_webcam,
        )
        self.btn_webcam.pack(side="left", padx=6)

        self.btn_start = ctk.CTkButton(
            controls, text="Start", width=90, fg_color=SAFE,
            hover_color="#2fa366", text_color="#04150c", command=self._start,
        )
        self.btn_start.pack(side="left", padx=6)

        self.btn_pause = ctk.CTkButton(
            controls, text="Pause", width=90, fg_color=PANEL_2,
            hover_color=BORDER, command=self._toggle_pause, state="disabled",
        )
        self.btn_pause.pack(side="left", padx=6)

        self.btn_stop = ctk.CTkButton(
            controls, text="Stop", width=90, fg_color=DANGER,
            hover_color="#c44a4a", command=self._stop, state="disabled",
        )
        self.btn_stop.pack(side="left", padx=6)

        self.file_lbl = ctk.CTkLabel(
            controls, text="No file selected", text_color=MUTED, font=ctk.CTkFont(size=12)
        )
        self.file_lbl.pack(side="left", padx=12)

        # Right: stats + settings + alerts
        right = ctk.CTkFrame(body, fg_color="transparent", width=340)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_rowconfigure(2, weight=1)

        stats = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=12)
        stats.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        stats.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            stats, text="LIVE METRICS", font=ctk.CTkFont(size=12, weight="bold"), text_color=MUTED
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=14, pady=(12, 6))

        self.card_people = StatCard(stats, "People", "0", ACCENT)
        self.card_people.grid(row=1, column=0, sticky="ew", padx=(12, 6), pady=6)
        self.card_violations = StatCard(stats, "Violations", "0", DANGER)
        self.card_violations.grid(row=1, column=1, sticky="ew", padx=(6, 12), pady=6)
        self.card_helmet = StatCard(stats, "Helmet OK", "0", SAFE)
        self.card_helmet.grid(row=2, column=0, sticky="ew", padx=(12, 6), pady=6)
        self.card_vest = StatCard(stats, "Vest OK", "0", SAFE)
        self.card_vest.grid(row=2, column=1, sticky="ew", padx=(6, 12), pady=6)
        self.card_zone = StatCard(stats, "Zone Breach", "0", DANGER)
        self.card_zone.grid(row=3, column=0, sticky="ew", padx=(12, 6), pady=(6, 12))
        self.card_fps = StatCard(stats, "FPS", "0.0", TEXT)
        self.card_fps.grid(row=3, column=1, sticky="ew", padx=(6, 12), pady=(6, 12))

        settings = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=12)
        settings.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkLabel(
            settings, text="DETECTION SETTINGS", font=ctk.CTkFont(size=12, weight="bold"),
            text_color=MUTED,
        ).pack(anchor="w", padx=14, pady=(12, 8))

        self.chk_helmet = ctk.CTkCheckBox(
            settings, text="Require helmet", text_color=TEXT,
            fg_color=ACCENT, hover_color="#c48a10",
            command=self._apply_settings,
        )
        self.chk_helmet.select()
        self.chk_helmet.pack(anchor="w", padx=14, pady=4)

        self.chk_vest = ctk.CTkCheckBox(
            settings, text="Require safety vest", text_color=TEXT,
            fg_color=ACCENT, hover_color="#c48a10",
            command=self._apply_settings,
        )
        self.chk_vest.select()
        self.chk_vest.pack(anchor="w", padx=14, pady=4)

        self.chk_zones = ctk.CTkCheckBox(
            settings, text="Check restricted zones", text_color=TEXT,
            fg_color=ACCENT, hover_color="#c48a10",
            command=self._apply_settings,
        )
        self.chk_zones.select()
        self.chk_zones.pack(anchor="w", padx=14, pady=4)

        self.chk_export = ctk.CTkCheckBox(
            settings, text="Export annotated video", text_color=TEXT,
            fg_color=ACCENT, hover_color="#c48a10",
        )
        self.chk_export.pack(anchor="w", padx=14, pady=4)

        conf_row = ctk.CTkFrame(settings, fg_color="transparent")
        conf_row.pack(fill="x", padx=14, pady=(8, 4))
        ctk.CTkLabel(conf_row, text="Confidence", text_color=MUTED).pack(side="left")
        self.conf_value = ctk.CTkLabel(conf_row, text=f"{config.CONFIDENCE:.2f}", text_color=TEXT)
        self.conf_value.pack(side="right")

        self.conf_slider = ctk.CTkSlider(
            settings, from_=0.15, to=0.85, number_of_steps=70,
            progress_color=ACCENT, button_color=ACCENT, button_hover_color="#c48a10",
            command=self._on_conf_change,
        )
        self.conf_slider.set(config.CONFIDENCE)
        self.conf_slider.pack(fill="x", padx=14, pady=(0, 14))

        alerts = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=12)
        alerts.grid(row=2, column=0, sticky="nsew")
        alerts.grid_rowconfigure(1, weight=1)
        alerts.grid_columnconfigure(0, weight=1)

        alert_head = ctk.CTkFrame(alerts, fg_color="transparent")
        alert_head.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        ctk.CTkLabel(
            alert_head, text="ALERT FEED", font=ctk.CTkFont(size=12, weight="bold"), text_color=MUTED
        ).pack(side="left")
        self.alert_count_lbl = ctk.CTkLabel(alert_head, text="0", text_color=DANGER)
        self.alert_count_lbl.pack(side="right")

        self.alert_box = ctk.CTkTextbox(
            alerts, fg_color=PANEL_2, text_color=TEXT, font=ctk.CTkFont(family="Consolas", size=12),
            corner_radius=8, activate_scrollbars=True,
        )
        self.alert_box.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.alert_box.insert("end", "Alerts will appear here during monitoring.\n")
        self.alert_box.configure(state="disabled")

    # ── Model / settings ────────────────────────────────────────────
    def _warmup_model(self) -> None:
        self._set_status("LOADING MODEL…", ACCENT)

        def load() -> None:
            try:
                detector = SafetyDetector(
                    model_name=config.MODEL_NAME,
                    conf=config.CONFIDENCE,
                    device=config.DEVICE,
                )
                alerts = AlertManager(on_alert=self._enqueue_alert)
                self._pipeline = SafetyPipeline(detector=detector, alerts=alerts)
                self._model_ready = True
                self.after(0, lambda: self._set_status("● READY", SAFE))
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: self._set_status("● MODEL ERROR", DANGER))
                self.after(0, lambda: messagebox.showerror("Model Error", str(exc)))

        threading.Thread(target=load, daemon=True).start()

    def _apply_settings(self) -> None:
        config.REQUIRE_HELMET = bool(self.chk_helmet.get())
        config.REQUIRE_VEST = bool(self.chk_vest.get())
        config.CHECK_RESTRICTED_ZONES = bool(self.chk_zones.get())

    def _on_conf_change(self, value: float) -> None:
        config.CONFIDENCE = float(value)
        self.conf_value.configure(text=f"{value:.2f}")
        if self._pipeline is not None:
            self._pipeline.detector.conf = float(value)

    def _set_status(self, text: str, color: str) -> None:
        self.status_chip.configure(text=text, text_color=color)

    # ── Source selection ────────────────────────────────────────────
    def _upload_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.video_path = path
        self.source_mode = "file"
        name = Path(path).name
        self.file_lbl.configure(text=name, text_color=TEXT)
        self._show_preview_frame(path)
        self._set_status("● VIDEO LOADED", ACCENT)

    def _use_webcam(self) -> None:
        self.source_mode = "webcam"
        self.video_path = None
        self.file_lbl.configure(text="Webcam 0", text_color=TEXT)
        self.video_label.configure(image=None, text="Webcam ready — press Start")
        self._photo = None
        self._set_status("● WEBCAM SELECTED", ACCENT)

    def _show_preview_frame(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            self._display_frame(frame)
        else:
            self.video_label.configure(image=None, text="Could not preview this video")

    # ── Playback controls ───────────────────────────────────────────
    def _start(self) -> None:
        if not self._model_ready or self._pipeline is None:
            messagebox.showwarning("Please wait", "Model is still loading.")
            return
        if self._running:
            return
        if self.source_mode == "file" and not self.video_path:
            messagebox.showinfo("No video", "Upload a video first, or choose Webcam.")
            return

        self._apply_settings()
        self._stop_event.clear()
        self._pause_event.clear()
        self._total_alerts = 0
        self._session_people_peak = 0
        self._pipeline.alerts.reset_cooldowns()
        self._clear_alerts()
        self._running = True
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="Pause")
        self.btn_stop.configure(state="normal")
        self.btn_upload.configure(state="disabled")
        self.btn_webcam.configure(state="disabled")
        self._set_status("● MONITORING", SAFE)

        source: int | str = 0 if self.source_mode == "webcam" else self.video_path  # type: ignore[assignment]
        self._export_path = None
        if self.chk_export.get() and self.source_mode == "file" and self.video_path:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._export_path = str(Path(self.video_path).with_name(f"safety_out_{stamp}.mp4"))

        self._worker = threading.Thread(target=self._process_loop, args=(source,), daemon=True)
        self._worker.start()

    def _toggle_pause(self) -> None:
        if not self._running:
            return
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_pause.configure(text="Pause")
            self._set_status("● MONITORING", SAFE)
        else:
            self._pause_event.set()
            self.btn_pause.configure(text="Resume")
            self._set_status("● PAUSED", ACCENT)

    def _stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self._running = False
        self.btn_start.configure(state="normal")
        self.btn_pause.configure(state="disabled", text="Pause")
        self.btn_stop.configure(state="disabled")
        self.btn_upload.configure(state="normal")
        self.btn_webcam.configure(state="normal")
        self._set_status("● STOPPED", MUTED)

    # ── Worker thread ───────────────────────────────────────────────
    def _process_loop(self, source: int | str) -> None:
        assert self._pipeline is not None
        cap = SafetyPipeline._open_capture(source)
        if not cap.isOpened():
            self.after(0, lambda: messagebox.showerror("Source Error", f"Could not open: {source}"))
            self.after(0, self._stop)
            return

        writer = None
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        frame_delay = 1.0 / max(src_fps, 1.0)

        if self._export_path:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(self._export_path, fourcc, src_fps, (width, height))

        fail_streak = 0
        try:
            while not self._stop_event.is_set():
                while self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.05)

                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    fail_streak += 1
                    if not isinstance(source, int) or fail_streak > 30:
                        break
                    continue
                fail_streak = 0

                result = self._pipeline.process_frame(frame)
                if writer is not None:
                    writer.write(result.frame)

                # Keep only latest frame for UI
                try:
                    while True:
                        self._frame_queue.get_nowait()
                except Empty:
                    pass
                self._frame_queue.put(result)

                # Pace video files roughly to source FPS (skip if inference is slower)
                if not isinstance(source, int):
                    elapsed = time.perf_counter() - t0
                    sleep_for = frame_delay - elapsed
                    if sleep_for > 0:
                        time.sleep(sleep_for)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            export = self._export_path
            self.after(0, lambda: self._on_stream_ended(export))

    def _on_stream_ended(self, export_path: str | None) -> None:
        was_running = self._running
        self._stop()
        if was_running:
            self._set_status("● COMPLETED", SAFE)
            msg = "Video processing finished."
            if export_path:
                msg += f"\n\nSaved annotated video:\n{export_path}"
            messagebox.showinfo("Done", msg)

    def _enqueue_alert(self, ts: str, violation: str, confidence: float, details: str) -> None:
        self._alert_queue.put((ts, violation, confidence, details))

    # ── UI polling ──────────────────────────────────────────────────
    def _poll_queues(self) -> None:
        try:
            while True:
                result: FrameResult = self._frame_queue.get_nowait()
                self._display_frame(result.frame)
                self._update_metrics(result)
        except Empty:
            pass

        try:
            while True:
                ts, violation, confidence, details = self._alert_queue.get_nowait()
                self._append_alert(ts, violation, confidence)
        except Empty:
            pass

        self.after(40, self._poll_queues)

    def _update_metrics(self, result: FrameResult) -> None:
        self._session_people_peak = max(self._session_people_peak, result.people)
        self.card_people.set(str(result.people))
        viol_color = DANGER if result.violations else SAFE
        self.card_violations.set(str(result.violations), viol_color)
        self.card_helmet.set(str(result.helmet_ok))
        self.card_vest.set(str(result.vest_ok))
        zone_color = DANGER if result.zone_breaches else SAFE
        self.card_zone.set(str(result.zone_breaches), zone_color)
        self.card_fps.set(f"{result.fps:.1f}")

    def _display_frame(self, frame) -> None:
        panel_w = max(self.video_panel.winfo_width(), 640)
        panel_h = max(self.video_panel.winfo_height(), 360)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min((panel_w - 16) / w, (panel_h - 16) / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        image = Image.fromarray(resized)
        self._photo = ctk.CTkImage(light_image=image, dark_image=image, size=(new_w, new_h))
        self.video_label.configure(image=self._photo, text="")

    def _clear_alerts(self) -> None:
        self.alert_box.configure(state="normal")
        self.alert_box.delete("1.0", "end")
        self.alert_box.configure(state="disabled")
        self.alert_count_lbl.configure(text="0")

    def _append_alert(self, ts: str, violation: str, confidence: float) -> None:
        self._total_alerts += 1
        self.alert_count_lbl.configure(text=str(self._total_alerts))
        short_ts = ts.split("T")[-1][:8] if "T" in ts else ts[:8]
        line = f"[{short_ts}] {violation}  conf={confidence:.2f}\n"
        self.alert_box.configure(state="normal")
        self.alert_box.insert("end", line)
        self.alert_box.see("end")
        self.alert_box.configure(state="disabled")

    def on_closing(self) -> None:
        self._stop_event.set()
        self.destroy()


def run_dashboard() -> None:
    app = SafetyDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    run_dashboard()
