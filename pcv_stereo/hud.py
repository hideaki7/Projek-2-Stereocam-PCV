"""
Utilitas Tampilan Antarmuka Visual (HUD Overlay) dan Penghitung FPS Real-Time (Poin Tugas 2).
Menampilkan metrik FPS, latensi ms, kotak deteksi Objek & Mahasiswa, ukuran fisik (Jarak, Tinggi,
Panjang/Lebar), serta penggaris 3D interaktif secara rapi di atas frame video.
"""

from __future__ import annotations

import time
import cv2
import numpy as np

from .depth_engine import Measurement3D, Segment3DResult
from .monocular_baseline import MonoMeasurement


class FpsMeter:
    """Penghitung FPS terhaluskan (Exponential Moving Average) dan waktu proses per frame (ms)."""

    def __init__(self, smoothing: float = 0.88) -> None:
        self.smoothing = float(np.clip(smoothing, 0.0, 0.98))
        self._last_tick: float | None = None
        self.fps: float = 0.0
        self.frame_ms: float = 0.0

    def tick_from_duration(self, duration_sec: float) -> float:
        """Memperbarui FPS berdasarkan durasi komputasi murni algoritma (cocok untuk benchmark adil)."""
        dt = max(1e-5, float(duration_sec))
        inst_fps = 1.0 / dt
        ms = dt * 1000.0
        if self.fps <= 0.0:
            self.fps = inst_fps
            self.frame_ms = ms
        else:
            self.fps = self.smoothing * self.fps + (1.0 - self.smoothing) * inst_fps
            self.frame_ms = self.smoothing * self.frame_ms + (1.0 - self.smoothing) * ms
        return self.fps

    def tick_wallclock(self) -> float:
        """Memperbarui FPS berdasarkan waktu nyata antar-frame di layar."""
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = max(1e-5, now - self._last_tick)
            self.tick_from_duration(dt)
        self._last_tick = now
        return self.fps


def _draw_translucent_box(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_bgr: tuple[int, int, int] = (20, 24, 32),
    alpha: float = 0.72,
    border_bgr: tuple[int, int, int] | None = None,
) -> None:
    H, W = canvas.shape[:2]
    x1c, y1c = int(np.clip(x1, 0, W - 1)), int(np.clip(y1, 0, H - 1))
    x2c, y2c = int(np.clip(x2, x1c + 1, W)), int(np.clip(y2, y1c + 1, H))
    sub = canvas[y1c:y2c, x1c:x2c]
    rect = np.full_like(sub, bg_bgr, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub, 1.0 - alpha, 0.0, dst=sub)
    if border_bgr is not None:
        cv2.rectangle(canvas, (x1c, y1c), (x2c - 1, y2c - 1), border_bgr, 1, cv2.LINE_AA)


def draw_fps_badge(
    canvas: np.ndarray,
    fps: float,
    latency_ms: float,
    mode_title: str = "STEREO VISION",
    pos: tuple[int, int] = (10, 10),
    accent_bgr: tuple[int, int, int] = (80, 230, 100),
) -> None:
    """Menampilkan lencana FPS & latensi frame yang jelas (Poin Tugas 2)."""
    x, y = pos
    _draw_translucent_box(canvas, x, y, x + 282, y + 58, bg_bgr=(18, 20, 26), alpha=0.84, border_bgr=accent_bgr)
    cv2.putText(
        canvas,
        mode_title,
        (x + 10, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        accent_bgr,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS: {fps:5.1f}  ({latency_ms:4.1f} ms)",
        (x + 10, y + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _pick_card_position(
    W: int, H: int, x: int, y: int, bh: int, box_w: int, box_h: int, prefer_below: bool = False
) -> tuple[int, int]:
    """Menempatkan kartu informasi agar tidak bertumpuk dengan lencana FPS maupun kartu sebelahnya."""
    lx = int(np.clip(x, 6, max(6, W - box_w - 6)))
    ly_above = y - box_h - 8
    ly_below = y + bh + 12

    if prefer_below and ly_below + box_h <= H - 30:
        return lx, ly_below
    # Hindari area lencana FPS (x < 296 dan y < 74)
    if ly_above >= 8 and not (lx < 296 and ly_above < 74):
        return lx, ly_above
    if ly_below + box_h <= H - 30:
        return lx, ly_below
    if lx < 296:
        return lx, max(76, min(H - box_h - 32, y + 6))
    return lx, max(8, min(H - box_h - 32, y + 6))


def draw_stereo_measurement(
    canvas: np.ndarray,
    m: Measurement3D,
    color_bgr: tuple[int, int, int],
) -> None:
    """Menggambar kotak objek/mahasiswa beserta Jarak, Tinggi, dan Panjang/Lebar dalam cm."""
    H, W = canvas.shape[:2]
    x, y, bw, bh = m.bbox
    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color_bgr, 2, cv2.LINE_AA)

    # Penanda panah dimensi Lebar/Panjang (horizontal) & Tinggi (vertikal)
    cv2.arrowedLine(canvas, (x, y + bh + 6), (x + bw, y + bh + 6), color_bgr, 1, tipLength=0.05)
    cv2.arrowedLine(canvas, (x + bw, y + bh + 6), (x, y + bh + 6), color_bgr, 1, tipLength=0.05)
    cv2.arrowedLine(canvas, (x - 6, y), (x - 6, y + bh), color_bgr, 1, tipLength=0.05)
    cv2.arrowedLine(canvas, (x - 6, y + bh), (x - 6, y), color_bgr, 1, tipLength=0.05)

    lines = [
        f"[{m.category}] Jarak: {m.distance_cm:.1f} cm ({m.distance_cm / 100.0:.2f} m)",
        f"Panjang/Lebar: {m.width_cm:.1f} cm | Tinggi: {m.height_cm:.1f} cm",
        f"Diagonal: {m.diagonal_cm:.1f} cm | Disp: {m.disparity_px:.1f} px",
    ]

    box_w = 315
    box_h = 62
    lx, ly = _pick_card_position(W, H, x, y, bh, box_w, box_h, prefer_below=(m.category == "OBJEK"))

    _draw_translucent_box(canvas, lx, ly, lx + box_w, ly + box_h, alpha=0.82, border_bgr=color_bgr)
    for idx, text in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (lx + 8, ly + 18 + idx * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (245, 248, 255) if idx > 0 else color_bgr,
            1 if idx > 0 else 2,
            cv2.LINE_AA,
        )


def draw_mono_measurement(
    canvas: np.ndarray,
    m: MonoMeasurement,
    color_bgr: tuple[int, int, int],
) -> None:
    """Menggambar hasil estimasi Single Camera beserta catatan asumsinya."""
    H, W = canvas.shape[:2]
    x, y, bw, bh = m.bbox
    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color_bgr, 2, cv2.LINE_AA)

    lines = [
        f"[{m.category} - SINGLE] Jarak: {m.distance_cm:.1f} cm",
        f"Panjang/Lebar: {m.width_cm:.1f} cm | Tinggi: {m.height_cm:.1f} cm",
        f"Catatan: {m.assumption_note}",
    ]
    box_w = 320
    box_h = 62
    lx, ly = _pick_card_position(W, H, x, y, bh, box_w, box_h, prefer_below=(m.category == "OBJEK"))

    _draw_translucent_box(canvas, lx, ly, lx + box_w, ly + box_h, alpha=0.82, border_bgr=color_bgr)
    for idx, text in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (lx + 8, ly + 18 + idx * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (245, 245, 245) if idx > 0 else color_bgr,
            1 if idx > 0 else 2,
            cv2.LINE_AA,
        )


def draw_3d_ruler_overlay(canvas: np.ndarray, seg: Segment3DResult) -> None:
    """Menggambar garis penggaris 3D 2-titik beserta panjang Euclidean 3D dalam cm."""
    p1, p2 = seg.pt1_px, seg.pt2_px
    cv2.line(canvas, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, p1, 5, (0, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, p2, 5, (0, 200, 255), -1, cv2.LINE_AA)

    mx = (p1[0] + p2[0]) // 2
    my = (p1[1] + p2[1]) // 2
    H, W = canvas.shape[:2]
    bx = int(np.clip(mx - 125, 6, max(6, W - 260)))
    by = int(np.clip(my - 48, 6, max(6, H - 54)))

    _draw_translucent_box(canvas, bx, by, bx + 255, by + 46, alpha=0.82, border_bgr=(0, 255, 255))
    cv2.putText(
        canvas,
        f"PENGGARIS 3D: {seg.length_cm:.1f} cm",
        (bx + 8, by + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"dX={seg.dx_cm:.1f} dY={seg.dy_cm:.1f} dZ={seg.dz_cm:.1f} cm",
        (bx + 8, by + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def draw_footer_help(canvas: np.ndarray, text: str) -> None:
    H, W = canvas.shape[:2]
    _draw_translucent_box(canvas, 0, H - 28, W, H, bg_bgr=(12, 14, 18), alpha=0.82)
    cv2.putText(
        canvas,
        text,
        (12, H - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (210, 225, 245),
        1,
        cv2.LINE_AA,
    )
