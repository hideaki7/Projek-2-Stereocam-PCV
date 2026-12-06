from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


def _parse_source(src: str | int) -> str | int:
    if isinstance(src, int):
        return src
    s = str(src).strip()
    return int(s) if s.isdigit() else s


def _open_capture(src: str | int, width: int | None = None, height: int | None = None) -> cv2.VideoCapture:
    parsed = _parse_source(src)
    if isinstance(parsed, int):
        # DirectShow di Windows mempercepat inisialisasi webcam USB.
        cap = cv2.VideoCapture(parsed, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(parsed)
    else:
        cap = cv2.VideoCapture(parsed)

    if not cap.isOpened():
        raise RuntimeError(
            f"Gagal membuka sumber video/kamera: {src!r}. "
            "Pastikan webcam/DroidCam aktif atau path file video benar."
        )

    if isinstance(parsed, int):
        # MJPG mencegah rebutan bandwidth USB saat 2 webcam dibuka bersamaan.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if width is not None and height is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


@dataclass
class StereoStreamReader:
    mode: str = "dual"
    left_source: str | int = 0
    right_source: str | int | None = 1
    target_size: tuple[int, int] | None = (640, 480)
    loop_video: bool = False

    def __post_init__(self) -> None:
        self.mode = self.mode.lower().strip()
        if self.mode not in ("dual", "sbs"):
            raise ValueError("Mode aliran stereo harus 'dual' atau 'sbs'.")

        req_w = self.target_size[0] if self.target_size else None
        req_h = self.target_size[1] if self.target_size else None

        if self.mode == "sbs":
            sbs_w = req_w * 2 if req_w else None
            self._cap_left = _open_capture(self.left_source, sbs_w, req_h)
            self._cap_right = None
            self._is_file = not isinstance(_parse_source(self.left_source), int)
        else:
            if self.right_source is None:
                raise ValueError("Mode 'dual' membutuhkan left_source dan right_source.")
            self._cap_left = _open_capture(self.left_source, req_w, req_h)
            self._cap_right = _open_capture(self.right_source, req_w, req_h)
            self._is_file = (
                not isinstance(_parse_source(self.left_source), int)
                and not isinstance(_parse_source(self.right_source), int)
            )

    def read(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        if self.mode == "sbs":
            ok, combined = self._cap_left.read()
            if not ok or combined is None:
                if self.loop_video and self._is_file:
                    self._cap_left.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, combined = self._cap_left.read()
                if not ok or combined is None:
                    return False, None, None

            mid = combined.shape[1] // 2
            frame_l = combined[:, :mid].copy()
            frame_r = combined[:, mid:].copy()
        else:
            assert self._cap_right is not None
            # grab() keduanya lebih dulu agar selisih waktu antar lensa minimal.
            ok_l = self._cap_left.grab()
            ok_r = self._cap_right.grab()
            if not (ok_l and ok_r):
                if self.loop_video and self._is_file:
                    self._cap_left.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._cap_right.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok_l = self._cap_left.grab()
                    ok_r = self._cap_right.grab()
                if not (ok_l and ok_r):
                    return False, None, None

            ret_l, frame_l = self._cap_left.retrieve()
            ret_r, frame_r = self._cap_right.retrieve()
            if not (ret_l and ret_r) or frame_l is None or frame_r is None:
                return False, None, None

        if self.target_size is not None:
            tw, th = self.target_size
            if (frame_l.shape[1], frame_l.shape[0]) != (tw, th):
                frame_l = cv2.resize(frame_l, (tw, th), interpolation=cv2.INTER_AREA)
            if (frame_r.shape[1], frame_r.shape[0]) != (tw, th):
                frame_r = cv2.resize(frame_r, (tw, th), interpolation=cv2.INTER_AREA)

        return True, frame_l, frame_r

    def release(self) -> None:
        if getattr(self, "_cap_left", None) is not None:
            self._cap_left.release()
        if getattr(self, "_cap_right", None) is not None:
            self._cap_right.release()

    def __enter__(self) -> "StereoStreamReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def compute_sharpness_score(gray_img: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())
