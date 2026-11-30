"""
Detektor & Pelacak Target dalam Video:
  1. Detektor Individu (Mahasiswa): mendeteksi wajah & area tubuh terlihat mahasiswa.
  2. Detektor & Pelacak Objek: mendukung pelacakan interaktif (CSRT Tracker saat dipilih mouse)
     maupun deteksi kontur objek menonjol secara otomatis (tanpa klik manual).
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PersonDetection:
    face_bbox: tuple[int, int, int, int]    # (fx, fy, fw, fh) untuk referensi wajah
    body_bbox: tuple[int, int, int, int]    # (bx, by, bw, bh) area individu dalam frame
    mask: np.ndarray | None = None


@dataclass
class ObjectDetection:
    bbox: tuple[int, int, int, int]         # (ox, oy, ow, oh)
    mask: np.ndarray | None = None
    is_tracked: bool = False


def _boxes_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1.0, union)


class SceneTargetAnalyzer:
    """Menganalisis keberadaan Individu (Mahasiswa) dan Objek pada citra video."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._tracker = None
        self._tracking_active = False

    def set_manual_object_roi(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> None:
        """Mengaktifkan pelacak CSRT pada kotak objek yang dipilih pengguna lewat mouse."""
        x, y, w, h = [int(v) for v in roi]
        if w < 10 or h < 10:
            return
        if hasattr(cv2, "TrackerCSRT_create"):
            tracker = cv2.TrackerCSRT_create()
        elif hasattr(getattr(cv2, "legacy", None), "TrackerCSRT_create"):
            tracker = cv2.legacy.TrackerCSRT_create()
        else:
            tracker = cv2.TrackerMIL_create()
        tracker.init(frame_bgr, (x, y, w, h))
        self._tracker = tracker
        self._tracking_active = True

    def clear_manual_tracker(self) -> None:
        self._tracker = None
        self._tracking_active = False

    def detect_person(
        self, frame_bgr: np.ndarray, disp_px: np.ndarray | None = None
    ) -> PersonDetection | None:
        """
        Mendeteksi individu (mahasiswa) di dalam video.
        Mengutamakan deteksi wajah + ekspansi siluet tubuh agar bekerja baik pada jarak duduk
        webcam (0.6 - 1.8 m) maupun berdiri penuh (1.8 - 3.5 m).
        """
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small_gray = cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        eq_small = cv2.equalizeHist(small_gray)

        faces_half = self._face_cascade.detectMultiScale(
            eq_small,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(20, 20),
        )
        faces = [(x * 2, y * 2, w * 2, h * 2) for (x, y, w, h) in faces_half]

        if len(faces) > 0:
            # Pilih wajah terbesar (mahasiswa utama di depan kamera)
            faces_sorted = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
            fx, fy, fw, fh = [int(v) for v in faces_sorted[0]]
            face_box = (fx, fy, fw, fh)

            # Tentukan batas atas kepala & batas bahu/tubuh menggunakan bantuan peta disparitas bila ada
            top_y = max(0, int(fy - 0.22 * fh))
            est_w = int(min(W - 4, 2.55 * fw))
            cx = fx + fw // 2
            bx = int(np.clip(cx - est_w // 2, 0, W - est_w))
            bot_y = min(H, int(fy + 3.8 * fh))

            if disp_px is not None:
                face_roi = disp_px[
                    max(0, fy + fh // 6) : min(H, fy + (5 * fh) // 6),
                    max(0, fx + fw // 6) : min(W, fx + (5 * fw) // 6),
                ]
                valid_f = face_roi[face_roi > 1.0]
                if valid_f.size >= 15:
                    d_ref = float(np.median(valid_f))
                    # Cari batas siluet vertikal & horizontal yang sebidang dengan tubuh mahasiswa
                    body_mask = (np.abs(disp_px - d_ref) <= max(3.5, 0.22 * d_ref)).astype(np.uint8)
                    col_slice = body_mask[top_y:, max(0, cx - est_w // 2) : min(W, cx + est_w // 2)]
                    row_fill = np.mean(col_slice, axis=1)
                    active_rows = np.where(row_fill > 0.22)[0]
                    if active_rows.size > 10:
                        bot_y = min(H, top_y + int(active_rows[-1]) + 4)

                    band = body_mask[top_y:bot_y, :]
                    col_fill = np.mean(band, axis=0)
                    # Batasi pencarian lebar di sekitar pusat tubuh agar tidak menyatu dengan objek terpisah
                    search_l = max(0, cx - int(1.65 * fw))
                    search_r = min(W, cx + int(1.65 * fw))
                    active_cols = np.where(col_fill[search_l:search_r] > 0.18)[0]
                    if active_cols.size > 10:
                        bx = search_l + int(active_cols[0])
                        est_w = max(fw, int(active_cols[-1] - active_cols[0] + 1))

            body_box = (bx, top_y, min(W - bx, est_w), max(fh, bot_y - top_y))
            return PersonDetection(face_bbox=face_box, body_bbox=body_box)

        # Fallback: deteksi siluet tubuh via HOG atau warna kulit oval kepala + bahu
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (45, 134, 78), (255, 175, 128))
        skin = cv2.morphologyEx(
            skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        skin = cv2.morphologyEx(
            skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        head_candidates: list[tuple[int, int, int, int]] = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 900:
                continue
            x, y, w, h = cv2.boundingRect(c)
            aspect = float(h) / max(1.0, float(w))
            if 0.85 <= aspect <= 1.85 and y < int(0.65 * H):
                head_candidates.append((x, y, w, h))

        if head_candidates:
            head_candidates.sort(key=lambda r: r[2] * r[3], reverse=True)
            fx, fy, fw, fh = head_candidates[0]
            face_box = (fx, fy, fw, fh)
            cx = fx + fw // 2
            bw = int(min(W - 4, 2.5 * fw))
            bx = int(np.clip(cx - bw // 2, 0, W - bw))
            by = max(0, int(fy - 0.15 * fh))
            bh = min(H - by, int(3.9 * fh))

            if disp_px is not None:
                head_disp = disp_px[fy : fy + fh, fx : fx + fw]
                vals = head_disp[head_disp > 1.0]
                if vals.size >= 15:
                    d_ref = float(np.median(vals))
                    mask_p = (np.abs(disp_px - d_ref) <= max(3.5, 0.20 * d_ref)).astype(np.uint8)
                    sub = mask_p[by:, bx : bx + bw]
                    rows = np.where(np.mean(sub, axis=1) > 0.22)[0]
                    if rows.size > 10:
                        bh = min(H - by, int(rows[-1]) + 4)
                    return PersonDetection(face_bbox=face_box, body_bbox=(bx, by, bw, bh), mask=mask_p)

            return PersonDetection(face_bbox=face_box, body_bbox=(bx, by, bw, bh))

        rects, _ = self._hog.detectMultiScale(frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.06)
        if len(rects) > 0:
            rects_sorted = sorted(rects, key=lambda r: r[2] * r[3], reverse=True)
            bx, by, bw, bh = [int(v) for v in rects_sorted[0]]
            fw = max(24, int(0.36 * bw))
            fh = max(28, int(0.22 * bh))
            fx = bx + (bw - fw) // 2
            fy = by + int(0.06 * bh)
            return PersonDetection(face_bbox=(fx, fy, fw, fh), body_bbox=(bx, by, bw, bh))

        return None

    def detect_object(
        self,
        frame_bgr: np.ndarray,
        person: PersonDetection | None = None,
        disp_px: np.ndarray | None = None,
    ) -> ObjectDetection | None:
        """
        Mendeteksi objek target di dalam video:
          - Prioritas 1: Pelacak CSRT aktif bila pengguna telah memilih kotak objek secara manual.
          - Prioritas 2: Deteksi otomatis objek menonjol berbasis saturasi warna, tepi kontur,
                         dan pemisahan bidang kedalaman dari tubuh mahasiswa.
        """
        H, W = frame_bgr.shape[:2]

        if self._tracking_active and self._tracker is not None:
            ok, tracked_box = self._tracker.update(frame_bgr)
            if ok:
                tx, ty, tw, th = [int(round(v)) for v in tracked_box]
                tx = int(np.clip(tx, 0, W - 2))
                ty = int(np.clip(ty, 0, H - 2))
                tw = int(np.clip(tw, 8, W - tx))
                th = int(np.clip(th, 8, H - ty))
                return ObjectDetection(bbox=(tx, ty, tw, th), is_tracked=True)
            self._tracking_active = False

        # Deteksi otomatis objek solid berwarna / bertepi tegas yang terpisah dari wajah/tubuh utama
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Masker area berwarna cukup jenuh atau kontras terhadap latar netral
        vivid_mask = ((sat > 62) & (val > 40)).astype(np.uint8) * 255

        # Pisahkan tubuh/pakaian mahasiswa dari kandidat objek, namun tetap izinkan objek yang dipegang di depan dada!
        if person is not None:
            fx, fy, fw, fh = person.face_bbox
            cv2.rectangle(
                vivid_mask,
                (max(0, fx - 8), max(0, fy - 8)),
                (min(W, fx + fw + 8), min(H, fy + fh + 8)),
                0,
                -1,
            )
            bx, by, bw, bh = person.body_bbox
            bx0, by0 = max(0, bx - 18), max(0, by - 10)
            bx1, by1 = min(W, bx + bw + 18), min(H, by + bh + 10)
            if disp_px is not None:
                f_roi = disp_px[max(0, fy) : min(H, fy + fh), max(0, fx) : min(W, fx + fw)]
                valid_f = f_roi[f_roi > 1.0]
                if valid_f.size >= 10:
                    d_person = float(np.median(valid_f))
                    sub_disp = disp_px[by0:by1, bx0:bx1]
                    same_plane_as_body = sub_disp <= (d_person + 10.0)
                    vivid_sub = vivid_mask[by0:by1, bx0:bx1]
                    vivid_sub[same_plane_as_body] = 0
                else:
                    cv2.rectangle(vivid_mask, (bx0, by0), (bx1, by1), 0, -1)
            else:
                cv2.rectangle(vivid_mask, (bx0, by0), (bx1, by1), 0, -1)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        vivid_mask = cv2.morphologyEx(vivid_mask, cv2.MORPH_OPEN, kernel)
        vivid_mask = cv2.morphologyEx(vivid_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(vivid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box: tuple[int, int, int, int] | None = None
        best_mask: np.ndarray | None = None
        best_score = -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 900 or area > 0.45 * (W * H):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 24 or bh < 24:
                continue

            rect_fill = area / float(bw * bh)
            if rect_fill < 0.42:
                continue

            # Abaikan bila kotak ini persis sama dengan keseluruhan siluet tubuh mahasiswa
            if person is not None and _boxes_iou((x, y, bw, bh), person.body_bbox) > 0.55:
                continue

            score = area * rect_fill
            if disp_px is not None:
                roi_d = disp_px[y : y + bh, x : x + bw]
                valid_d = roi_d[roi_d > 1.0]
                if valid_d.size > 20:
                    # Beri bobot lebih pada objek yang berada lebih dekat ke kamera (disparitas tinggi)
                    score *= 1.0 + 0.04 * float(np.median(valid_d))

            if score > best_score:
                best_score = score
                best_box = (x, y, bw, bh)
                mask_i = np.zeros((H, W), dtype=np.uint8)
                cv2.drawContours(mask_i, [cnt], -1, 255, -1)
                best_mask = mask_i

        if best_box is not None:
            return ObjectDetection(bbox=best_box, mask=best_mask, is_tracked=False)

        # Cadangan berbasis tepi Canny tertutup bila objek berwarna netral (mis. kotak putih/abu)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 55, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        if person is not None:
            bx, by, bw, bh = person.body_bbox
            cv2.rectangle(edges, (bx, by), (bx + bw, by + bh), 0, -1)

        cnts_e, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts_e, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if 1200 <= area <= 0.35 * (W * H):
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw >= 28 and bh >= 28:
                    return ObjectDetection(bbox=(x, y, bw, bh), is_tracked=False)

        return None
