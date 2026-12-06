from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PersonDetection:
    face_bbox: tuple[int, int, int, int]
    body_bbox: tuple[int, int, int, int]
    mask: np.ndarray | None = None


@dataclass
class ObjectDetection:
    bbox: tuple[int, int, int, int]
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
    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._tracker = None
        self._tracking_active = False
        self._last_obj_roi: tuple[int, int, int, int] | None = None
        self._person_tracker = None
        self._person_tracking_active = False
        self._last_person_roi: tuple[int, int, int, int] | None = None

    @staticmethod
    def _create_tracker():
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(getattr(cv2, "legacy", None), "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        return cv2.TrackerMIL_create()

    def set_manual_person_roi(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> None:
        x, y, w, h = [int(v) for v in roi]
        if w < 10 or h < 10:
            return
        tracker = self._create_tracker()
        tracker.init(frame_bgr, (x, y, w, h))
        self._person_tracker = tracker
        self._person_tracking_active = True
        self._last_person_roi = (x, y, w, h)

    def clear_manual_person_tracker(self) -> None:
        self._person_tracker = None
        self._person_tracking_active = False
        self._last_person_roi = None

    def set_manual_object_roi(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> None:
        x, y, w, h = [int(v) for v in roi]
        if w < 10 or h < 10:
            return
        tracker = self._create_tracker()
        tracker.init(frame_bgr, (x, y, w, h))
        self._tracker = tracker
        self._tracking_active = True
        self._last_obj_roi = (x, y, w, h)

    def clear_manual_tracker(self) -> None:
        self._tracker = None
        self._tracking_active = False
        self._last_obj_roi = None

    def clear_all_trackers(self) -> None:
        self.clear_manual_tracker()
        self.clear_manual_person_tracker()

    def detect_person(
        self,
        frame_bgr: np.ndarray,
        disp_px: np.ndarray | None = None,
        allow_auto: bool = True,
        update_tracker: bool = True,
    ) -> PersonDetection | None:
        H, W = frame_bgr.shape[:2]

        if self._person_tracking_active and self._person_tracker is not None:
            if update_tracker:
                ok, tracked_box = self._person_tracker.update(frame_bgr)
                if ok:
                    px, py, pw, ph = [int(round(v)) for v in tracked_box]
                    px = int(np.clip(px, 0, W - 2))
                    py = int(np.clip(py, 0, H - 2))
                    pw = int(np.clip(pw, 8, W - px))
                    ph = int(np.clip(ph, 8, H - py))
                    self._last_person_roi = (px, py, pw, ph)
                else:
                    self._person_tracking_active = False
                    self._last_person_roi = None
            if self._last_person_roi is not None:
                px, py, pw, ph = self._last_person_roi
                # Inti torso atas mencegah latar belakang di sela kaki merusak estimasi Z.
                tx = int(np.clip(px + int(0.25 * pw), 0, W - 2))
                ty = int(np.clip(py + int(0.14 * ph), 0, H - 2))
                tw = int(np.clip(max(12, int(0.50 * pw)), 2, W - tx))
                th = int(np.clip(max(12, int(0.42 * ph)), 2, H - ty))
                return PersonDetection(face_bbox=(tx, ty, tw, th), body_bbox=(px, py, pw, ph))

        if not allow_auto:
            return None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small_gray = cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        eq_small = cv2.equalizeHist(small_gray)

        faces_half = self._face_cascade.detectMultiScale(
            eq_small, scaleFactor=1.15, minNeighbors=5, minSize=(20, 20)
        )
        faces = [(x * 2, y * 2, w * 2, h * 2) for (x, y, w, h) in faces_half]

        if len(faces) > 0:
            faces_sorted = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
            fx, fy, fw, fh = [int(v) for v in faces_sorted[0]]
            face_box = (fx, fy, fw, fh)

            top_y = max(0, int(fy - 0.22 * fh))
            est_w = int(min(W - 4, 2.35 * fw))
            cx = fx + fw // 2
            bx = int(np.clip(cx - est_w // 2, 0, W - est_w))
            bot_y = min(H, int(fy + 3.4 * fh))

            body_box = (bx, top_y, min(W - bx, est_w), max(fh, bot_y - top_y))
            return PersonDetection(face_bbox=face_box, body_bbox=body_box)

        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (45, 134, 78), (255, 175, 128))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        head_candidates: list[tuple[int, int, int, int]] = []
        for c in cnts:
            if cv2.contourArea(c) < 900:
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
        allow_auto: bool = True,
        update_tracker: bool = True,
    ) -> ObjectDetection | None:
        H, W = frame_bgr.shape[:2]

        if self._tracking_active and self._tracker is not None:
            if update_tracker:
                ok, tracked_box = self._tracker.update(frame_bgr)
                if ok:
                    tx, ty, tw, th = [int(round(v)) for v in tracked_box]
                    tx = int(np.clip(tx, 0, W - 2))
                    ty = int(np.clip(ty, 0, H - 2))
                    tw = int(np.clip(tw, 8, W - tx))
                    th = int(np.clip(th, 8, H - ty))
                    self._last_obj_roi = (tx, ty, tw, th)
                else:
                    self._tracking_active = False
                    self._last_obj_roi = None
            if self._last_obj_roi is not None:
                return ObjectDetection(bbox=self._last_obj_roi, is_tracked=True)

        if not allow_auto:
            return None

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        vivid_mask = ((hsv[:, :, 1] > 62) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255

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
                    same_plane = disp_px[by0:by1, bx0:bx1] <= (d_person + 10.0)
                    vivid_mask[by0:by1, bx0:bx1][same_plane] = 0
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
            if person is not None and _boxes_iou((x, y, bw, bh), person.body_bbox) > 0.55:
                continue

            score = area * rect_fill
            if disp_px is not None:
                roi_d = disp_px[y : y + bh, x : x + bw]
                valid_d = roi_d[roi_d > 1.0]
                if valid_d.size < 20:
                    continue
                med_d = float(np.median(valid_d))
                if med_d < 22.0:
                    continue
                score *= 1.0 + 0.05 * med_d

            if score > best_score:
                best_score = score
                best_box = (x, y, bw, bh)
                mask_i = np.zeros((H, W), dtype=np.uint8)
                cv2.drawContours(mask_i, [cnt], -1, 255, -1)
                best_mask = mask_i

        if best_box is not None:
            return ObjectDetection(bbox=best_box, mask=best_mask, is_tracked=False)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 150)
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
