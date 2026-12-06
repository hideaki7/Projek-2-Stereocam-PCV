from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .calibrator import StereoRigProfile
from .config import MonocularPrior


@dataclass
class MonoMeasurement:
    category: str
    bbox: tuple[int, int, int, int]
    distance_cm: float
    width_cm: float
    height_cm: float
    assumption_note: str


class SingleCameraEstimator:
    def __init__(self, profile: StereoRigProfile, prior: MonocularPrior | None = None) -> None:
        self.prior = prior or MonocularPrior()
        self.image_size = profile.image_size

        new_K, _ = cv2.getOptimalNewCameraMatrix(
            profile.K_left, profile.dist_left, self.image_size, alpha=0.75
        )
        self.K_mono = new_K
        self.focal_px = float(0.5 * (new_K[0, 0] + new_K[1, 1]))
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(
            profile.K_left,
            profile.dist_left,
            None,
            new_K,
            self.image_size,
            cv2.CV_16SC2,
        )
        # Homografi bidang rektifikasi kiri (P1) -> monokular (K_mono) agar ROI tetap tepat.
        self._H_rect_to_mono = new_K @ profile.R1.T @ np.linalg.inv(profile.P1[:, :3])

    def map_rect_roi_to_mono(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = roi
        corners = np.array(
            [[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]], dtype=np.float32
        )
        mapped = cv2.perspectiveTransform(corners, self._H_rect_to_mono.astype(np.float32)).reshape(4, 2)
        W, H = self.image_size
        x0 = int(np.clip(np.min(mapped[:, 0]), 0, W - 2))
        y0 = int(np.clip(np.min(mapped[:, 1]), 0, H - 2))
        x1 = int(np.clip(np.max(mapped[:, 0]), x0 + 8, W - 1))
        y1 = int(np.clip(np.max(mapped[:, 1]), y0 + 8, H - 1))
        return (x0, y0, x1 - x0, y1 - y0)

    def undistort_single(self, frame_left: np.ndarray) -> np.ndarray:
        if (frame_left.shape[1], frame_left.shape[0]) != self.image_size:
            frame_left = cv2.resize(frame_left, self.image_size, interpolation=cv2.INTER_AREA)
        return cv2.remap(frame_left, self._map_x, self._map_y, cv2.INTER_LINEAR)

    def measure_person_from_face(
        self,
        face_bbox: tuple[int, int, int, int],
        person_bbox: tuple[int, int, int, int],
        is_manual_body: bool = False,
    ) -> MonoMeasurement:
        _, _, fw, _ = face_bbox
        _, _, pw, ph = person_bbox
        if is_manual_body:
            assumed_body_w_cm = 45.0
            z_person_cm = (self.focal_px * assumed_body_w_cm) / max(1.0, float(pw))
            note = f"Asumsi W_tubuh={assumed_body_w_cm:.0f}cm"
        else:
            z_person_cm = (self.focal_px * self.prior.reference_face_width_cm) / max(1.0, float(fw))
            note = f"Asumsi W_wajah={self.prior.reference_face_width_cm:.1f}cm"

        w_person_cm = (float(pw) * z_person_cm) / self.focal_px
        h_person_cm = (float(ph) * z_person_cm) / self.focal_px

        return MonoMeasurement(
            category="MAHASISWA",
            bbox=person_bbox,
            distance_cm=z_person_cm,
            width_cm=w_person_cm,
            height_cm=h_person_cm,
            assumption_note=note,
        )

    def measure_object_monocular(
        self,
        obj_bbox: tuple[int, int, int, int],
        estimated_person_dist_cm: float | None,
    ) -> MonoMeasurement:
        _, _, ow, oh = obj_bbox

        if self.prior.reference_known_object_width_cm is not None:
            known_w = self.prior.reference_known_object_width_cm
            z_obj_cm = (self.focal_px * known_w) / max(1.0, float(ow))
            w_obj_cm = known_w
            h_obj_cm = (float(oh) * z_obj_cm) / self.focal_px
            note = f"Wajib tahu lebar objek ({known_w:.1f}cm)"
        elif estimated_person_dist_cm is not None:
            z_obj_cm = estimated_person_dist_cm
            w_obj_cm = (float(ow) * z_obj_cm) / self.focal_px
            h_obj_cm = (float(oh) * z_obj_cm) / self.focal_px
            note = "Asumsi sebidang dgn mahasiswa"
        else:
            z_obj_cm = self.prior.fallback_object_distance_cm
            w_obj_cm = (float(ow) * z_obj_cm) / self.focal_px
            h_obj_cm = (float(oh) * z_obj_cm) / self.focal_px
            note = f"Asumsi jarak tetap {z_obj_cm:.0f}cm"

        return MonoMeasurement(
            category="OBJEK",
            bbox=obj_bbox,
            distance_cm=z_obj_cm,
            width_cm=w_obj_cm,
            height_cm=h_obj_cm,
            assumption_note=note,
        )
