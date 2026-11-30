"""
Estimator Kamera Tunggal / Monokular (Poin Tugas 3: Bandingkan dengan Single Kamera).
Menggunakan satu lensa saja (Kamera Kiri) dengan prinsip Triangle Similarity / Pinhole Prior.
Menunjukkan secara nyata kelebihan FPS kamera tunggal sekaligus keterbatasan utamanya
(Scale Ambiguity / ketergantungan pada asumsi ukuran referensi atau bidang jarak).
"""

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
    """
    Pipeline pengukuran berbasis kamera tunggal yang telah dikoreksi distorsinya.
    Hanya memproses 1 frame (tanpa pasangan kanan & tanpa perhitungan disparitas StereoSGBM).
    """

    def __init__(self, profile: StereoRigProfile, prior: MonocularPrior | None = None) -> None:
        self.prior = prior or MonocularPrior()
        self.image_size = profile.image_size

        new_K, _ = cv2.getOptimalNewCameraMatrix(
            profile.K_left, profile.dist_left, self.image_size, alpha=0.0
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

    def undistort_single(self, frame_left: np.ndarray) -> np.ndarray:
        if (frame_left.shape[1], frame_left.shape[0]) != self.image_size:
            frame_left = cv2.resize(frame_left, self.image_size, interpolation=cv2.INTER_AREA)
        return cv2.remap(frame_left, self._map_x, self._map_y, cv2.INTER_LINEAR)

    def measure_person_from_face(
        self,
        face_bbox: tuple[int, int, int, int],
        person_bbox: tuple[int, int, int, int],
    ) -> MonoMeasurement:
        """
        Menaksir jarak mahasiswa dari asumsi lebar wajah rata-rata manusia:
            Z_mono = (f_px * W_wajah_ref_cm) / lebar_wajah_piksel
        """
        _, _, fw, _ = face_bbox
        _, _, pw, ph = person_bbox
        z_person_cm = (self.focal_px * self.prior.reference_face_width_cm) / max(1.0, float(fw))
        w_person_cm = (float(pw) * z_person_cm) / self.focal_px
        h_person_cm = (float(ph) * z_person_cm) / self.focal_px

        return MonoMeasurement(
            category="MAHASISWA",
            bbox=person_bbox,
            distance_cm=z_person_cm,
            width_cm=w_person_cm,
            height_cm=h_person_cm,
            assumption_note=f"Asumsi W_wajah={self.prior.reference_face_width_cm:.1f}cm",
        )

    def measure_object_monocular(
        self,
        obj_bbox: tuple[int, int, int, int],
        estimated_person_dist_cm: float | None,
    ) -> MonoMeasurement:
        """
        Menaksir dimensi objek dengan kamera tunggal.
        Karena kamera tunggal buta terhadap kedalaman absolut objek yang ukurannya belum diketahui:
          - Bila lebar asli objek tidak diketahui, kamera tunggal terpaksa mengasumsikan objek
            berada pada bidang jarak yang sama dengan mahasiswa (coplanar) atau jarak fallback.
          - Akibatnya, saat objek dimajukan mendekati kamera (tidak sebidang dengan mahasiswa),
            kamera tunggal mengalami bias skala yang besar, berbeda dengan kamera stereo!
        """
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
