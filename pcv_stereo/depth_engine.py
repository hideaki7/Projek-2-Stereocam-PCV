"""
Mesin Estimasi Kedalaman (Disparity-to-Depth) & Geometri 3D Stereo Kamera.
Menghitung Jarak (Z), Tinggi (H), Panjang/Lebar (W), serta Panjang Segmen 3D (L_3D)
secara real-time dari pasangan frame video yang telah direktifikasi.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .calibrator import StereoRigProfile
from .config import DisparityConfig


@dataclass
class Measurement3D:
    """Hasil pengukuran dimensi fisik suatu target (Objek maupun Individu/Mahasiswa)."""

    category: str              # 'MAHASISWA' atau 'OBJEK'
    bbox: tuple[int, int, int, int]  # (x, y, w, h) pada citra kiri terektifikasi
    distance_cm: float         # Jarak kamera ke target (Z) dalam cm
    width_cm: float            # Lebar / Panjang horizontal (X) dalam cm
    height_cm: float           # Tinggi vertikal (Y) dalam cm
    diagonal_cm: float         # Panjang diagonal bidang (cm)
    disparity_px: float        # Disparitas median pada permukaan target (piksel)
    valid_ratio: float         # Proporsi piksel disparitas valid pada area inti target


@dataclass
class Segment3DResult:
    """Hasil penggaris 3D 2-titik (mengukur Panjang/Lebar/Tinggi miring 3D secara bebas)."""

    pt1_px: tuple[int, int]
    pt2_px: tuple[int, int]
    xyz1_cm: tuple[float, float, float]
    xyz2_cm: tuple[float, float, float]
    length_cm: float
    dx_cm: float
    dy_cm: float
    dz_cm: float


class StereoMetricEngine:
    """Komputasi disparitas padat (StereoSGBM + opsional WLS) dan triangulasi metrik."""

    def __init__(self, profile: StereoRigProfile, disp_cfg: DisparityConfig | None = None) -> None:
        self.profile = profile
        self.cfg = disp_cfg or DisparityConfig()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._rebuild_matchers()

    def _rebuild_matchers(self) -> None:
        num_disp = self.cfg.validated_num_disparities()
        bs = max(3, int(self.cfg.block_size) | 1)  # Pastikan ganjil
        channels = 1  # Kita hitung pada citra grayscale agar FPS tinggi & stabil
        p1 = 8 * channels * bs * bs
        p2 = 32 * channels * bs * bs

        self._left_matcher = cv2.StereoSGBM_create(
            minDisparity=self.cfg.min_disparity,
            numDisparities=num_disp,
            blockSize=bs,
            P1=p1,
            P2=p2,
            disp12MaxDiff=self.cfg.disp12_max_diff,
            uniquenessRatio=self.cfg.uniqueness_ratio,
            speckleWindowSize=self.cfg.speckle_window_size,
            speckleRange=self.cfg.speckle_range,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        self._wls_available = hasattr(cv2, "ximgproc") and hasattr(
            cv2.ximgproc, "createDisparityWLSFilter"
        )
        if self._wls_available:
            self._right_matcher = cv2.ximgproc.createRightMatcher(self._left_matcher)
            self._wls_filter = cv2.ximgproc.createDisparityWLSFilter(
                matcher_left=self._left_matcher
            )
            self._wls_filter.setLambda(self.cfg.wls_lambda)
            self._wls_filter.setSigmaColor(self.cfg.wls_sigma)
        else:
            self._right_matcher = None
            self._wls_filter = None

    def toggle_wls(self) -> bool:
        self.cfg.use_wls_filter = not self.cfg.use_wls_filter
        return self.cfg.use_wls_filter and self._wls_available

    def rectify_pair(
        self, frame_left: np.ndarray, frame_right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Menghilangkan distorsi lensa & menyejajarkan bidang epipolar kiri-kanan."""
        w, h = self.profile.image_size
        if (frame_left.shape[1], frame_left.shape[0]) != (w, h):
            frame_left = cv2.resize(frame_left, (w, h), interpolation=cv2.INTER_AREA)
        if (frame_right.shape[1], frame_right.shape[0]) != (w, h):
            frame_right = cv2.resize(frame_right, (w, h), interpolation=cv2.INTER_AREA)

        rect_l = cv2.remap(frame_left, self.profile.map_lx, self.profile.map_ly, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_right, self.profile.map_rx, self.profile.map_ry, cv2.INTER_LINEAR)
        return rect_l, rect_r

    def compute_disparity(
        self, rect_left_bgr: np.ndarray, rect_right_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Menghasilkan peta disparitas dalam satuan piksel (float32) beserta citra grayscale.
        Menggunakan CLAHE ringan agar pencocokan tekstur tetap kuat pada pencahayaan kamar/kelas.
        """
        gray_l = cv2.cvtColor(rect_left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_right_bgr, cv2.COLOR_BGR2GRAY)

        eq_l = self._clahe.apply(gray_l)
        eq_r = self._clahe.apply(gray_r)

        disp_l_fixed = self._left_matcher.compute(eq_l, eq_r)
        if self.cfg.use_wls_filter and self._wls_available and self._wls_filter is not None:
            disp_r_fixed = self._right_matcher.compute(eq_r, eq_l)
            filtered_fixed = self._wls_filter.filter(disp_l_fixed, rect_left_bgr, None, disp_r_fixed)
            disp_px = filtered_fixed.astype(np.float32) / 16.0
        else:
            disp_px = disp_l_fixed.astype(np.float32) / 16.0

        return disp_px, eq_l, eq_r

    def colorize_disparity(self, disp_px: np.ndarray) -> np.ndarray:
        """Mengubah peta disparitas menjadi heatmap warna TURBO yang informatif."""
        max_d = float(self.cfg.validated_num_disparities())
        clipped = np.clip(disp_px, 0.0, max_d)
        norm_u8 = np.uint8((clipped / max_d) * 255.0)
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
        colored[disp_px <= 0.5] = (20, 20, 20)
        return colored

    def _refine_epipolar_patch_disparity(
        self,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        u: int,
        v: int,
        half_win: int = 9,
    ) -> float | None:
        """
        Pencocokan template 1D sub-piksel sepanjang baris epipolar horizontal v.
        Sangat akurat untuk titik tepi objek maupun penggaris 3D walaupun permukaan tengah objek polos.
        """
        h, w = gray_l.shape[:2]
        if u - half_win < 0 or u + half_win >= w or v - half_win < 0 or v + half_win >= h:
            return None

        templ = gray_l[v - half_win : v + half_win + 1, u - half_win : u + half_win + 1]
        if float(np.std(templ)) < 3.5:
            return None

        max_d = self.cfg.validated_num_disparities()
        u_min = max(half_win, u - max_d)
        u_max = u
        if u_max - u_min < 4:
            return None

        strip = gray_r[
            v - half_win : v + half_win + 1,
            u_min - half_win : u_max + half_win + 1,
        ]
        scores = cv2.matchTemplate(strip, templ, cv2.TM_CCOEFF_NORMED)[0]
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score < 0.55:
            return None

        # Interpolasi parabola sub-piksel di sekitar puncak korelasi
        sub_offset = 0.0
        if 0 < best_idx < len(scores) - 1:
            s_prev = float(scores[best_idx - 1])
            s_curr = best_score
            s_next = float(scores[best_idx + 1])
            denom = 2.0 * (s_prev - 2.0 * s_curr + s_next)
            if abs(denom) > 1e-6:
                sub_offset = float(np.clip((s_prev - s_next) / denom, -0.5, 0.5))

        u_right = float(u_min + best_idx) + sub_offset
        disp = float(u) - u_right
        return disp if disp > 0.8 else None

    def _estimate_box_disparity(
        self,
        disp_px: np.ndarray,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        bbox: tuple[int, int, int, int],
        foreground_mask: np.ndarray | None = None,
    ) -> tuple[float | None, float]:
        """
        Mengekstrak disparitas permukaan objek/mahasiswa secara tangguh (anti-bocor latar belakang).
        Menggabungkan area inti (core ROI) peta disparitas padat dan sampel titik bertekstur epipolar.
        """
        H, W = disp_px.shape[:2]
        x, y, bw, bh = bbox
        x0 = int(np.clip(x, 0, W - 1))
        y0 = int(np.clip(y, 0, H - 1))
        x1 = int(np.clip(x + bw, x0 + 1, W))
        y1 = int(np.clip(y + bh, y0 + 1, H))

        # Ambil area inti tengah (65% lebar x 65% tinggi) agar latar belakang di sudut kotak terabaikan
        pad_x = int(0.175 * (x1 - x0))
        pad_y = int(0.175 * (y1 - y0))
        cx0 = min(x0 + pad_x, x1 - 1)
        cy0 = min(y0 + pad_y, y1 - 1)
        cx1 = max(x1 - pad_x, cx0 + 1)
        cy1 = max(y1 - pad_y, cy0 + 1)

        roi_disp = disp_px[cy0:cy1, cx0:cx1]
        if foreground_mask is not None:
            roi_mask = foreground_mask[cy0:cy1, cx0:cx1] > 0
            valid_vals = roi_disp[(roi_disp > 1.0) & roi_mask]
            if valid_vals.size < 20:
                valid_vals = roi_disp[roi_disp > 1.0]
        else:
            valid_vals = roi_disp[roi_disp > 1.0]

        total_core = max(1, roi_disp.size)
        valid_ratio = float(valid_vals.size) / float(total_core)

        # Kumpulkan juga disparitas sub-piksel pada tepi & titik bertekstur di dalam kotak
        epipolar_samples: list[float] = []
        sample_us = np.linspace(x0 + 4, x1 - 5, num=5, dtype=int)
        sample_vs = np.linspace(y0 + 4, y1 - 5, num=5, dtype=int)
        for sv in sample_vs:
            for su in sample_us:
                d_ref = self._refine_epipolar_patch_disparity(gray_l, gray_r, int(su), int(sv))
                if d_ref is not None:
                    epipolar_samples.append(d_ref)

        if valid_vals.size >= 25:
            # Objek di depan latar belakang memiliki disparitas lebih besar daripada tembok di belakangnya.
            # Mengambil persentil ke-65 pada area inti menjaga akurasi permukaan depan objek/tubuh.
            dense_est = float(np.percentile(valid_vals, 65.0))
            if len(epipolar_samples) >= 3:
                epi_est = float(np.percentile(epipolar_samples, 60.0))
                if abs(dense_est - epi_est) / max(1.0, epi_est) < 0.20:
                    return 0.5 * (dense_est + epi_est), max(valid_ratio, 0.7)
                return epi_est, max(valid_ratio, 0.65)
            return dense_est, valid_ratio

        if epipolar_samples:
            return float(np.median(epipolar_samples)), 0.5

        return None, 0.0

    def disparity_to_distance_cm(self, disparity_val: float) -> float:
        """Rumus triangulasi kamera stereo sejajar: Z = (f * B) / d."""
        f_px = self.profile.focal_rectified_px
        b_cm = self.profile.baseline_cm
        return (f_px * b_cm) / max(0.5, float(disparity_val))

    def pixel_to_3d_cm(self, u: float, v: float, disparity_val: float) -> tuple[float, float, float]:
        """Memetakan piksel (u, v) dan disparitas d menjadi koordinat 3D dunia nyata (X, Y, Z) dalam cm."""
        f_px = self.profile.focal_rectified_px
        cx, cy = self.profile.principal_point_rectified
        z_cm = self.disparity_to_distance_cm(disparity_val)
        x_cm = ((float(u) - cx) * z_cm) / f_px
        y_cm = ((float(v) - cy) * z_cm) / f_px
        return x_cm, y_cm, z_cm

    def measure_bbox(
        self,
        category: str,
        bbox: tuple[int, int, int, int],
        disp_px: np.ndarray,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        foreground_mask: np.ndarray | None = None,
    ) -> Measurement3D | None:
        """
        Menghitung Jarak (Z), Panjang/Lebar (W), Tinggi (H), dan Diagonal dari suatu bounding box.
        """
        d_est, valid_ratio = self._estimate_box_disparity(
            disp_px, gray_l, gray_r, bbox, foreground_mask=foreground_mask
        )
        if d_est is None or d_est <= 0.8:
            return None

        x, y, bw, bh = bbox
        f_px = self.profile.focal_rectified_px
        z_cm = self.disparity_to_distance_cm(d_est)
        width_cm = (float(bw) * z_cm) / f_px
        height_cm = (float(bh) * z_cm) / f_px
        diag_cm = float(np.hypot(width_cm, height_cm))

        return Measurement3D(
            category=category,
            bbox=bbox,
            distance_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            diagonal_cm=diag_cm,
            disparity_px=d_est,
            valid_ratio=valid_ratio,
        )

    def measure_3d_segment(
        self,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        disp_px: np.ndarray,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
    ) -> Segment3DResult | None:
        """
        Mengukur jarak Euclidean 3D sejati antara dua titik sudut sembarang yang diklik pengguna.
        Berguna untuk mengukur Panjang / Lebar / Tinggi objek yang posisinya miring terhadap kamera.
        """
        H, W = disp_px.shape[:2]

        def _point_disp(pt: tuple[int, int]) -> float | None:
            u = int(np.clip(pt[0], 0, W - 1))
            v = int(np.clip(pt[1], 0, H - 1))
            d_sub = self._refine_epipolar_patch_disparity(gray_l, gray_r, u, v, half_win=9)
            if d_sub is not None:
                return d_sub
            patch = disp_px[max(0, v - 4) : min(H, v + 5), max(0, u - 4) : min(W, u + 5)]
            vals = patch[patch > 1.0]
            if vals.size > 0:
                return float(np.median(vals))
            return None

        d1 = _point_disp(pt1)
        d2 = _point_disp(pt2)
        if d1 is None or d2 is None:
            return None

        xyz1 = self.pixel_to_3d_cm(pt1[0], pt1[1], d1)
        xyz2 = self.pixel_to_3d_cm(pt2[0], pt2[1], d2)
        dx = xyz2[0] - xyz1[0]
        dy = xyz2[1] - xyz1[1]
        dz = xyz2[2] - xyz1[2]
        length_3d = float(np.sqrt(dx * dx + dy * dy + dz * dz))

        return Segment3DResult(
            pt1_px=pt1,
            pt2_px=pt2,
            xyz1_cm=xyz1,
            xyz2_cm=xyz2,
            length_cm=length_3d,
            dx_cm=abs(dx),
            dy_cm=abs(dy),
            dz_cm=abs(dz),
        )
