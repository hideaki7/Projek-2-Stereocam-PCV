from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .calibrator import StereoRigProfile
from .config import DisparityConfig, UI_FONT


@dataclass
class Measurement3D:
    category: str
    bbox: tuple[int, int, int, int]
    distance_cm: float
    width_cm: float
    height_cm: float
    diagonal_cm: float
    disparity_px: float
    valid_ratio: float


@dataclass
class Segment3DResult:
    pt1_px: tuple[int, int]
    pt2_px: tuple[int, int]
    xyz1_cm: tuple[float, float, float]
    xyz2_cm: tuple[float, float, float]
    length_cm: float
    dx_cm: float
    dy_cm: float
    dz_cm: float


class StereoMetricEngine:
    DEPTH_MODES = ("sgbm_wls", "sgbm_hq", "bm_wls", "sgbm_fast")
    DEPTH_LABELS = {
        "sgbm_wls": "SGBM+WLS",
        "sgbm_hq": "SGBM-HQ+WLS",
        "bm_wls": "StereoBM+WLS",
        "sgbm_fast": "SGBM-FAST",
    }

    def __init__(
        self,
        profile: StereoRigProfile,
        disp_cfg: DisparityConfig | None = None,
        depth_mode: str | None = None,
    ) -> None:
        self.profile = profile
        self.cfg = disp_cfg or DisparityConfig()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if depth_mode is not None and depth_mode in self.DEPTH_MODES:
            self.depth_mode = depth_mode
        else:
            self.depth_mode = "sgbm_wls" if self.cfg.use_wls_filter else "sgbm_fast"
        self._rebuild_matchers()

    def _rebuild_matchers(self) -> None:
        num_disp = self.cfg.validated_num_disparities()
        self._wls_available = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "createDisparityWLSFilter")
        self._use_color_input = False

        if self.depth_mode == "bm_wls":
            matcher = cv2.StereoBM_create(numDisparities=num_disp, blockSize=15)
            matcher.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
            matcher.setPreFilterCap(31)
            matcher.setTextureThreshold(10)
            matcher.setUniquenessRatio(12)
            matcher.setSpeckleWindowSize(120)
            matcher.setSpeckleRange(32)
            matcher.setDisp12MaxDiff(1)
            self._left_matcher = matcher
            wls_lambda, wls_sigma = 10000.0, 1.5
        elif self.depth_mode == "sgbm_hq":
            bs = 9
            self._use_color_input = True
            self._left_matcher = cv2.StereoSGBM_create(
                minDisparity=self.cfg.min_disparity,
                numDisparities=num_disp,
                blockSize=bs,
                P1=8 * 3 * bs * bs,
                P2=32 * 3 * bs * bs,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=150,
                speckleRange=2,
                preFilterCap=63,
                mode=cv2.STEREO_SGBM_MODE_HH4,
            )
            wls_lambda, wls_sigma = 16000.0, 1.2
        else:
            bs = max(7, int(self.cfg.block_size) | 1)
            self._left_matcher = cv2.StereoSGBM_create(
                minDisparity=self.cfg.min_disparity,
                numDisparities=num_disp,
                blockSize=bs,
                P1=8 * 1 * bs * bs,
                P2=32 * 1 * bs * bs,
                disp12MaxDiff=self.cfg.disp12_max_diff,
                uniquenessRatio=self.cfg.uniqueness_ratio,
                speckleWindowSize=120,
                speckleRange=self.cfg.speckle_range,
                preFilterCap=63,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
            wls_lambda, wls_sigma = 12000.0, 1.3

        use_wls = self.depth_mode != "sgbm_fast"
        self.cfg.use_wls_filter = use_wls
        if self._wls_available and use_wls:
            self._right_matcher = cv2.ximgproc.createRightMatcher(self._left_matcher)
            self._wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=self._left_matcher)
            self._wls_filter.setLambda(wls_lambda)
            self._wls_filter.setSigmaColor(wls_sigma)
        else:
            self._right_matcher = None
            self._wls_filter = None

    @property
    def depth_mode_label(self) -> str:
        return self.DEPTH_LABELS.get(self.depth_mode, self.depth_mode)

    def set_depth_mode(self, mode: str) -> str:
        if mode not in self.DEPTH_MODES:
            raise ValueError(f"Mode depth tidak dikenal: {mode}")
        self.depth_mode = mode
        self._rebuild_matchers()
        return self.depth_mode_label

    def cycle_depth_mode(self) -> str:
        idx = self.DEPTH_MODES.index(self.depth_mode)
        return self.set_depth_mode(self.DEPTH_MODES[(idx + 1) % len(self.DEPTH_MODES)])

    def toggle_wls(self) -> bool:
        if self.depth_mode == "sgbm_fast":
            self.set_depth_mode("sgbm_wls")
            return self._wls_available
        self.set_depth_mode("sgbm_fast")
        return False

    def rectify_pair(
        self, frame_left: np.ndarray, frame_right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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
        gray_l = cv2.cvtColor(rect_left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_right_bgr, cv2.COLOR_BGR2GRAY)

        eq_l = self._clahe.apply(gray_l)
        eq_r = self._clahe.apply(gray_r)

        if self._use_color_input:
            in_l = cv2.GaussianBlur(rect_left_bgr, (3, 3), 0)
            in_r = cv2.GaussianBlur(rect_right_bgr, (3, 3), 0)
        else:
            in_l = cv2.GaussianBlur(eq_l, (3, 3), 0)
            in_r = cv2.GaussianBlur(eq_r, (3, 3), 0)

        disp_l_fixed = self._left_matcher.compute(in_l, in_r)
        if self._wls_filter is not None and self._right_matcher is not None:
            disp_r_fixed = self._right_matcher.compute(in_r, in_l)
            filtered_fixed = self._wls_filter.filter(disp_l_fixed, rect_left_bgr, None, disp_r_fixed)
            disp_px = filtered_fixed.astype(np.float32) / 16.0
        else:
            disp_px = disp_l_fixed.astype(np.float32) / 16.0

        disp_px = cv2.medianBlur(disp_px, 5)
        return disp_px, eq_l, eq_r

    def colorize_disparity(self, disp_px: np.ndarray) -> np.ndarray:
        max_d = float(self.cfg.validated_num_disparities())
        norm_u8 = np.uint8((np.clip(disp_px, 0.0, max_d) / max_d) * 255.0)
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
        colored[disp_px <= 0.5] = (20, 20, 20)
        return colored

    def colorize_depth_map(
        self, disp_px: np.ndarray, min_cm: float = 50.0, max_cm: float = 550.0
    ) -> np.ndarray:
        f_px = self.profile.focal_rectified_px
        b_cm = self.profile.baseline_cm
        valid = disp_px > 1.0

        depth_cm = np.full(disp_px.shape, max_cm, dtype=np.float32)
        depth_cm[valid] = (f_px * b_cm) / disp_px[valid]

        # Skala logaritmik menjaga kontras visual baik pada jarak dekat maupun berdiri 3-4 m.
        clipped = np.clip(depth_cm, min_cm, max_cm)
        log_min, log_max = float(np.log(min_cm)), float(np.log(max_cm))
        norm = 1.0 - (np.log(clipped) - log_min) / max(1e-5, log_max - log_min)
        norm_u8 = np.uint8(np.clip(norm * 255.0, 0, 255))
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
        colored[~valid] = (18, 18, 22)

        H, W = colored.shape[:2]
        bar_w = 18
        bar_x0 = W - 62
        bar_y0, bar_y1 = 48, H - 44
        bar_h = max(20, bar_y1 - bar_y0)
        grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
        bar_rgb = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cv2.COLORMAP_TURBO)

        cv2.rectangle(colored, (bar_x0 - 6, bar_y0 - 8), (W - 4, bar_y1 + 8), (18, 20, 26), -1)
        colored[bar_y0:bar_y1, bar_x0 : bar_x0 + bar_w] = bar_rgb
        cv2.rectangle(colored, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y1), (200, 200, 200), 1)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(bar_y0 + frac * (bar_h - 1))
            z_cm = float(np.exp(log_min + frac * (log_max - log_min)))
            cv2.putText(
                colored,
                f"{z_cm / 100.0:.1f}m",
                (bar_x0 + bar_w + 4, yy + 4),
                UI_FONT,
                0.38,
                (235, 235, 240),
                1,
                cv2.LINE_AA,
            )
        return colored

    def _refine_epipolar_patch_disparity(
        self,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        u: int,
        v: int,
        half_win: int = 9,
    ) -> float | None:
        h, w = gray_l.shape[:2]
        if u - half_win < 0 or u + half_win >= w or v - half_win < 0 or v + half_win >= h:
            return None

        templ = gray_l[v - half_win : v + half_win + 1, u - half_win : u + half_win + 1]
        if float(np.std(templ)) < 3.5:
            return None

        max_d = self.cfg.validated_num_disparities()
        u_min = max(half_win, u - max_d)
        if u - u_min < 4:
            return None

        strip = gray_r[v - half_win : v + half_win + 1, u_min - half_win : u + half_win + 1]
        scores = cv2.matchTemplate(strip, templ, cv2.TM_CCOEFF_NORMED)[0]
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score < 0.55:
            return None

        sub_offset = 0.0
        if 0 < best_idx < len(scores) - 1:
            s_prev = float(scores[best_idx - 1])
            s_next = float(scores[best_idx + 1])
            denom = 2.0 * (s_prev - 2.0 * best_score + s_next)
            if abs(denom) > 1e-6:
                sub_offset = float(np.clip((s_prev - s_next) / denom, -0.5, 0.5))

        disp = float(u) - (float(u_min + best_idx) + sub_offset)
        return disp if disp > 0.8 else None

    def _estimate_box_disparity(
        self,
        disp_px: np.ndarray,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        bbox: tuple[int, int, int, int],
        foreground_mask: np.ndarray | None = None,
    ) -> tuple[float | None, float]:
        H, W = disp_px.shape[:2]
        x, y, bw, bh = bbox
        x0 = int(np.clip(x, 0, W - 1))
        y0 = int(np.clip(y, 0, H - 1))
        x1 = int(np.clip(x + bw, x0 + 1, W))
        y1 = int(np.clip(y + bh, y0 + 1, H))

        # Pakai area inti 65% agar latar belakang di sudut kotak tidak masuk rata-rata Z.
        pad_x = int(0.175 * (x1 - x0))
        pad_y = int(0.175 * (y1 - y0))
        cx0, cy0 = min(x0 + pad_x, x1 - 1), min(y0 + pad_y, y1 - 1)
        cx1, cy1 = max(x1 - pad_x, cx0 + 1), max(y1 - pad_y, cy0 + 1)

        roi_disp = disp_px[cy0:cy1, cx0:cx1]
        if foreground_mask is not None:
            roi_mask = foreground_mask[cy0:cy1, cx0:cx1] > 0
            valid_vals = roi_disp[(roi_disp > 1.0) & roi_mask]
            if valid_vals.size < 20:
                valid_vals = roi_disp[roi_disp > 1.0]
        else:
            valid_vals = roi_disp[roi_disp > 1.0]

        valid_ratio = float(valid_vals.size) / float(max(1, roi_disp.size))

        epipolar_samples: list[float] = []
        for sv in np.linspace(y0 + 4, y1 - 5, num=5, dtype=int):
            for su in np.linspace(x0 + 4, x1 - 5, num=5, dtype=int):
                d_ref = self._refine_epipolar_patch_disparity(gray_l, gray_r, int(su), int(sv))
                if d_ref is not None:
                    epipolar_samples.append(d_ref)

        if valid_vals.size >= 25:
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
        return (self.profile.focal_rectified_px * self.profile.baseline_cm) / max(0.5, float(disparity_val))

    def pixel_to_3d_cm(self, u: float, v: float, disparity_val: float) -> tuple[float, float, float]:
        f_px = self.profile.focal_rectified_px
        cx, cy = self.profile.principal_point_rectified
        z_cm = self.disparity_to_distance_cm(disparity_val)
        return ((float(u) - cx) * z_cm) / f_px, ((float(v) - cy) * z_cm) / f_px, z_cm

    def measure_bbox(
        self,
        category: str,
        bbox: tuple[int, int, int, int],
        disp_px: np.ndarray,
        gray_l: np.ndarray,
        gray_r: np.ndarray,
        foreground_mask: np.ndarray | None = None,
        depth_bbox: tuple[int, int, int, int] | None = None,
    ) -> Measurement3D | None:
        sample_box = depth_bbox if depth_bbox is not None else bbox
        d_est, valid_ratio = self._estimate_box_disparity(
            disp_px, gray_l, gray_r, sample_box, foreground_mask=foreground_mask
        )
        if d_est is None or d_est <= 0.8:
            return None

        _, _, bw, bh = bbox
        f_px = self.profile.focal_rectified_px
        z_cm = self.disparity_to_distance_cm(d_est)
        width_cm = (float(bw) * z_cm) / f_px
        height_cm = (float(bh) * z_cm) / f_px

        return Measurement3D(
            category=category,
            bbox=bbox,
            distance_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            diagonal_cm=float(np.hypot(width_cm, height_cm)),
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
        H, W = disp_px.shape[:2]

        def _point_disp(pt: tuple[int, int]) -> float | None:
            u = int(np.clip(pt[0], 0, W - 1))
            v = int(np.clip(pt[1], 0, H - 1))
            d_sub = self._refine_epipolar_patch_disparity(gray_l, gray_r, u, v, half_win=9)
            if d_sub is not None:
                return d_sub
            patch = disp_px[max(0, v - 4) : min(H, v + 5), max(0, u - 4) : min(W, u + 5)]
            vals = patch[patch > 1.0]
            return float(np.median(vals)) if vals.size > 0 else None

        d1 = _point_disp(pt1)
        d2 = _point_disp(pt2)
        if d1 is None or d2 is None:
            return None

        xyz1 = self.pixel_to_3d_cm(pt1[0], pt1[1], d1)
        xyz2 = self.pixel_to_3d_cm(pt2[0], pt2[1], d2)
        dx, dy, dz = xyz2[0] - xyz1[0], xyz2[1] - xyz1[1], xyz2[2] - xyz1[2]

        return Segment3DResult(
            pt1_px=pt1,
            pt2_px=pt2,
            xyz1_cm=xyz1,
            xyz2_cm=xyz2,
            length_cm=float(np.sqrt(dx * dx + dy * dy + dz * dz)),
            dx_cm=abs(dx),
            dy_cm=abs(dy),
            dz_cm=abs(dz),
        )
