"""
Modul Kalibrasi Stereo Kamera Metrik berbasis Papan Catur (Poin Tugas 0).
Menghitung parameter intrinsik masing-masing lensa, parameter ekstrinsik antar-kamera
(rotasi R, translasi T, baseline fisik B dalam mm/cm), transformasi rektifikasi Bouguet,
serta peta pemetaan piksel (undistort-rectify lookup maps) dan grafik evaluasi error.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import BoardSpec


@dataclass
class StereoRigProfile:
    """Profil hasil kalibrasi stereo kamera yang siap dipakai pada tahap pengukuran video."""

    image_size: tuple[int, int]  # (width, height)
    K_left: np.ndarray
    dist_left: np.ndarray
    K_right: np.ndarray
    dist_right: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    map_lx: np.ndarray
    map_ly: np.ndarray
    map_rx: np.ndarray
    map_ry: np.ndarray
    rms_left: float
    rms_right: float
    rms_stereo: float
    used_pairs: int

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def baseline_cm(self) -> float:
        return self.baseline_mm / 10.0

    @property
    def focal_rectified_px(self) -> float:
        return float(self.P1[0, 0])

    @property
    def principal_point_rectified(self) -> tuple[float, float]:
        return float(self.P1[0, 2]), float(self.P1[1, 2])

    def save(self, npz_path: Path, json_path: Path | None = None) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            image_size=np.array(self.image_size, dtype=np.int32),
            K_left=self.K_left,
            dist_left=self.dist_left,
            K_right=self.K_right,
            dist_right=self.dist_right,
            R=self.R,
            T=self.T,
            R1=self.R1,
            R2=self.R2,
            P1=self.P1,
            P2=self.P2,
            Q=self.Q,
            map_lx=self.map_lx,
            map_ly=self.map_ly,
            map_rx=self.map_rx,
            map_ry=self.map_ry,
            metrics=np.array(
                [self.rms_left, self.rms_right, self.rms_stereo, float(self.used_pairs)],
                dtype=np.float64,
            ),
        )

        if json_path is not None:
            cx, cy = self.principal_point_rectified
            summary = {
                "resolusi_citra_px": {"lebar": self.image_size[0], "tinggi": self.image_size[1]},
                "jumlah_pasangan_valid": self.used_pairs,
                "evaluasi_error_piksel": {
                    "rms_kamera_kiri": round(self.rms_left, 4),
                    "rms_kamera_kanan": round(self.rms_right, 4),
                    "rms_stereo_gabungan": round(self.rms_stereo, 4),
                },
                "geometri_stereo_metrik": {
                    "baseline_mm": round(self.baseline_mm, 2),
                    "baseline_cm": round(self.baseline_cm, 2),
                    "focal_length_terektifikasi_px": round(self.focal_rectified_px, 2),
                    "titik_pusat_optik_terektifikasi_px": [round(cx, 2), round(cy, 2)],
                },
                "matriks_intrinsik_kiri": np.round(self.K_left, 4).tolist(),
                "koefisien_distorsi_kiri": np.round(self.dist_left.ravel(), 6).tolist(),
                "matriks_intrinsik_kanan": np.round(self.K_right, 4).tolist(),
                "koefisien_distorsi_kanan": np.round(self.dist_right.ravel(), 6).tolist(),
                "rotasi_antar_kamera_R": np.round(self.R, 6).tolist(),
                "translasi_antar_kamera_T_mm": np.round(self.T.ravel(), 3).tolist(),
            }
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, npz_path: Path) -> "StereoRigProfile":
        if not npz_path.exists():
            raise FileNotFoundError(
                f"File profil kalibrasi belum ditemukan di {npz_path}. "
                "Jalankan skrip '02_kalibrasi_stereo.py' terlebih dahulu."
            )
        archive = np.load(npz_path)
        img_sz = tuple(int(v) for v in archive["image_size"])
        metrics = archive["metrics"]
        return cls(
            image_size=(img_sz[0], img_sz[1]),
            K_left=archive["K_left"],
            dist_left=archive["dist_left"],
            K_right=archive["K_right"],
            dist_right=archive["dist_right"],
            R=archive["R"],
            T=archive["T"],
            R1=archive["R1"],
            R2=archive["R2"],
            P1=archive["P1"],
            P2=archive["P2"],
            Q=archive["Q"],
            map_lx=archive["map_lx"],
            map_ly=archive["map_ly"],
            map_rx=archive["map_rx"],
            map_ry=archive["map_ry"],
            rms_left=float(metrics[0]),
            rms_right=float(metrics[1]),
            rms_stereo=float(metrics[2]),
            used_pairs=int(round(metrics[3])),
        )


def detect_checkerboard_corners(
    gray_image: np.ndarray,
    board: BoardSpec,
    exhaustive: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """
    Mendeteksi titik sudut dalam papan catur dengan akurasi sub-piksel.
    Mengutamakan detektor sektor modern (SB) dan fallback ke metode klasik + cornerSubPix.
    """
    pattern = board.pattern_size
    sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE
    if exhaustive:
        sb_flags |= cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

    found, corners = cv2.findChessboardCornersSB(gray_image, pattern, flags=sb_flags)
    if found and corners is not None:
        return True, corners.astype(np.float32).reshape(-1, 1, 2)

    classic_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray_image, pattern, flags=classic_flags)
    if found and corners is not None:
        refine_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        refined = cv2.cornerSubPix(gray_image, corners, (11, 11), (-1, -1), refine_crit)
        return True, refined.astype(np.float32).reshape(-1, 1, 2)

    return False, None


@dataclass
class PairObservation:
    pair_name: str
    left_path: Path
    right_path: Path
    corners_left: np.ndarray
    corners_right: np.ndarray
    err_left: float = 0.0
    err_right: float = 0.0

    @property
    def mean_err(self) -> float:
        return 0.5 * (self.err_left + self.err_right)


class MetricStereoCalibrator:
    """Pipeline kalibrasi stereo metrik lengkap dengan penyaringan pasangan outlier."""

    def __init__(self, board: BoardSpec, outlier_keep_fraction: float = 0.85) -> None:
        self.board = board
        self.outlier_keep_fraction = float(np.clip(outlier_keep_fraction, 0.5, 1.0))

    @staticmethod
    def _pair_image_files(left_dir: Path, right_dir: Path) -> list[tuple[Path, Path]]:
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        left_files = sorted(p for p in left_dir.iterdir() if p.suffix.lower() in exts)
        right_files = sorted(p for p in right_dir.iterdir() if p.suffix.lower() in exts)
        if not left_files or not right_files:
            raise RuntimeError(
                f"Folder kalibrasi kosong ({left_dir} / {right_dir}). "
                "Ambil minimal 12-20 pasang citra papan catur atau jalankan simulasi demo."
            )

        right_by_name = {p.name: p for p in right_files}
        matched: list[tuple[Path, Path]] = []
        for lp in left_files:
            if lp.name in right_by_name:
                matched.append((lp, right_by_name[lp.name]))

        if not matched and len(left_files) == len(right_files):
            matched = list(zip(left_files, right_files))

        if len(matched) < 6:
            raise RuntimeError(
                f"Hanya ditemukan {len(matched)} pasang citra yang cocok. "
                "Dibutuhkan minimal 8-15 pasang untuk kalibrasi yang stabil."
            )
        return matched

    @staticmethod
    def _compute_reprojection_stats(
        obj_pts: list[np.ndarray],
        img_pts: list[np.ndarray],
        rvecs: list[np.ndarray] | tuple[np.ndarray, ...],
        tvecs: list[np.ndarray] | tuple[np.ndarray, ...],
        K: np.ndarray,
        dist: np.ndarray,
    ) -> tuple[list[float], np.ndarray]:
        per_view_rms: list[float] = []
        residuals_all: list[np.ndarray] = []
        for obj, img, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
            proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
            diff = img.reshape(-1, 2) - proj.reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
            per_view_rms.append(rms)
            residuals_all.append(diff)
        return per_view_rms, np.vstack(residuals_all)

    def calibrate_from_folders(
        self,
        left_dir: Path,
        right_dir: Path,
        diagnostics_dir: Path | None = None,
        rectify_alpha: float = 0.0,
    ) -> StereoRigProfile:
        pairs = self._pair_image_files(left_dir, right_dir)
        template_3d = self.board.build_object_grid_mm()

        observations: list[PairObservation] = []
        image_size: tuple[int, int] | None = None

        for lp, rp in pairs:
            img_l = cv2.imread(str(lp), cv2.IMREAD_COLOR)
            img_r = cv2.imread(str(rp), cv2.IMREAD_COLOR)
            if img_l is None or img_r is None:
                continue

            h, w = img_l.shape[:2]
            if (img_r.shape[1], img_r.shape[0]) != (w, h):
                img_r = cv2.resize(img_r, (w, h), interpolation=cv2.INTER_AREA)

            if image_size is None:
                image_size = (w, h)
            elif image_size != (w, h):
                img_l = cv2.resize(img_l, image_size, interpolation=cv2.INTER_AREA)
                img_r = cv2.resize(img_r, image_size, interpolation=cv2.INTER_AREA)

            gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

            ok_l, pts_l = detect_checkerboard_corners(gray_l, self.board, exhaustive=True)
            ok_r, pts_r = detect_checkerboard_corners(gray_r, self.board, exhaustive=True)
            if ok_l and ok_r and pts_l is not None and pts_r is not None:
                observations.append(
                    PairObservation(
                        pair_name=lp.stem,
                        left_path=lp,
                        right_path=rp,
                        corners_left=pts_l,
                        corners_right=pts_r,
                    )
                )

        if image_size is None or len(observations) < 6:
            raise RuntimeError(
                f"Sudut papan catur {self.board.inner_cols}x{self.board.inner_rows} "
                f"hanya terdeteksi pada {len(observations)} pasang gambar (minimal 6). "
                "Pastikan pencahayaan merata, papan tidak terpotong frame, dan ukuran kolom/baris sesuai."
            )

        # Tahap 1: Kalibrasi intrinsik awal masing-masing kamera
        def _run_intrinsics(obs_subset: list[PairObservation]):
            objs = [template_3d for _ in obs_subset]
            pts_l_list = [o.corners_left for o in obs_subset]
            pts_r_list = [o.corners_right for o in obs_subset]
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)

            rms_l, K_l, d_l, rv_l, tv_l = cv2.calibrateCamera(
                objs, pts_l_list, image_size, None, None, criteria=term
            )
            rms_r, K_r, d_r, rv_r, tv_r = cv2.calibrateCamera(
                objs, pts_r_list, image_size, None, None, criteria=term
            )
            err_l_list, res_l = self._compute_reprojection_stats(objs, pts_l_list, rv_l, tv_l, K_l, d_l)
            err_r_list, res_r = self._compute_reprojection_stats(objs, pts_r_list, rv_r, tv_r, K_r, d_r)
            for ob, el, er in zip(obs_subset, err_l_list, err_r_list):
                ob.err_left = el
                ob.err_right = er
            return (rms_l, K_l, d_l, res_l), (rms_r, K_r, d_r, res_r)

        left_res, right_res = _run_intrinsics(observations)

        # Tahap 2: Eliminasi otomatis pasangan citra yang agak blur/meleset bila jumlah mencukupi
        if self.outlier_keep_fraction < 0.999 and len(observations) >= 10:
            keep_count = max(8, int(round(len(observations) * self.outlier_keep_fraction)))
            observations_sorted = sorted(observations, key=lambda o: o.mean_err)
            if observations_sorted[-1].mean_err > 0.45 and keep_count < len(observations):
                observations = observations_sorted[:keep_count]
                left_res, right_res = _run_intrinsics(observations)

        rms_l, K_left, dist_left, residuals_l = left_res
        rms_r, K_right, dist_right, residuals_r = right_res

        # Tahap 3: Kalibrasi Ekstrinsik Stereo Gabungan (mencari R, T, E, F)
        objs_final = [template_3d for _ in observations]
        pts_l_final = [o.corners_left for o in observations]
        pts_r_final = [o.corners_right for o in observations]

        stereo_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        rms_stereo, K_left, dist_left, K_right, dist_right, R, T, _, _ = cv2.stereoCalibrate(
            objectPoints=objs_final,
            imagePoints1=pts_l_final,
            imagePoints2=pts_r_final,
            cameraMatrix1=K_left,
            distCoeffs1=dist_left,
            cameraMatrix2=K_right,
            distCoeffs2=dist_right,
            imageSize=image_size,
            criteria=stereo_crit,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )

        # Tahap 4: Rektifikasi Epipolar Stereo Bouguet (membuat baris horizontal sejajar)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            cameraMatrix1=K_left,
            distCoeffs1=dist_left,
            cameraMatrix2=K_right,
            distCoeffs2=dist_right,
            imageSize=image_size,
            R=R,
            T=T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=float(rectify_alpha),
        )

        map_lx, map_ly = cv2.initUndistortRectifyMap(
            K_left, dist_left, R1, P1, image_size, cv2.CV_16SC2
        )
        map_rx, map_ry = cv2.initUndistortRectifyMap(
            K_right, dist_right, R2, P2, image_size, cv2.CV_16SC2
        )

        profile = StereoRigProfile(
            image_size=image_size,
            K_left=K_left,
            dist_left=dist_left,
            K_right=K_right,
            dist_right=dist_right,
            R=R,
            T=T,
            R1=R1,
            R2=R2,
            P1=P1,
            P2=P2,
            Q=Q,
            map_lx=map_lx,
            map_ly=map_ly,
            map_rx=map_rx,
            map_ry=map_ry,
            rms_left=float(rms_l),
            rms_right=float(rms_r),
            rms_stereo=float(rms_stereo),
            used_pairs=len(observations),
        )

        if diagnostics_dir is not None:
            self._export_diagnostics(
                profile=profile,
                observations=observations,
                residuals_l=residuals_l,
                residuals_r=residuals_r,
                out_dir=diagnostics_dir,
            )

        return profile

    def _export_diagnostics(
        self,
        profile: StereoRigProfile,
        observations: list[PairObservation],
        residuals_l: np.ndarray,
        residuals_r: np.ndarray,
        out_dir: Path,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Grafik analisis reprojection error per pasangan & sebaran residu 2D
        fig, (ax_bar, ax_scat) = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
        idx = np.arange(len(observations))
        width = 0.38
        ax_bar.bar(idx - width / 2, [o.err_left for o in observations], width, label="Kamera Kiri", color="#2563eb")
        ax_bar.bar(idx + width / 2, [o.err_right for o in observations], width, label="Kamera Kanan", color="#ea580c")
        ax_bar.axhline(profile.rms_stereo, color="#16a34a", linestyle="--", linewidth=1.5, label=f"Stereo RMS ({profile.rms_stereo:.3f} px)")
        ax_bar.set_xticks(idx)
        ax_bar.set_xticklabels([o.pair_name[-4:] for o in observations], rotation=45, fontsize=8)
        ax_bar.set_ylabel("RMS Reprojection Error (piksel)")
        ax_bar.set_xlabel("ID Pasangan Citra Papan Catur")
        ax_bar.set_title("Evaluasi Error Reproyeksi per Pasangan Citra")
        ax_bar.grid(axis="y", alpha=0.3)
        ax_bar.legend()

        ax_scat.scatter(residuals_l[:, 0], residuals_l[:, 1], s=10, alpha=0.55, label="Residu Kiri", color="#2563eb")
        ax_scat.scatter(residuals_r[:, 0], residuals_r[:, 1], s=10, alpha=0.55, label="Residu Kanan", color="#ea580c")
        ax_scat.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax_scat.axvline(0, color="black", linewidth=0.8, alpha=0.5)
        ax_scat.set_xlabel("Selisih X (piksel)")
        ax_scat.set_ylabel("Selisih Y (piksel)")
        ax_scat.set_title(
            f"Sebaran Sub-piksel Sudut Catur | Baseline B = {profile.baseline_cm:.2f} cm"
        )
        ax_scat.axis("equal")
        ax_scat.grid(alpha=0.3)
        ax_scat.legend()

        fig.tight_layout()
        fig.savefig(out_dir / "evaluasi_error_kalibrasi.png")
        plt.close(fig)

        # 2. Visualisasi perbandingan sebelum vs sesudah Rektifikasi Epipolar
        sample = observations[0]
        raw_l = cv2.imread(str(sample.left_path))
        raw_r = cv2.imread(str(sample.right_path))
        if raw_l is not None and raw_r is not None:
            raw_l = cv2.resize(raw_l, profile.image_size)
            raw_r = cv2.resize(raw_r, profile.image_size)

            # Gambar sudut terdeteksi pada citra mentah
            vis_corners_l = raw_l.copy()
            vis_corners_r = raw_r.copy()
            cv2.drawChessboardCorners(vis_corners_l, self.board.pattern_size, sample.corners_left, True)
            cv2.drawChessboardCorners(vis_corners_r, self.board.pattern_size, sample.corners_right, True)
            cv2.imwrite(str(out_dir / "deteksi_sudut_papan_catur.png"), np.hstack([vis_corners_l, vis_corners_r]))

            rect_l = cv2.remap(raw_l, profile.map_lx, profile.map_ly, cv2.INTER_LINEAR)
            rect_r = cv2.remap(raw_r, profile.map_rx, profile.map_ry, cv2.INTER_LINEAR)

            top_canvas = np.hstack([raw_l, raw_r])
            bot_canvas = np.hstack([rect_l, rect_r])
            h, total_w = top_canvas.shape[:2]

            for y in range(52, h, 45):
                cv2.line(top_canvas, (0, y), (total_w, y), (0, 140, 255), 1, cv2.LINE_AA)
                cv2.line(bot_canvas, (0, y), (total_w, y), (0, 255, 80), 1, cv2.LINE_AA)

            cv2.rectangle(top_canvas, (0, 0), (total_w, 40), (18, 20, 26), -1)
            cv2.rectangle(bot_canvas, (0, 0), (total_w, 40), (18, 20, 26), -1)

            cv2.putText(
                top_canvas,
                "SEBELUM KALIBRASI & REKTIFIKASI (Distorsi Lensa & Epipolar Miring)",
                (16, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (60, 205, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                bot_canvas,
                f"SESUDAH REKTIFIKASI STEREO (Garis Epipolar Sejajar | Baseline={profile.baseline_cm:.2f} cm, RMS={profile.rms_stereo:.3f} px)",
                (16, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (90, 245, 120),
                2,
                cv2.LINE_AA,
            )
            comparison = np.vstack([top_canvas, bot_canvas])
            cv2.imwrite(str(out_dir / "perbandingan_rektifikasi_epipolar.png"), comparison)
