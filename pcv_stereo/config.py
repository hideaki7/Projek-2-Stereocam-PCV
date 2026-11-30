"""
Konfigurasi spesifikasi papan catur A4, parameter pencocokan stereo,
asumsi kamera tunggal (monokular), dan struktur direktori proyek.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class BoardSpec:
    """
    Spesifikasi fisik papan catur kalibrasi.
    Berdasarkan file 'checkboard a4.pdf' milik pengguna:
      - Jumlah kotak: 11 kolom x 8 baris
      - Sudut dalam (inner corners): 10 horizontal x 7 vertikal
      - Ukuran sisi kotak pada skala cetak 100% A4 Landscape: 25.0 mm (2.5 cm)
    """

    inner_cols: int = 10
    inner_rows: int = 7
    square_size_mm: float = 25.0

    @property
    def pattern_size(self) -> tuple[int, int]:
        """Format ukuran pola sudut dalam (cols, rows) untuk OpenCV."""
        return (self.inner_cols, self.inner_rows)

    @property
    def num_corners(self) -> int:
        return self.inner_cols * self.inner_rows

    def build_object_grid_mm(self) -> np.ndarray:
        """
        Menghasilkan koordinat 3D titik sudut papan catur pada bidang Z=0
        dalam satuan milimeter (mm) agar hasil translasi T dan matriks Q metrik.
        """
        xs, ys = np.meshgrid(
            np.arange(self.inner_cols, dtype=np.float32) * self.square_size_mm,
            np.arange(self.inner_rows, dtype=np.float32) * self.square_size_mm,
        )
        coords = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size, dtype=np.float32)], axis=-1)
        return coords


@dataclass
class DisparityConfig:
    """Parameter algoritma Semi-Global Block Matching (StereoSGBM) dan filter WLS."""

    min_disparity: int = 0
    num_disparities: int = 80  # Harus kelipatan 16 (80 piksel mencakup jarak dekat ~60 cm s/d jauh)
    block_size: int = 5        # Ganjil (5 memberi detail tepi tajam & FPS tinggi)
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    use_wls_filter: bool = True
    wls_lambda: float = 8000.0
    wls_sigma: float = 1.5

    def validated_num_disparities(self) -> int:
        val = max(16, int(self.num_disparities))
        return (val // 16) * 16


@dataclass
class MonocularPrior:
    """
    Parameter referensi untuk metode Single Camera (Monokular) berbasis Triangle Similarity.
    Kamera tunggal tidak memiliki informasi baseline B, sehingga wajib memakai asumsi:
      1. Lebar wajah rata-rata mahasiswa (cm) untuk menaksir jarak individu, ATAU
      2. Asumsi objek berada pada bidang jarak yang sama dengan mahasiswa (coplanar assumption),
         atau asumsi jarak tetap (assumed_object_dist_cm) bila tidak ada wajah terdeteksi.
    """

    reference_face_width_cm: float = 15.5
    fallback_object_distance_cm: float = 120.0
    reference_known_object_width_cm: float | None = None


@dataclass
class ProjectPaths:
    """Manajemen jalur direktori data input, profil kalibrasi, dan hasil eksperimen."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def raw_pairs_left(self) -> Path:
        return self.root / "data" / "calib_pairs" / "left"

    @property
    def raw_pairs_right(self) -> Path:
        return self.root / "data" / "calib_pairs" / "right"

    @property
    def calibration_dir(self) -> Path:
        return self.root / "data" / "calibration"

    @property
    def stereo_profile_file(self) -> Path:
        return self.calibration_dir / "stereo_profile.npz"

    @property
    def stereo_summary_json(self) -> Path:
        return self.calibration_dir / "stereo_summary.json"

    @property
    def demo_videos_dir(self) -> Path:
        return self.root / "data" / "videos"

    @property
    def outputs_calibration(self) -> Path:
        return self.root / "outputs" / "kalibrasi"

    @property
    def outputs_measurement(self) -> Path:
        return self.root / "outputs" / "pengukuran"

    @property
    def outputs_comparison(self) -> Path:
        return self.root / "outputs" / "perbandingan"

    def ensure_all(self) -> None:
        for folder in (
            self.raw_pairs_left,
            self.raw_pairs_right,
            self.calibration_dir,
            self.demo_videos_dir,
            self.outputs_calibration,
            self.outputs_measurement,
            self.outputs_comparison,
        ):
            folder.mkdir(parents=True, exist_ok=True)
