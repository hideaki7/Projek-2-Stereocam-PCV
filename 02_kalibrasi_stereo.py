"""
02_kalibrasi_stereo.py
----------------------
Program Utama Poin Tugas 0: KALIBRASI STEREO KAMERA (PAPAN CATUR).
Membaca pasangan citra papan catur A4 dari folder data/calib_pairs/{left,right},
menghitung matriks intrinsik, distorsi lensa, rotasi-translasi antar kamera (baseline cm),
matriks rektifikasi epipolar Bouguet, serta menyimpan grafik diagnostik validasi.
"""

from __future__ import annotations

import argparse
from pcv_stereo.calibrator import MetricStereoCalibrator
from pcv_stereo.config import BoardSpec, ProjectPaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Kalibrasi metrik stereo kamera berbasis papan catur A4.")
    parser.add_argument("--cols", type=int, default=10, help="Sudut dalam horizontal (default A4: 10)")
    parser.add_argument("--rows", type=int, default=7, help="Sudut dalam vertikal (default A4: 7)")
    parser.add_argument(
        "--square-mm",
        type=float,
        default=25.0,
        help="Ukuran sisi satu kotak papan catur dalam mm (ukur dgn penggaris setelah dicetak, default: 25.0)",
    )
    parser.add_argument(
        "--keep-fraction",
        type=float,
        default=0.88,
        help="Proporsi pasangan terbaik yang dipertahankan bila ada citra kurang tajam (0.5 - 1.0)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Parameter crop rektifikasi (0.0 = tanpa tepi hitam, 1.0 = tampilkan seluruh piksel asli)",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()

    board = BoardSpec(inner_cols=args.cols, inner_rows=args.rows, square_size_mm=args.square_mm)
    calibrator = MetricStereoCalibrator(board=board, outlier_keep_fraction=args.keep_fraction)

    print("=================================================================")
    print("  POIN 0: KALIBRASI STEREO KAMERA (PAPAN CATUR A4)               ")
    print("=================================================================")
    print(f"  Pola Sudut Dalam : {board.inner_cols} x {board.inner_rows} ({board.num_corners} titik)")
    print(f"  Ukuran Kotak     : {board.square_size_mm:.2f} mm")
    print(f"  Sumber Citra     : {paths.raw_pairs_left.parent}")
    print("-----------------------------------------------------------------")

    profile = calibrator.calibrate_from_folders(
        left_dir=paths.raw_pairs_left,
        right_dir=paths.raw_pairs_right,
        diagnostics_dir=paths.outputs_calibration,
        rectify_alpha=args.alpha,
    )

    profile.save(npz_path=paths.stereo_profile_file, json_path=paths.stereo_summary_json)

    cx, cy = profile.principal_point_rectified
    print(f"  Pasangan Valid Terpakai : {profile.used_pairs} pasang")
    print(f"  Resolusi Citra          : {profile.image_size[0]} x {profile.image_size[1]} px")
    print(f"  RMS Error Kamera Kiri   : {profile.rms_left:.4f} piksel")
    print(f"  RMS Error Kamera Kanan  : {profile.rms_right:.4f} piksel")
    print(f"  RMS Error Stereo        : {profile.rms_stereo:.4f} piksel")
    print(f"  Baseline Antar-Kamera B : {profile.baseline_cm:.2f} cm ({profile.baseline_mm:.2f} mm)")
    print(f"  Focal Length Rectified  : {profile.focal_rectified_px:.2f} piksel")
    print(f"  Pusat Optik Rectified   : ({cx:.1f}, {cy:.1f}) piksel")
    print("-----------------------------------------------------------------")
    print(f"  [TERSIMPAN] Profil NPZ  : {paths.stereo_profile_file}")
    print(f"  [TERSIMPAN] Ringkasan   : {paths.stereo_summary_json}")
    print(f"  [TERSIMPAN] Grafik Uji  : {paths.outputs_calibration}")
    print("=================================================================")


if __name__ == "__main__":
    main()
