"""
01_ambil_data_kalibrasi.py
--------------------------
Alat Pengambil Pasangan Citra Papan Catur A4 untuk Mahasiswa (Poin Tugas 0).
Mendukung 3 skenario praktis bila tidak memiliki kamera stereo pabrikan:
  1. Dual Webcam Live  : Webcam Laptop (0) + HP via DroidCam/Iriun (1 atau URL IP)
  2. Side-by-Side Live : Kamera UVC stereo gabungan satu frame (--mode sbs)
  3. Ekstrak Rekaman   : Mengekstrak otomatis pasangan frame tajam dari 2 video rekaman HP
                         (--extract-from-videos --left kiri.mp4 --right kanan.mp4)

Fitur unggulan:
  - Indikator deteksi real-time sudut papan catur A4 (10x7 sudut dalam)
  - Skor ketajaman Laplacian otomatis (mencegah foto blur masuk kalibrasi)
  - Mode Auto-Timer [A] setiap 3.0 detik agar tangan bebas memegang papan catur A4!
"""

from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from pcv_stereo.calibrator import detect_checkerboard_corners
from pcv_stereo.config import BoardSpec, ProjectPaths
from pcv_stereo.video_sources import StereoStreamReader, compute_sharpness_score


def extract_pairs_from_recorded_videos(
    reader: StereoStreamReader,
    board: BoardSpec,
    paths: ProjectPaths,
    max_pairs: int = 22,
    min_frame_gap: int = 15,
    min_sharpness: float = 45.0,
) -> None:
    """Mengekstrak otomatis pasangan frame terbaik dari 2 video rekaman papan catur."""
    saved = 0
    frame_idx = 0
    last_saved_frame = -999

    print("[INFO] Memindai video rekaman untuk mencari pasangan papan catur yang tajam...")
    while saved < max_pairs:
        ok, frame_l, frame_r = reader.read()
        if not ok or frame_l is None or frame_r is None:
            break
        frame_idx += 1
        if frame_idx - last_saved_frame < min_frame_gap:
            continue

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
        sharp = min(compute_sharpness_score(gray_l), compute_sharpness_score(gray_r))
        if sharp < min_sharpness:
            continue

        ok_l, _ = detect_checkerboard_corners(gray_l, board, exhaustive=False)
        ok_r, _ = detect_checkerboard_corners(gray_r, board, exhaustive=False)
        if ok_l and ok_r:
            saved += 1
            last_saved_frame = frame_idx
            fname = f"pair_{saved:02d}.png"
            cv2.imwrite(str(paths.raw_pairs_left / fname), frame_l)
            cv2.imwrite(str(paths.raw_pairs_right / fname), frame_r)
            print(f"  -> Tersimpan [{saved}/{max_pairs}] {fname} (frame #{frame_idx}, ketajaman={sharp:.1f})")

    print(f"[SELESAI] Berhasil mengekstrak {saved} pasang citra ke {paths.raw_pairs_left.parent}")


def run_live_capture(
    reader: StereoStreamReader,
    board: BoardSpec,
    paths: ProjectPaths,
    target_pairs: int = 20,
) -> None:
    existing = len(list(paths.raw_pairs_left.glob("*.png")))
    saved_count = existing
    auto_capture = False
    auto_interval_sec = 3.0
    last_auto_time = time.perf_counter()

    print("\n=== KONTROL PENGAMBILAN CITRA PAPAN CATUR ===")
    print("  [SPACE] : Simpan pasangan gambar saat ini (jika sudut terdeteksi)")
    print("  [A]     : Aktifkan / Matikan Auto-Timer tiap 3 detik (bebas pegang papan)")
    print("  [C]     : Hapus seluruh gambar lama di folder kalibrasi")
    print("  [Q/ESC] : Selesai & keluar\n")

    while True:
        ok, frame_l, frame_r = reader.read()
        if not ok or frame_l is None or frame_r is None:
            print("[INFO] Aliran kamera berakhir.")
            break

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        ok_l, pts_l = detect_checkerboard_corners(gray_l, board, exhaustive=False)
        ok_r, pts_r = detect_checkerboard_corners(gray_r, board, exhaustive=False)
        both_ready = bool(ok_l and ok_r and pts_l is not None and pts_r is not None)
        sharpness = min(compute_sharpness_score(gray_l), compute_sharpness_score(gray_r))

        vis_l = frame_l.copy()
        vis_r = frame_r.copy()
        if ok_l and pts_l is not None:
            cv2.drawChessboardCorners(vis_l, board.pattern_size, pts_l, True)
        if ok_r and pts_r is not None:
            cv2.drawChessboardCorners(vis_r, board.pattern_size, pts_r, True)

        combined = np.hstack([vis_l, vis_r])
        status_color = (70, 240, 100) if both_ready else (0, 190, 255)
        status_msg = "PAPAN TERDETEKSI - SIAP SIMPAN" if both_ready else f"ARAHKAN PAPAN {board.inner_cols}x{board.inner_rows} KE KEDUA KAMERA"

        cv2.rectangle(combined, (0, 0), (combined.shape[1], 48), (18, 20, 26), -1)
        cv2.putText(
            combined,
            f"Tersimpan: {saved_count}/{target_pairs} | {status_msg} | Ketajaman: {sharpness:.0f}",
            (14, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            status_color,
            2,
            cv2.LINE_AA,
        )

        now = time.perf_counter()
        if auto_capture:
            remaining = max(0.0, auto_interval_sec - (now - last_auto_time))
            cv2.putText(
                combined,
                f"AUTO-TIMER AKTIF: {remaining:.1f} dtk",
                (14, combined.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (50, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if remaining <= 0.0 and both_ready and sharpness >= 35.0:
                saved_count += 1
                fname = f"pair_{saved_count:02d}.png"
                cv2.imwrite(str(paths.raw_pairs_left / fname), frame_l)
                cv2.imwrite(str(paths.raw_pairs_right / fname), frame_r)
                print(f"[AUTO-SAVE] {fname} tersimpan (ketajaman={sharpness:.1f})")
                last_auto_time = now

        cv2.imshow("01 - Pengambilan Kalibrasi Papan Catur Stereo", combined)
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" ") and both_ready:
            saved_count += 1
            fname = f"pair_{saved_count:02d}.png"
            cv2.imwrite(str(paths.raw_pairs_left / fname), frame_l)
            cv2.imwrite(str(paths.raw_pairs_right / fname), frame_r)
            print(f"[MANUAL-SAVE] {fname} tersimpan (ketajaman={sharpness:.1f})")
        elif key in (ord("a"), ord("A")):
            auto_capture = not auto_capture
            last_auto_time = time.perf_counter()
            print(f"[INFO] Mode Auto-Timer: {'AKTIF' if auto_capture else 'NONAKTIF'}")
        elif key in (ord("c"), ord("C")):
            for f in list(paths.raw_pairs_left.glob("*.png")) + list(paths.raw_pairs_right.glob("*.png")):
                f.unlink()
            saved_count = 0
            print("[INFO] Seluruh citra kalibrasi lama telah dihapus.")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pengambil pasangan citra kalibrasi papan catur A4.")
    parser.add_argument("--mode", choices=["dual", "sbs"], default="dual", help="Mode sumber stereo")
    parser.add_argument("--left", default="0", help="Indeks kamera kiri (mis. 0), URL DroidCam, atau video kiri")
    parser.add_argument("--right", default="1", help="Indeks kamera kanan (mis. 1), URL DroidCam, atau video kanan")
    parser.add_argument("--cols", type=int, default=10, help="Jumlah sudut dalam horizontal (default A4: 10)")
    parser.add_argument("--rows", type=int, default=7, help="Jumlah sudut dalam vertikal (default A4: 7)")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Ukuran sisi kotak dalam mm (default A4: 25.0)")
    parser.add_argument("--width", type=int, default=640, help="Lebar resolusi per kamera")
    parser.add_argument("--height", type=int, default=480, help="Tinggi resolusi per kamera")
    parser.add_argument(
        "--extract-from-videos",
        action="store_true",
        help="Ekstrak otomatis pasangan gambar dari file video tanpa perlu klik manual",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()
    board = BoardSpec(inner_cols=args.cols, inner_rows=args.rows, square_size_mm=args.square_mm)

    with StereoStreamReader(
        mode=args.mode,
        left_source=args.left,
        right_source=args.right if args.mode == "dual" else None,
        target_size=(args.width, args.height),
    ) as reader:
        if args.extract_from_videos:
            extract_pairs_from_recorded_videos(reader, board, paths)
        else:
            run_live_capture(reader, board, paths)


if __name__ == "__main__":
    main()
