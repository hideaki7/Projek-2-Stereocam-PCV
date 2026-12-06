from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from pcv_stereo.calibrator import detect_checkerboard_corners
from pcv_stereo.config import BoardSpec, ProjectPaths, UI_FONT
from pcv_stereo.video_sources import StereoStreamReader, compute_sharpness_score


def extract_pairs_from_recorded_videos(
    reader: StereoStreamReader,
    board: BoardSpec,
    paths: ProjectPaths,
    max_pairs: int = 22,
    min_frame_gap: int = 15,
    min_sharpness: float = 45.0,
) -> None:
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


def _fast_preview_corners(
    gray_image: np.ndarray, board: BoardSpec
) -> tuple[bool, np.ndarray | None]:
    h, w = gray_image.shape[:2]
    scale = 0.5 if w >= 480 else 1.0
    small = (
        cv2.resize(gray_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray_image
    )
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(small, board.pattern_size, flags=flags)
    if found and corners is not None:
        return True, (corners / scale).astype(np.float32)
    return False, None


def run_live_capture(
    reader: StereoStreamReader,
    board: BoardSpec,
    paths: ProjectPaths,
    target_pairs: int = 20,
) -> None:
    saved_count = len(list(paths.raw_pairs_left.glob("*.png")))
    auto_capture = False
    auto_interval_sec = 2.0
    last_auto_time = time.perf_counter()
    flash_until = 0.0
    last_saved_name = ""

    print("\n=== KONTROL PENGAMBILAN CITRA PAPAN CATUR ===")
    print("  [SPACE] : Simpan pasangan gambar saat ini (jika sudut terdeteksi)")
    print("  [A]     : Aktifkan / Matikan Auto-Timer tiap 2.0 detik (bebas pegang papan)")
    print("  [F]     : Paksa simpan frame sekarang (jika papan terlihat tapi kedip)")
    print("  [C]     : Hapus seluruh gambar lama di folder kalibrasi")
    print("  [Q/ESC] : Selesai & keluar\n")

    def _save_pair(fl: np.ndarray, fr: np.ndarray, tag: str) -> None:
        nonlocal saved_count, flash_until, last_saved_name
        saved_count += 1
        fname = f"pair_{saved_count:02d}.png"
        cv2.imwrite(str(paths.raw_pairs_left / fname), fl)
        cv2.imwrite(str(paths.raw_pairs_right / fname), fr)
        last_saved_name = fname
        flash_until = time.perf_counter() + 0.65
        print(f"[{tag}] {fname} tersimpan ({saved_count}/{target_pairs})")

    while True:
        ok, frame_l, frame_r = reader.read()
        if not ok or frame_l is None or frame_r is None:
            print("[INFO] Aliran kamera berakhir.")
            break

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        ok_l, pts_l = _fast_preview_corners(gray_l, board)
        ok_r, pts_r = _fast_preview_corners(gray_r, board)
        both_ready = bool(ok_l and ok_r and pts_l is not None and pts_r is not None)

        vis_l, vis_r = frame_l.copy(), frame_r.copy()
        if ok_l and pts_l is not None:
            cv2.drawChessboardCorners(vis_l, board.pattern_size, pts_l, True)
        if ok_r and pts_r is not None:
            cv2.drawChessboardCorners(vis_r, board.pattern_size, pts_r, True)

        combined = np.hstack([vis_l, vis_r])
        now = time.perf_counter()

        if auto_capture and both_ready:
            remaining = max(0.0, auto_interval_sec - (now - last_auto_time))
            if remaining <= 0.0:
                _save_pair(frame_l, frame_r, "AUTO-SAVE")
                last_auto_time = now
        elif auto_capture:
            last_auto_time = now
            remaining = auto_interval_sec

        status_color = (70, 240, 100) if both_ready else (0, 190, 255)
        l_tag = "OK" if ok_l else "BELUM"
        r_tag = "OK" if ok_r else "BELUM"
        status_msg = (
            "SIAP SIMPAN!"
            if both_ready
            else f"Kiri:{l_tag} | Kanan:{r_tag} (pola {board.inner_cols}x{board.inner_rows})"
        )

        cv2.rectangle(combined, (0, 0), (combined.shape[1], 48), (18, 20, 26), -1)
        cv2.putText(
            combined,
            f"Tersimpan: {saved_count}/{target_pairs} | {status_msg}",
            (14, 31),
            UI_FONT,
            0.62,
            status_color,
            1,
            cv2.LINE_AA,
        )

        if auto_capture:
            auto_text = (
                f"AUTO-TIMER: {remaining:.1f} dtk (tahan papan)"
                if both_ready
                else "AUTO-TIMER AKTIF: menunggu papan terdeteksi di KIRI & KANAN"
            )
            cv2.rectangle(combined, (0, combined.shape[0] - 40), (combined.shape[1], combined.shape[0]), (18, 20, 26), -1)
            cv2.putText(
                combined,
                auto_text,
                (14, combined.shape[0] - 13),
                UI_FONT,
                0.55,
                (50, 255, 255) if both_ready else (0, 180, 255),
                1,
                cv2.LINE_AA,
            )

        if now < flash_until:
            cv2.rectangle(combined, (4, 4), (combined.shape[1] - 5, combined.shape[0] - 5), (60, 255, 100), 6)
            cv2.putText(
                combined,
                f"TERSIMPAN: {last_saved_name}",
                (combined.shape[1] // 2 - 140, 88),
                UI_FONT,
                0.85,
                (60, 255, 100),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("01 - Pengambilan Kalibrasi Papan Catur Stereo", combined)
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" ") and both_ready:
            _save_pair(frame_l, frame_r, "MANUAL-SAVE")
        elif key in (ord("f"), ord("F")):
            _save_pair(frame_l, frame_r, "FORCE-SAVE")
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
    parser.add_argument("--left", default="0", help="Indeks kamera kiri, URL DroidCam, atau video kiri")
    parser.add_argument("--right", default="1", help="Indeks kamera kanan, URL DroidCam, atau video kanan")
    parser.add_argument("--cols", type=int, default=10, help="Jumlah sudut dalam horizontal")
    parser.add_argument("--rows", type=int, default=7, help="Jumlah sudut dalam vertikal")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Ukuran sisi kotak dalam mm")
    parser.add_argument("--width", type=int, default=640, help="Lebar resolusi per kamera")
    parser.add_argument("--height", type=int, default=480, help="Tinggi resolusi per kamera")
    parser.add_argument("--extract-from-videos", action="store_true", help="Ekstrak pasangan otomatis dari video")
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
