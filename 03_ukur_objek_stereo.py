"""
03_ukur_objek_stereo.py
-----------------------
Program Utama Poin Tugas 1 & 2:
  - Poin 1: MENGHITUNG (JARAK/TINGGI/PANJANG/LEBAR) OBJEK DENGAN INDIVIDU (MAHASISWA) DALAM VIDEO
  - Poin 2: MUNCULKAN FPS

Mendukung kamera live (Webcam Laptop + HP DroidCam/Iriun), file video rekaman, maupun video simulasi.
Interaksi pada mode tampilan jendela:
  - Klik kiri 2 titik pada panel kiri : Mengukur Panjang/Lebar/Tinggi 3D miring (Penggaris 3D)
  - Tombol [B] : Pilih kotak objek secara manual (CSRT Object Tracker)
  - Tombol [R] : Reset penggaris 3D & kembali ke deteksi objek otomatis
  - Tombol [W] : Aktifkan/matikan penghalus WLS (melihat trade-off kehalusan vs FPS)
  - Tombol [S] : Simpan tangkapan layar (screenshot)
  - Tombol [Q] / [ESC] : Keluar
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import cv2
import numpy as np

from pcv_stereo.calibrator import StereoRigProfile
from pcv_stereo.config import DisparityConfig, ProjectPaths
from pcv_stereo.depth_engine import StereoMetricEngine
from pcv_stereo.detectors import SceneTargetAnalyzer
from pcv_stereo.hud import (
    FpsMeter,
    draw_3d_ruler_overlay,
    draw_footer_help,
    draw_fps_badge,
    draw_stereo_measurement,
)
from pcv_stereo.video_sources import StereoStreamReader


class RulerClickState:
    def __init__(self, max_x: int) -> None:
        self.max_x = max_x
        self.points: list[tuple[int, int]] = []

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < self.max_x:
            if len(self.points) >= 2:
                self.points = [(x, y)]
            else:
                self.points.append((x, y))

    def clear(self) -> None:
        self.points.clear()


def resolve_sources(args, paths: ProjectPaths) -> tuple[str | int, str | int | None]:
    if args.use_demo:
        demo_l = paths.demo_videos_dir / "demo_left.mp4"
        demo_r = paths.demo_videos_dir / "demo_right.mp4"
        if not demo_l.exists() or not demo_r.exists():
            raise FileNotFoundError(
                "Video simulasi belum dibuat. Jalankan 'python 00_simulasi_demo.py' terlebih dahulu."
            )
        return str(demo_l), str(demo_r)
    return args.left, (args.right if args.mode == "dual" else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pengukuran dimensi objek & mahasiswa pada video stereo.")
    parser.add_argument("--mode", choices=["dual", "sbs"], default="dual", help="Mode aliran kamera stereo")
    parser.add_argument("--left", default="0", help="Sumber kamera/video kiri")
    parser.add_argument("--right", default="1", help="Sumber kamera/video kanan")
    parser.add_argument("--use-demo", action="store_true", help="Gunakan video uji hasil simulasi")
    parser.add_argument("--loop", action="store_true", help="Ulangi pemutaran file video terus-menerus")
    parser.add_argument("--no-wls", action="store_true", help="Matikan filter WLS untuk memaksimalkan FPS")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa jendela GUI (simpan MP4 & PNG)")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame (0 = sampai selesai)")
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()

    profile = StereoRigProfile.load(paths.stereo_profile_file)
    disp_cfg = DisparityConfig(use_wls_filter=not args.no_wls)
    engine = StereoMetricEngine(profile=profile, disp_cfg=disp_cfg)
    analyzer = SceneTargetAnalyzer()
    fps_meter = FpsMeter()

    left_src, right_src = resolve_sources(args, paths)
    img_w, img_h = profile.image_size

    out_video_path = paths.outputs_measurement / "hasil_ukur_stereo.mp4"
    out_sample_png = paths.outputs_measurement / "sampel_pengukuran_stereo.png"
    writer: cv2.VideoWriter | None = None

    win_name = "03 - Pengukuran Stereo 3D (Mahasiswa & Objek) + FPS"
    ruler_state = RulerClickState(max_x=img_w)
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_name, ruler_state.on_mouse)

    frame_count = 0
    saved_sample = False

    with StereoStreamReader(
        mode=args.mode,
        left_source=left_src,
        right_source=right_src,
        target_size=profile.image_size,
        loop_video=args.loop and not args.headless,
    ) as reader:
        while True:
            ok, raw_l, raw_r = reader.read()
            if not ok or raw_l is None or raw_r is None:
                break

            t0 = time.perf_counter()

            rect_l, rect_r = engine.rectify_pair(raw_l, raw_r)
            disp_px, gray_l, gray_r = engine.compute_disparity(rect_l, rect_r)

            person_det = analyzer.detect_person(rect_l, disp_px=disp_px)
            obj_det = analyzer.detect_object(rect_l, person=person_det, disp_px=disp_px)

            person_m3d = None
            if person_det is not None:
                # Ukur jarak dari area wajah/tubuh inti dan dimensi pada kotak tubuh mahasiswa
                person_m3d = engine.measure_bbox(
                    category="MAHASISWA",
                    bbox=person_det.body_bbox,
                    disp_px=disp_px,
                    gray_l=gray_l,
                    gray_r=gray_r,
                    foreground_mask=person_det.mask,
                )

            obj_m3d = None
            if obj_det is not None:
                obj_m3d = engine.measure_bbox(
                    category="OBJEK",
                    bbox=obj_det.bbox,
                    disp_px=disp_px,
                    gray_l=gray_l,
                    gray_r=gray_r,
                    foreground_mask=obj_det.mask,
                )

            seg_3d = None
            if len(ruler_state.points) == 2:
                seg_3d = engine.measure_3d_segment(
                    ruler_state.points[0], ruler_state.points[1], disp_px, gray_l, gray_r
                )

            elapsed = time.perf_counter() - t0
            fps_meter.tick_from_duration(elapsed)

            # Bangun kanvas visualisasi: Kiri = Video Terektifikasi + Ukuran | Kanan = Peta Disparitas
            vis_left = rect_l.copy()
            disp_vis = engine.colorize_disparity(disp_px)

            if person_m3d is not None:
                draw_stereo_measurement(vis_left, person_m3d, color_bgr=(90, 235, 110))
                cv2.rectangle(
                    disp_vis,
                    (person_m3d.bbox[0], person_m3d.bbox[1]),
                    (person_m3d.bbox[0] + person_m3d.bbox[2], person_m3d.bbox[1] + person_m3d.bbox[3]),
                    (90, 235, 110),
                    2,
                )

            if obj_m3d is not None:
                draw_stereo_measurement(vis_left, obj_m3d, color_bgr=(50, 185, 255))
                cv2.rectangle(
                    disp_vis,
                    (obj_m3d.bbox[0], obj_m3d.bbox[1]),
                    (obj_m3d.bbox[0] + obj_m3d.bbox[2], obj_m3d.bbox[1] + obj_m3d.bbox[3]),
                    (50, 185, 255),
                    2,
                )

            if len(ruler_state.points) == 1:
                cv2.circle(vis_left, ruler_state.points[0], 5, (0, 255, 255), -1, cv2.LINE_AA)
            elif seg_3d is not None:
                draw_3d_ruler_overlay(vis_left, seg_3d)

            wls_tag = "SGBM+WLS" if (engine.cfg.use_wls_filter and engine._wls_available) else "SGBM-FAST"
            draw_fps_badge(
                vis_left,
                fps=fps_meter.fps,
                latency_ms=fps_meter.frame_ms,
                mode_title=f"STEREO ({wls_tag}) B={profile.baseline_cm:.1f}cm",
            )

            cv2.putText(
                disp_vis,
                "PETA DISPARITAS KEDALAMAN (DEKAT=MERAH, JAUH=BIRU)",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            dashboard = np.hstack([vis_left, disp_vis])
            draw_footer_help(
                dashboard,
                "Klik 2 Titik: Penggaris 3D | [B] Pilih Kotak Objek Manual | [R] Reset | [W] Toggle WLS | [S] Screenshot | [Q] Keluar",
            )

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(out_video_path), fourcc, 25.0, (dashboard.shape[1], dashboard.shape[0])
                )
            writer.write(dashboard)

            frame_count += 1
            # Simpan sampel tangkapan layar representatif di pertengahan video
            if frame_count == 55 or (not saved_sample and frame_count == 10):
                cv2.imwrite(str(out_sample_png), dashboard)
                saved_sample = True

            if not args.headless:
                cv2.imshow(win_name, dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("b"), ord("B")):
                    roi = cv2.selectROI(win_name, rect_l, fromCenter=False, showCrosshair=True)
                    if roi[2] > 10 and roi[3] > 10:
                        analyzer.set_manual_object_roi(rect_l, roi)
                elif key in (ord("r"), ord("R")):
                    analyzer.clear_manual_tracker()
                    ruler_state.clear()
                elif key in (ord("w"), ord("W")):
                    active = engine.toggle_wls()
                    print(f"[INFO] Filter WLS: {'AKTIF' if active else 'NONAKTIF'}")
                elif key in (ord("s"), ord("S")):
                    snap_file = paths.outputs_measurement / f"screenshot_{int(time.time())}.png"
                    cv2.imwrite(str(snap_file), dashboard)
                    print(f"[TERSIMPAN] Tangkapan layar: {snap_file}")

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    print("=================================================================")
    print(f"  Selesai memproses {frame_count} frame | Rata-rata FPS: {fps_meter.fps:.1f}")
    print(f"  [TERSIMPAN] Video Hasil : {out_video_path}")
    print(f"  [TERSIMPAN] Sampel PNG  : {out_sample_png}")
    print("=================================================================")


if __name__ == "__main__":
    main()
