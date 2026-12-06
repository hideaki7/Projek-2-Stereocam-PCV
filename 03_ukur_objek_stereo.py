from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from pcv_stereo.calibrator import StereoRigProfile
from pcv_stereo.config import DisparityConfig, ProjectPaths, UI_FONT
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


class InteractiveMouseSelector:
    def __init__(self, max_x: int, max_y: int) -> None:
        self.max_x = max_x
        self.max_y = max_y
        self.target_mode: str = "SUBJEK"
        self.points: list[tuple[int, int]] = []
        self._dragging = False
        self._drag_start: tuple[int, int] | None = None
        self._drag_curr: tuple[int, int] | None = None
        self.pending_subject_roi: tuple[int, int, int, int] | None = None
        self.pending_object_roi: tuple[int, int, int, int] | None = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        cx = int(np.clip(x, 0, self.max_x - 1))
        cy = int(np.clip(y, 0, self.max_y - 1))
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < self.max_x and 0 <= y < self.max_y:
            self._dragging = True
            self._drag_start = (cx, cy)
            self._drag_curr = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._drag_curr = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            assert self._drag_start is not None
            x0, y0 = self._drag_start
            dx, dy = abs(cx - x0), abs(cy - y0)
            if dx >= 14 and dy >= 14:
                roi = (min(x0, cx), min(y0, cy), dx, dy)
                if self.target_mode == "SUBJEK":
                    self.pending_subject_roi = roi
                else:
                    self.pending_object_roi = roi
            else:
                if len(self.points) >= 2:
                    self.points = [(cx, cy)]
                else:
                    self.points.append((cx, cy))
            self._drag_start = None
            self._drag_curr = None

    def active_drag_box(self) -> tuple[int, int, int, int] | None:
        if self._dragging and self._drag_start is not None and self._drag_curr is not None:
            x0, y0 = self._drag_start
            x1, y1 = self._drag_curr
            return (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        return None

    def clear(self) -> None:
        self.points.clear()
        self.pending_subject_roi = None
        self.pending_object_roi = None
        self._dragging = False


def resolve_sources(args, paths: ProjectPaths) -> tuple[str | int, str | int | None]:
    if args.playback:
        rec_l = paths.demo_videos_dir / "rekaman_left.mp4"
        rec_r = paths.demo_videos_dir / "rekaman_right.mp4"
        if not rec_l.exists() or not rec_r.exists():
            raise FileNotFoundError(
                f"Belum ada video rekaman di {paths.demo_videos_dir}. "
                "Jalankan dulu kamera live lalu tekan [K] untuk merekam video stereo."
            )
        return str(rec_l), str(rec_r)
    if args.use_demo:
        demo_l = paths.demo_videos_dir / "demo_left.mp4"
        demo_r = paths.demo_videos_dir / "demo_right.mp4"
        if not demo_l.exists() or not demo_r.exists():
            raise FileNotFoundError(
                "Video simulasi belum dibuat. Jalankan 'python 00_simulasi_demo.py' terlebih dahulu."
            )
        return str(demo_l), str(demo_r)
    return args.left, (args.right if args.mode == "dual" else None)


def _print_eval_summary(person_m3d, obj_m3d, seg_3d) -> None:
    print("----------- RINGKASAN PENGUKURAN SAAT INI (cm) -----------")
    if person_m3d is not None:
        print(
            f"  SUBJEK (Mahasiswa) -> Jarak: {person_m3d.distance_cm:.1f} cm | "
            f"Tinggi: {person_m3d.height_cm:.1f} cm | Lebar: {person_m3d.width_cm:.1f} cm"
        )
    if obj_m3d is not None:
        print(
            f"  OBJEK              -> Jarak: {obj_m3d.distance_cm:.1f} cm | "
            f"Panjang/Lebar: {obj_m3d.width_cm:.1f} cm | Tinggi: {obj_m3d.height_cm:.1f} cm | "
            f"Diagonal: {obj_m3d.diagonal_cm:.1f} cm"
        )
    if seg_3d is not None:
        print(
            f"  PENGGARIS 3D       -> Panjang 3D: {seg_3d.length_cm:.1f} cm "
            f"(dX={seg_3d.dx_cm:.1f}, dY={seg_3d.dy_cm:.1f}, dZ={seg_3d.dz_cm:.1f})"
        )
    print("----------------------------------------------------------")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pengukuran dimensi objek & mahasiswa pada video stereo.")
    parser.add_argument("--mode", choices=["dual", "sbs"], default="dual", help="Mode aliran kamera stereo")
    parser.add_argument("--left", default="0", help="Sumber kamera/video kiri")
    parser.add_argument("--right", default="1", help="Sumber kamera/video kanan")
    parser.add_argument("--playback", action="store_true", help="Putar ulang video rekaman stereo")
    parser.add_argument("--use-demo", action="store_true", help="Gunakan video uji hasil simulasi")
    parser.add_argument("--loop", action="store_true", help="Ulangi pemutaran file video")
    parser.add_argument(
        "--depth-mode",
        choices=list(StereoMetricEngine.DEPTH_MODES),
        default=None,
        help="Algoritma depth map awal",
    )
    parser.add_argument("--no-wls", action="store_true", help="Gunakan SGBM cepat tanpa WLS")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa jendela GUI")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame (0 = sampai selesai)")
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()

    profile = StereoRigProfile.load(paths.stereo_profile_file)
    disp_cfg = DisparityConfig(use_wls_filter=not args.no_wls)
    init_depth_mode = args.depth_mode or ("sgbm_fast" if args.no_wls else "sgbm_wls")
    engine = StereoMetricEngine(profile=profile, disp_cfg=disp_cfg, depth_mode=init_depth_mode)
    analyzer = SceneTargetAnalyzer()
    fps_meter = FpsMeter()

    left_src, right_src = resolve_sources(args, paths)
    img_w, img_h = profile.image_size

    out_video_path = paths.outputs_measurement / "hasil_ukur_stereo.mp4"
    out_sample_png = paths.outputs_measurement / "sampel_pengukuran_stereo.png"
    rec_left_path = paths.demo_videos_dir / "rekaman_left.mp4"
    rec_right_path = paths.demo_videos_dir / "rekaman_right.mp4"

    writer: cv2.VideoWriter | None = None
    raw_writer_l: cv2.VideoWriter | None = None
    raw_writer_r: cv2.VideoWriter | None = None
    recording_raw = False
    rec_start_time = 0.0
    rec_frames = 0

    win_name = "03 - Pengukuran Stereo 3D (Subjek & Objek) + FPS"
    mouse_ui = InteractiveMouseSelector(max_x=img_w, max_y=img_h)
    auto_person_enabled = bool(args.use_demo or args.headless)
    auto_obj_enabled = bool(args.use_demo or args.headless)
    show_metric_depth = True
    paused = False
    need_recompute_disp = True

    snap_flash_until = 0.0
    last_snap_name = ""

    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, img_w * 2, img_h)
        cv2.setMouseCallback(win_name, mouse_ui.on_mouse)
        print("\n=== KONTROL PENGUKURAN STEREO 3D ===")
        print("  [S] + Drag Mouse : Pilih kotak SUBJEK (Mahasiswa: tinggi kepala s/d kaki)")
        print("  [O] + Drag Mouse : Pilih kotak OBJEK yang dipegang")
        print("  [SPACE]          : Pause / Play video")
        print("  [K]              : Mulai / Stop Rekam Video Stereo Mentah")
        print("  [D]              : Ganti algoritma Depth Map")
        print("  [V]              : Ganti tampilan kanan (Depth Map <-> Disparity Map)")
        print("  [A]              : Toggle Auto-Deteksi Subjek")
        print("  [P]              : Simpan Screenshot + cetak ringkasan cm")
        print("  [R]              : Reset semua kotak & penggaris 3D | [Q] Keluar\n")

    frame_count = 0
    saved_sample = False
    cached_raw_l: np.ndarray | None = None
    cached_raw_r: np.ndarray | None = None
    cached_rect_l: np.ndarray | None = None
    cached_rect_r: np.ndarray | None = None
    cached_disp_px: np.ndarray | None = None
    cached_gray_l: np.ndarray | None = None
    cached_gray_r: np.ndarray | None = None
    last_person_m3d = None
    last_obj_m3d = None
    last_seg_3d = None

    should_loop = (args.loop or args.playback) and not args.headless

    with StereoStreamReader(
        mode=args.mode,
        left_source=left_src,
        right_source=right_src,
        target_size=profile.image_size,
        loop_video=should_loop,
    ) as reader:
        while True:
            t0 = time.perf_counter()

            # Saat merekam [K], lewati SGBM agar rekaman mentah tetap 25-30 FPS.
            if recording_raw:
                ok, raw_l, raw_r = reader.read()
                if not ok or raw_l is None or raw_r is None:
                    break
                assert raw_writer_l is not None and raw_writer_r is not None
                raw_writer_l.write(raw_l)
                raw_writer_r.write(raw_r)
                rec_frames += 1

                fps_meter.tick_from_duration(time.perf_counter() - t0)

                rec_vis = np.hstack([raw_l.copy(), raw_r.copy()])
                rec_sec = time.perf_counter() - rec_start_time
                cv2.rectangle(rec_vis, (0, 0), (rec_vis.shape[1], 52), (18, 18, 28), -1)
                cv2.circle(rec_vis, (28, 26), 10, (40, 40, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    rec_vis,
                    f"MEREKAM VIDEO STEREO: {rec_sec:05.1f} dtk ({rec_frames} frame, {fps_meter.fps:.0f} FPS) | Tekan [K] untuk STOP",
                    (50, 33),
                    UI_FONT,
                    0.58,
                    (120, 140, 255),
                    1,
                    cv2.LINE_AA,
                )
                draw_footer_help(
                    rec_vis,
                    "Berdiri di depan kamera sambil memegang objek selama 5-15 detik, lalu tekan [K] untuk berhenti merekam.",
                )
                cv2.imshow(win_name, rec_vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("k"), ord("K"), 27, ord("q"), ord("Q")):
                    raw_writer_l.release()
                    raw_writer_r.release()
                    raw_writer_l = None
                    raw_writer_r = None
                    recording_raw = False
                    print(f"\n[REKAMAN SELESAI] {rec_frames} frame tersimpan ke:")
                    print(f"  - {rec_left_path}")
                    print(f"  - {rec_right_path}")
                    print("  Jalankan playback: python 03_ukur_objek_stereo.py --playback\n")
                    if key in (27, ord("q"), ord("Q")):
                        break
                continue

            advance_frame = (not paused) or (cached_raw_l is None)
            if advance_frame:
                ok, raw_l, raw_r = reader.read()
                if not ok or raw_l is None or raw_r is None:
                    break
                cached_raw_l, cached_raw_r = raw_l, raw_r
                cached_rect_l, cached_rect_r = engine.rectify_pair(raw_l, raw_r)
                need_recompute_disp = True

            assert cached_rect_l is not None and cached_rect_r is not None
            rect_l, rect_r = cached_rect_l, cached_rect_r

            if need_recompute_disp or cached_disp_px is None:
                cached_disp_px, cached_gray_l, cached_gray_r = engine.compute_disparity(rect_l, rect_r)
                need_recompute_disp = False

            assert cached_disp_px is not None and cached_gray_l is not None and cached_gray_r is not None
            disp_px, gray_l, gray_r = cached_disp_px, cached_gray_l, cached_gray_r

            if mouse_ui.pending_subject_roi is not None:
                analyzer.set_manual_person_roi(rect_l, mouse_ui.pending_subject_roi)
                mouse_ui.pending_subject_roi = None
            if mouse_ui.pending_object_roi is not None:
                analyzer.set_manual_object_roi(rect_l, mouse_ui.pending_object_roi)
                mouse_ui.pending_object_roi = None

            person_det = analyzer.detect_person(
                rect_l, disp_px=disp_px, allow_auto=auto_person_enabled, update_tracker=advance_frame
            )
            obj_det = analyzer.detect_object(
                rect_l, person=person_det, disp_px=disp_px, allow_auto=auto_obj_enabled, update_tracker=advance_frame
            )

            person_m3d = (
                engine.measure_bbox(
                    "MAHASISWA",
                    person_det.body_bbox,
                    disp_px,
                    gray_l,
                    gray_r,
                    foreground_mask=person_det.mask,
                    depth_bbox=person_det.face_bbox,
                )
                if person_det is not None
                else None
            )
            obj_m3d = (
                engine.measure_bbox(
                    "OBJEK", obj_det.bbox, disp_px, gray_l, gray_r, foreground_mask=obj_det.mask
                )
                if obj_det is not None
                else None
            )
            seg_3d = (
                engine.measure_3d_segment(mouse_ui.points[0], mouse_ui.points[1], disp_px, gray_l, gray_r)
                if len(mouse_ui.points) == 2
                else None
            )

            last_person_m3d, last_obj_m3d, last_seg_3d = person_m3d, obj_m3d, seg_3d

            if advance_frame:
                fps_meter.tick_from_duration(time.perf_counter() - t0)

            vis_left = rect_l.copy()
            if show_metric_depth:
                right_vis = engine.colorize_depth_map(disp_px, min_cm=50.0, max_cm=550.0)
                right_title = f"DEPTH MAP METRIK [{engine.depth_mode_label}] (0.5m - 5.5m)"
            else:
                right_vis = engine.colorize_disparity(disp_px)
                right_title = f"DISPARITY MAP [{engine.depth_mode_label}] (DEKAT=MERAH, JAUH=BIRU)"

            if person_m3d is not None:
                draw_stereo_measurement(vis_left, person_m3d, color_bgr=(90, 235, 110))
                px, py, pw, ph = person_m3d.bbox
                cv2.rectangle(right_vis, (px, py), (px + pw, py + ph), (90, 235, 110), 2)

            if obj_m3d is not None:
                draw_stereo_measurement(vis_left, obj_m3d, color_bgr=(50, 185, 255))
                ox, oy, ow, oh = obj_m3d.bbox
                cv2.rectangle(right_vis, (ox, oy), (ox + ow, oy + oh), (50, 185, 255), 2)

            if len(mouse_ui.points) == 1:
                cv2.circle(vis_left, mouse_ui.points[0], 5, (0, 255, 255), -1, cv2.LINE_AA)
            elif seg_3d is not None:
                draw_3d_ruler_overlay(vis_left, seg_3d)

            drag_box = mouse_ui.active_drag_box()
            if drag_box is not None:
                dx, dy, dw, dh = drag_box
                drag_col = (90, 245, 110) if mouse_ui.target_mode == "SUBJEK" else (50, 195, 255)
                cv2.rectangle(vis_left, (dx, dy), (dx + dw, dy + dh), drag_col, 2, cv2.LINE_AA)

            draw_fps_badge(
                vis_left,
                fps=fps_meter.fps,
                latency_ms=fps_meter.frame_ms,
                mode_title=f"STEREO ({engine.depth_mode_label}) B={profile.baseline_cm:.1f}cm",
            )

            if not args.headless:
                mode_col = (90, 240, 110) if mouse_ui.target_mode == "SUBJEK" else (50, 190, 255)
                mode_txt = f"DRAG: [{mouse_ui.target_mode[0]}] {mouse_ui.target_mode}"
                if paused:
                    mode_txt += " | PAUSED"
                cv2.rectangle(vis_left, (10, 72), (292, 96), (18, 20, 26), -1)
                cv2.rectangle(vis_left, (10, 72), (292, 96), mode_col, 1)
                cv2.putText(vis_left, mode_txt, (18, 89), UI_FONT, 0.46, mode_col, 1, cv2.LINE_AA)

            cv2.rectangle(right_vis, (0, 0), (right_vis.shape[1], 36), (16, 18, 24), -1)
            cv2.putText(right_vis, right_title, (12, 24), UI_FONT, 0.48, (245, 248, 255), 1, cv2.LINE_AA)

            dashboard = np.hstack([vis_left, right_vis])
            draw_footer_help(
                dashboard,
                "[S] Kotak Subjek | [O] Kotak Objek | [SPACE] Pause/Play | [D] Mode Depth | [V] Depth/Disp | [K] Rekam | [P] Screenshot | [R] Reset | [Q] Keluar",
            )

            if time.perf_counter() < snap_flash_until:
                cv2.rectangle(dashboard, (4, 4), (dashboard.shape[1] - 5, dashboard.shape[0] - 5), (70, 255, 110), 6)
                cv2.rectangle(dashboard, (360, 12), (930, 52), (18, 28, 20), -1)
                cv2.putText(
                    dashboard,
                    f"SCREENSHOT TERSIMPAN: {last_snap_name}",
                    (375, 39),
                    UI_FONT,
                    0.58,
                    (80, 255, 120),
                    1,
                    cv2.LINE_AA,
                )

            if advance_frame:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, 20.0, (dashboard.shape[1], dashboard.shape[0]))
                writer.write(dashboard)
                frame_count += 1
                if frame_count == 55 or (not saved_sample and frame_count == 10):
                    cv2.imwrite(str(out_sample_png), dashboard)
                    saved_sample = True

            if not args.headless:
                cv2.imshow(win_name, dashboard)
                key = cv2.waitKey(15 if paused else 1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("s"), ord("S")):
                    mouse_ui.target_mode = "SUBJEK"
                    print("[MODE] Drag mouse di panel kiri untuk mengotaki SUBJEK (Mahasiswa).")
                elif key in (ord("o"), ord("O")):
                    mouse_ui.target_mode = "OBJEK"
                    print("[MODE] Drag mouse di panel kiri untuk mengotaki OBJEK.")
                elif key == ord(" "):
                    paused = not paused
                    print(f"[INFO] Playback: {'PAUSED' if paused else 'PLAYING'}")
                elif key in (ord("d"), ord("D")):
                    new_label = engine.cycle_depth_mode()
                    need_recompute_disp = True
                    print(f"[INFO] Algoritma Depth Map diganti ke: {new_label}")
                elif key in (ord("v"), ord("V")):
                    show_metric_depth = not show_metric_depth
                    print(f"[INFO] Tampilan kanan: {'Depth Map (meter)' if show_metric_depth else 'Disparity Map (px)'}")
                elif key in (ord("a"), ord("A")):
                    auto_person_enabled = not auto_person_enabled
                    print(f"[INFO] Auto-Deteksi Subjek: {'AKTIF' if auto_person_enabled else 'NONAKTIF (Manual [S])'}")
                elif key in (ord("w"), ord("W")):
                    active = engine.toggle_wls()
                    need_recompute_disp = True
                    print(f"[INFO] Filter WLS: {'AKTIF' if active else 'NONAKTIF'} ({engine.depth_mode_label})")
                elif key in (ord("r"), ord("R")):
                    analyzer.clear_all_trackers()
                    mouse_ui.clear()
                    print("[INFO] Semua kotak Subjek, Objek, dan Penggaris 3D direset.")
                elif key in (ord("p"), ord("P")):
                    last_snap_name = f"screenshot_{int(time.time())}.png"
                    snap_file = paths.outputs_measurement / last_snap_name
                    cv2.imwrite(str(snap_file), dashboard)
                    snap_flash_until = time.perf_counter() + 1.2
                    print(f"[TERSIMPAN] Screenshot: {snap_file}")
                    _print_eval_summary(last_person_m3d, last_obj_m3d, last_seg_3d)
                elif key in (ord("k"), ord("K")) and not args.playback and not args.use_demo:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    raw_writer_l = cv2.VideoWriter(str(rec_left_path), fourcc, 25.0, profile.image_size)
                    raw_writer_r = cv2.VideoWriter(str(rec_right_path), fourcc, 25.0, profile.image_size)
                    recording_raw = True
                    paused = False
                    rec_start_time = time.perf_counter()
                    rec_frames = 0
                    print("[REC] Mulai merekam video stereo mentah... Berdiri + pegang objek, lalu tekan [K] untuk stop.")

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    if raw_writer_l is not None:
        raw_writer_l.release()
    if raw_writer_r is not None:
        raw_writer_r.release()
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    print("=================================================================")
    print(f"  Selesai memproses {frame_count} frame | Rata-rata FPS: {fps_meter.fps:.1f}")
    _print_eval_summary(last_person_m3d, last_obj_m3d, last_seg_3d)
    print(f"  [TERSIMPAN] Video Hasil : {out_video_path}")
    print(f"  [TERSIMPAN] Sampel PNG  : {out_sample_png}")
    print("=================================================================")


if __name__ == "__main__":
    main()
