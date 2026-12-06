from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcv_stereo.calibrator import StereoRigProfile
from pcv_stereo.config import DisparityConfig, MonocularPrior, ProjectPaths, UI_FONT
from pcv_stereo.depth_engine import StereoMetricEngine
from pcv_stereo.detectors import SceneTargetAnalyzer
from pcv_stereo.hud import (
    FpsMeter,
    draw_footer_help,
    draw_fps_badge,
    draw_mono_measurement,
    draw_stereo_measurement,
)
from pcv_stereo.monocular_baseline import SingleCameraEstimator
from pcv_stereo.video_sources import StereoStreamReader


def _export_comparison_plots(
    history: list[dict],
    gt_data: dict | None,
    out_png: Path,
) -> dict:
    frames = [h["frame"] for h in history]
    st_obj_z = np.array([h["stereo_obj_dist_cm"] for h in history], dtype=np.float64)
    mn_obj_z = np.array([h["mono_obj_dist_cm"] for h in history], dtype=np.float64)
    st_obj_w = np.array([h["stereo_obj_width_cm"] for h in history], dtype=np.float64)
    mn_obj_w = np.array([h["mono_obj_width_cm"] for h in history], dtype=np.float64)
    st_obj_h = np.array([h["stereo_obj_height_cm"] for h in history], dtype=np.float64)
    mn_obj_h = np.array([h["mono_obj_height_cm"] for h in history], dtype=np.float64)
    st_fps_arr = np.array([h["stereo_fps"] for h in history], dtype=np.float64)
    mn_fps_arr = np.array([h["mono_fps"] for h in history], dtype=np.float64)
    st_ms_arr = np.array([h["stereo_ms"] for h in history], dtype=np.float64)
    mn_ms_arr = np.array([h["mono_ms"] for h in history], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    ax1 = axes[0]
    ax1.plot(frames, st_obj_z, label="Stereo Camera (Triangulasi)", color="#16a34a", linewidth=2.2)
    ax1.plot(frames, mn_obj_z, label="Single Camera (Asumsi Monokular)", color="#dc2626", linestyle="--", linewidth=2.0)

    gt_z_arr = None
    if gt_data is not None and len(gt_data.get("frames", [])) >= len(history):
        gt_z_arr = np.array([gt_data["frames"][i]["object_distance_cm"] for i in range(len(history))])
        ax1.plot(frames, gt_z_arr, label="Jarak Sebenarnya (Ground Truth)", color="#1e293b", linestyle=":", linewidth=1.8)

    ax1.set_title("Perbandingan Estimasi Jarak Objek (Z)")
    ax1.set_xlabel("Frame Video")
    ax1.set_ylabel("Jarak Objek ke Kamera (cm)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2 = axes[1]
    ax2.plot(frames, st_obj_w, label="Lebar/Panjang - Stereo", color="#2563eb", linewidth=2.1)
    ax2.plot(frames, mn_obj_w, label="Lebar/Panjang - Single Cam", color="#ea580c", linestyle="--", linewidth=2.0)
    ax2.plot(frames, st_obj_h, label="Tinggi - Stereo", color="#0891b2", linewidth=1.8)
    ax2.plot(frames, mn_obj_h, label="Tinggi - Single Cam", color="#d97706", linestyle=":", linewidth=1.8)

    if gt_data is not None:
        true_w = float(gt_data.get("object_true_width_cm", 0.0))
        true_h = float(gt_data.get("object_true_height_cm", 0.0))
        if true_w > 0:
            ax2.axhline(true_w, color="#1e3a8a", alpha=0.45, linewidth=1.2, label=f"GT Lebar ({true_w:.0f} cm)")
        if true_h > 0:
            ax2.axhline(true_h, color="#134e4a", alpha=0.45, linewidth=1.2, label=f"GT Tinggi ({true_h:.0f} cm)")

    ax2.set_title("Stabilitas Dimensi Objek (Panjang/Lebar & Tinggi)")
    ax2.set_xlabel("Frame Video")
    ax2.set_ylabel("Ukuran Terukur (cm)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, ncol=2)

    ax3 = axes[2]
    mean_st_fps, mean_mn_fps = float(np.mean(st_fps_arr)), float(np.mean(mn_fps_arr))
    mean_st_ms, mean_mn_ms = float(np.mean(st_ms_arr)), float(np.mean(mn_ms_arr))

    bars = ax3.bar(
        ["Stereo Camera\n(2 Lensa + SGBM)", "Single Camera\n(1 Lensa Monokular)"],
        [mean_st_fps, mean_mn_fps],
        color=["#16a34a", "#f59e0b"],
        width=0.52,
    )
    top_fps = max(mean_st_fps, mean_mn_fps)
    for bar, ms_val in zip(bars, [mean_st_ms, mean_mn_ms]):
        yval = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.03 * top_fps,
            f"{yval:.1f} FPS\n({ms_val:.2f} ms)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_ylim(0, top_fps * 1.32)
    ax3.set_ylabel("Kecepatan Pemrosesan (FPS)")
    ax3.set_title("Perbandingan Kecepatan (FPS & Latensi)")
    ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    summary = {
        "jumlah_frame_dianalisis": len(history),
        "kinerja_kecepatan": {
            "stereo_rata_rata_fps": round(mean_st_fps, 2),
            "stereo_rata_rata_ms": round(mean_st_ms, 3),
            "single_rata_rata_fps": round(mean_mn_fps, 2),
            "single_rata_rata_ms": round(mean_mn_ms, 3),
            "rasio_fps_single_terhadap_stereo": round(mean_mn_fps / max(0.1, mean_st_fps), 2),
        },
        "stabilitas_ukuran_objek_cm": {
            "stereo_lebar_mean_std": [round(float(np.nanmean(st_obj_w)), 2), round(float(np.nanstd(st_obj_w)), 2)],
            "single_lebar_mean_std": [round(float(np.nanmean(mn_obj_w)), 2), round(float(np.nanstd(mn_obj_w)), 2)],
            "stereo_tinggi_mean_std": [round(float(np.nanmean(st_obj_h)), 2), round(float(np.nanstd(st_obj_h)), 2)],
            "single_tinggi_mean_std": [round(float(np.nanmean(mn_obj_h)), 2), round(float(np.nanstd(mn_obj_h)), 2)],
        },
    }

    if gt_z_arr is not None:
        true_w = float(gt_data["object_true_width_cm"])
        true_h = float(gt_data["object_true_height_cm"])
        summary["evaluasi_terhadap_ground_truth"] = {
            "mae_jarak_objek_stereo_cm": round(float(np.nanmean(np.abs(st_obj_z - gt_z_arr))), 2),
            "mae_jarak_objek_single_cm": round(float(np.nanmean(np.abs(mn_obj_z - gt_z_arr))), 2),
            "mae_lebar_objek_stereo_cm": round(float(np.nanmean(np.abs(st_obj_w - true_w))), 2),
            "mae_lebar_objek_single_cm": round(float(np.nanmean(np.abs(mn_obj_w - true_w))), 2),
            "mae_tinggi_objek_stereo_cm": round(float(np.nanmean(np.abs(st_obj_h - true_h))), 2),
            "mae_tinggi_objek_single_cm": round(float(np.nanmean(np.abs(mn_obj_h - true_h))), 2),
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Perbandingan Stereo Camera vs Single Camera.")
    parser.add_argument("--mode", choices=["dual", "sbs"], default="dual")
    parser.add_argument("--left", default="0", help="Sumber kamera/video kiri")
    parser.add_argument("--right", default="1", help="Sumber kamera/video kanan")
    parser.add_argument("--playback", action="store_true", help="Putar ulang video rekaman stereo")
    parser.add_argument("--loop", action="store_true", help="Ulangi pemutaran video")
    parser.add_argument("--use-demo", action="store_true", help="Gunakan video simulasi dengan Ground Truth")
    parser.add_argument("--face-width-cm", type=float, default=15.5, help="Referensi lebar wajah untuk Single Cam")
    parser.add_argument("--no-wls", action="store_true", help="Gunakan SGBM cepat tanpa WLS pada sisi Stereo")
    parser.add_argument("--headless", action="store_true", help="Proses langsung ke file MP4, PNG, dan JSON")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame (0 = seluruh video)")
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()

    profile = StereoRigProfile.load(paths.stereo_profile_file)
    stereo_engine = StereoMetricEngine(profile=profile, disp_cfg=DisparityConfig(use_wls_filter=not args.no_wls))
    mono_engine = SingleCameraEstimator(
        profile=profile, prior=MonocularPrior(reference_face_width_cm=args.face_width_cm)
    )

    analyzer_stereo = SceneTargetAnalyzer()
    analyzer_mono = SceneTargetAnalyzer()
    fps_stereo = FpsMeter(smoothing=0.85)
    fps_mono = FpsMeter(smoothing=0.85)

    gt_data = None
    if args.playback:
        left_src = str(paths.demo_videos_dir / "rekaman_left.mp4")
        right_src = str(paths.demo_videos_dir / "rekaman_right.mp4")
    elif args.use_demo:
        left_src = str(paths.demo_videos_dir / "demo_left.mp4")
        right_src = str(paths.demo_videos_dir / "demo_right.mp4")
        gt_file = paths.demo_videos_dir / "ground_truth_simulasi.json"
        if gt_file.exists():
            gt_data = json.loads(gt_file.read_text(encoding="utf-8"))
    else:
        left_src = args.left
        right_src = args.right if args.mode == "dual" else None

    out_video = paths.outputs_comparison / "video_stereo_vs_single.mp4"
    out_frame_png = paths.outputs_comparison / "frame_stereo_vs_single.png"
    out_chart_png = paths.outputs_comparison / "grafik_perbandingan_stereo_vs_single.png"
    out_json = paths.outputs_comparison / "ringkasan_perbandingan.json"

    writer: cv2.VideoWriter | None = None
    history: list[dict] = []
    frame_idx = 0

    win_name = "04 - Perbandingan Stereo Camera vs Single Camera"
    img_w, img_h = profile.image_size
    auto_enabled = bool(args.use_demo or args.headless)
    paused = False
    need_recompute_disp = True
    drag_state: dict = {
        "mode": "SUBJEK",
        "active": False,
        "start": None,
        "curr": None,
        "subject_roi": None,
        "object_roi": None,
    }
    snap_flash_until = 0.0
    last_snap_name = ""

    def _on_mouse_cmp(event: int, x: int, y: int, flags: int, param) -> None:
        cx = int(np.clip(x, 0, img_w - 1))
        cy = int(np.clip(y, 0, img_h - 1))
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < img_w and 0 <= y < img_h:
            drag_state["active"] = True
            drag_state["start"] = (cx, cy)
            drag_state["curr"] = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and drag_state["active"]:
            drag_state["curr"] = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and drag_state["active"]:
            drag_state["active"] = False
            x0, y0 = drag_state["start"]
            dx, dy = abs(cx - x0), abs(cy - y0)
            if dx >= 14 and dy >= 14:
                roi = (min(x0, cx), min(y0, cy), dx, dy)
                if drag_state["mode"] == "SUBJEK":
                    drag_state["subject_roi"] = roi
                else:
                    drag_state["object_roi"] = roi
            drag_state["start"] = None
            drag_state["curr"] = None

    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, img_w * 2, img_h + 96)
        cv2.setMouseCallback(win_name, _on_mouse_cmp)
        print("\n=== KONTROL PERBANDINGAN STEREO vs SINGLE CAMERA ===")
        print("  [SPACE]          : Pause / Play video")
        print("  [S] + Drag Kiri  : Kunci kotak SUBJEK (Mahasiswa) untuk kedua panel")
        print("  [O] + Drag Kiri  : Kunci kotak OBJEK untuk kedua panel")
        print("  [D]              : Ganti algoritma Depth Stereo")
        print("  [A]              : Toggle Auto-Deteksi | [P] Screenshot | [R] Reset | [Q] Selesai & Grafik\n")

    cached_raw_l: np.ndarray | None = None
    cached_raw_r: np.ndarray | None = None
    cached_rect_l: np.ndarray | None = None
    cached_rect_r: np.ndarray | None = None
    cached_disp_px: np.ndarray | None = None
    cached_gray_l: np.ndarray | None = None
    cached_gray_r: np.ndarray | None = None
    cached_undist_l: np.ndarray | None = None

    should_loop = (args.loop or args.playback) and not args.headless

    with StereoStreamReader(
        mode=args.mode,
        left_source=left_src,
        right_source=right_src,
        target_size=profile.image_size,
        loop_video=should_loop,
    ) as reader:
        while True:
            advance_frame = (not paused) or (cached_raw_l is None)
            if advance_frame:
                ok, raw_l, raw_r = reader.read()
                if not ok or raw_l is None or raw_r is None:
                    break
                cached_raw_l, cached_raw_r = raw_l, raw_r
                need_recompute_disp = True

            assert cached_raw_l is not None and cached_raw_r is not None
            raw_l, raw_r = cached_raw_l, cached_raw_r
            pending_sub = drag_state["subject_roi"]
            pending_obj = drag_state["object_roi"]

            t_st0 = time.perf_counter()
            if advance_frame or cached_rect_l is None or cached_rect_r is None:
                cached_rect_l, cached_rect_r = stereo_engine.rectify_pair(raw_l, raw_r)
            rect_l, rect_r = cached_rect_l, cached_rect_r

            if need_recompute_disp or cached_disp_px is None:
                cached_disp_px, cached_gray_l, cached_gray_r = stereo_engine.compute_disparity(rect_l, rect_r)
                need_recompute_disp = False
            assert cached_disp_px is not None and cached_gray_l is not None and cached_gray_r is not None
            disp_px, gray_l, gray_r = cached_disp_px, cached_gray_l, cached_gray_r

            if pending_sub is not None:
                analyzer_stereo.set_manual_person_roi(rect_l, pending_sub)
            if pending_obj is not None:
                analyzer_stereo.set_manual_object_roi(rect_l, pending_obj)

            p_st_det = analyzer_stereo.detect_person(
                rect_l, disp_px=disp_px, allow_auto=auto_enabled, update_tracker=advance_frame
            )
            o_st_det = analyzer_stereo.detect_object(
                rect_l, person=p_st_det, disp_px=disp_px, allow_auto=auto_enabled, update_tracker=advance_frame
            )

            p_st_m = (
                stereo_engine.measure_bbox(
                    "MAHASISWA",
                    p_st_det.body_bbox,
                    disp_px,
                    gray_l,
                    gray_r,
                    p_st_det.mask,
                    depth_bbox=p_st_det.face_bbox,
                )
                if p_st_det is not None
                else None
            )
            o_st_m = (
                stereo_engine.measure_bbox("OBJEK", o_st_det.bbox, disp_px, gray_l, gray_r, o_st_det.mask)
                if o_st_det is not None
                else None
            )
            if advance_frame:
                fps_stereo.tick_from_duration(time.perf_counter() - t_st0)

            t_mn0 = time.perf_counter()
            if advance_frame or cached_undist_l is None:
                cached_undist_l = mono_engine.undistort_single(raw_l)
            undist_l = cached_undist_l

            if pending_sub is not None:
                analyzer_mono.set_manual_person_roi(undist_l, mono_engine.map_rect_roi_to_mono(pending_sub))
                drag_state["subject_roi"] = None
            if pending_obj is not None:
                analyzer_mono.set_manual_object_roi(undist_l, mono_engine.map_rect_roi_to_mono(pending_obj))
                drag_state["object_roi"] = None

            p_mn_det = analyzer_mono.detect_person(
                undist_l, disp_px=None, allow_auto=auto_enabled, update_tracker=advance_frame
            )
            o_mn_det = analyzer_mono.detect_object(
                undist_l, person=p_mn_det, disp_px=None, allow_auto=auto_enabled, update_tracker=advance_frame
            )

            p_mn_m = (
                mono_engine.measure_person_from_face(
                    p_mn_det.face_bbox,
                    p_mn_det.body_bbox,
                    is_manual_body=analyzer_mono._person_tracking_active,
                )
                if p_mn_det is not None
                else None
            )
            o_mn_m = (
                mono_engine.measure_object_monocular(
                    o_mn_det.bbox,
                    estimated_person_dist_cm=p_mn_m.distance_cm if p_mn_m is not None else None,
                )
                if o_mn_det is not None
                else None
            )
            if advance_frame:
                fps_mono.tick_from_duration(time.perf_counter() - t_mn0)

            panel_st = rect_l.copy()
            panel_mn = undist_l.copy()

            if p_st_m is not None:
                draw_stereo_measurement(panel_st, p_st_m, color_bgr=(85, 235, 110))
            if o_st_m is not None:
                draw_stereo_measurement(panel_st, o_st_m, color_bgr=(50, 185, 255))
            if p_mn_m is not None:
                draw_mono_measurement(panel_mn, p_mn_m, color_bgr=(120, 210, 255))
            if o_mn_m is not None:
                draw_mono_measurement(panel_mn, o_mn_m, color_bgr=(70, 110, 255))

            draw_fps_badge(
                panel_st,
                fps=fps_stereo.fps,
                latency_ms=fps_stereo.frame_ms,
                mode_title="STEREO CAMERA (2 Lensa)",
                accent_bgr=(85, 235, 110),
            )
            draw_fps_badge(
                panel_mn,
                fps=fps_mono.fps,
                latency_ms=fps_mono.frame_ms,
                mode_title="SINGLE CAMERA (1 Lensa)",
                accent_bgr=(40, 180, 255),
            )

            if drag_state["active"] and drag_state["start"] and drag_state["curr"]:
                x0, y0 = drag_state["start"]
                x1, y1 = drag_state["curr"]
                drag_col = (90, 245, 110) if drag_state["mode"] == "SUBJEK" else (50, 195, 255)
                cv2.rectangle(panel_st, (x0, y0), (x1, y1), drag_col, 2, cv2.LINE_AA)

            if not args.headless:
                mode_col = (90, 240, 110) if drag_state["mode"] == "SUBJEK" else (50, 190, 255)
                mode_txt = f"DRAG: [{drag_state['mode'][0]}] {drag_state['mode']}"
                if paused:
                    mode_txt += " | PAUSED"
                cv2.rectangle(panel_st, (10, 72), (292, 96), (18, 20, 26), -1)
                cv2.rectangle(panel_st, (10, 72), (292, 96), mode_col, 1)
                cv2.putText(panel_st, mode_txt, (18, 89), UI_FONT, 0.46, mode_col, 1, cv2.LINE_AA)

            top_row = np.hstack([panel_st, panel_mn])
            # Tinggi banner 96 px menyisakan ruang 28 px di bawah untuk footer agar tidak bertumpuk.
            banner = np.full((96, top_row.shape[1], 3), (16, 18, 24), dtype=np.uint8)
            cv2.line(banner, (0, 0), (banner.shape[1], 0), (70, 80, 100), 1)

            if o_st_m is not None and o_mn_m is not None:
                diff_z = abs(o_st_m.distance_cm - o_mn_m.distance_cm)
                diff_w = abs(o_st_m.width_cm - o_mn_m.width_cm)
                line1 = (
                    f"OBJEK -> Stereo: Jarak={o_st_m.distance_cm:.1f}cm, Ukuran={o_st_m.width_cm:.1f}x{o_st_m.height_cm:.1f}cm  |  "
                    f"Single Cam: Jarak={o_mn_m.distance_cm:.1f}cm, Ukuran={o_mn_m.width_cm:.1f}x{o_mn_m.height_cm:.1f}cm"
                )
                line2 = (
                    f"SELISIH ESTIMASI: dJarak={diff_z:.1f} cm, dLebar={diff_w:.1f} cm  |  "
                    f"KECEPATAN: Single Cam ({fps_mono.fps:.1f} FPS) vs Stereo ({fps_stereo.fps:.1f} FPS)"
                )
                if advance_frame:
                    history.append(
                        {
                            "frame": frame_idx,
                            "stereo_obj_dist_cm": o_st_m.distance_cm,
                            "mono_obj_dist_cm": o_mn_m.distance_cm,
                            "stereo_obj_width_cm": o_st_m.width_cm,
                            "mono_obj_width_cm": o_mn_m.width_cm,
                            "stereo_obj_height_cm": o_st_m.height_cm,
                            "mono_obj_height_cm": o_mn_m.height_cm,
                            "stereo_fps": fps_stereo.fps,
                            "mono_fps": fps_mono.fps,
                            "stereo_ms": fps_stereo.frame_ms,
                            "mono_ms": fps_mono.frame_ms,
                        }
                    )
            else:
                line1 = "Tekan [SPACE] pause lalu drag [S] Subjek & [O] Objek pada panel kiri untuk membandingkan."
                line2 = f"FPS Stereo ({stereo_engine.depth_mode_label}): {fps_stereo.fps:.1f} | FPS Single Camera: {fps_mono.fps:.1f}"

            cv2.putText(banner, line1, (14, 24), UI_FONT, 0.46, (240, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(banner, line2, (14, 50), UI_FONT, 0.46, (90, 230, 255), 1, cv2.LINE_AA)

            canvas = np.vstack([top_row, banner])
            if not args.headless:
                draw_footer_help(
                    canvas,
                    "[S] Subjek | [O] Objek | [SPACE] Pause/Play | [D] Mode Stereo | [A] Auto | [P] Screenshot | [R] Reset | [Q] Selesai & Grafik",
                )
                if time.perf_counter() < snap_flash_until:
                    cv2.rectangle(canvas, (4, 4), (canvas.shape[1] - 5, canvas.shape[0] - 5), (70, 255, 110), 6)
                    cv2.rectangle(canvas, (360, 12), (920, 52), (18, 28, 20), -1)
                    cv2.putText(
                        canvas,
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
                    writer = cv2.VideoWriter(str(out_video), fourcc, 20.0, (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
                if frame_idx == 58 or frame_idx == 10:
                    cv2.imwrite(str(out_frame_png), canvas)
                frame_idx += 1

            if not args.headless:
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(15 if paused else 1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("s"), ord("S")):
                    drag_state["mode"] = "SUBJEK"
                    print("[MODE] Drag mouse di panel kiri untuk mengotaki SUBJEK (Mahasiswa).")
                elif key in (ord("o"), ord("O")):
                    drag_state["mode"] = "OBJEK"
                    print("[MODE] Drag mouse di panel kiri untuk mengotaki OBJEK.")
                elif key == ord(" "):
                    paused = not paused
                    print(f"[INFO] Playback: {'PAUSED' if paused else 'PLAYING'}")
                elif key in (ord("d"), ord("D")):
                    lbl = stereo_engine.cycle_depth_mode()
                    need_recompute_disp = True
                    print(f"[INFO] Mode Stereo diganti ke: {lbl}")
                elif key in (ord("a"), ord("A")):
                    auto_enabled = not auto_enabled
                    print(f"[INFO] Auto-Deteksi: {'AKTIF' if auto_enabled else 'NONAKTIF (Manual [S]/[O])'}")
                elif key in (ord("r"), ord("R")):
                    analyzer_stereo.clear_all_trackers()
                    analyzer_mono.clear_all_trackers()
                elif key in (ord("p"), ord("P")):
                    last_snap_name = f"screenshot_cmp_{int(time.time())}.png"
                    snap_file = paths.outputs_comparison / last_snap_name
                    cv2.imwrite(str(snap_file), canvas)
                    snap_flash_until = time.perf_counter() + 1.2
                    print(f"[TERSIMPAN] Tangkapan layar: {snap_file}")

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    if history:
        summary = _export_comparison_plots(history, gt_data=gt_data, out_png=out_chart_png)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=================================================================")
        print("  HASIL PERBANDINGAN STEREO CAMERA VS SINGLE CAMERA (POIN 3)     ")
        print("=================================================================")
        print(json.dumps(summary, indent=2))
        print("-----------------------------------------------------------------")
        print(f"  [TERSIMPAN] Video Perbandingan : {out_video}")
        print(f"  [TERSIMPAN] Frame Perbandingan : {out_frame_png}")
        print(f"  [TERSIMPAN] Grafik Analisis    : {out_chart_png}")
        print(f"  [TERSIMPAN] Ringkasan JSON     : {out_json}")
        print("=================================================================")


if __name__ == "__main__":
    main()
