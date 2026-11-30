"""
04_bandingkan_single_kamera.py
------------------------------
Program Utama Poin Tugas 3 (sekaligus mencakup Poin 1 & Poin 2):
  - Membandingkan secara langsung STEREO CAMERA vs SINGLE CAMERA (Monokular)
    pada aliran video yang sama (baik live maupun rekaman/simulasi).
  - Memunculkan FPS masing-masing metode secara independen.
  - Menghasilkan video berdampingan, tangkapan layar perbandingan, grafik analisis
    ilmiah (Jarak, Konsistensi Ukuran Panjang/Lebar/Tinggi, dan Kecepatan FPS),
    serta laporan metrik JSON untuk bahan laporan/presentasi kuliah PCV.
"""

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
from pcv_stereo.config import DisparityConfig, MonocularPrior, ProjectPaths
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

    # Panel 1: Estimasi Jarak Objek (Z) sepanjang frame video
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

    # Panel 2: Konsistensi Pengukuran Panjang/Lebar & Tinggi Objek saat Jarak Berubah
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

    # Panel 3: Perbandingan Kinerja Komputasi (Rata-rata FPS & Latensi ms)
    ax3 = axes[2]
    mean_st_fps = float(np.mean(st_fps_arr))
    mean_mn_fps = float(np.mean(mn_fps_arr))
    mean_st_ms = float(np.mean(st_ms_arr))
    mean_mn_ms = float(np.mean(mn_ms_arr))

    bars = ax3.bar(
        ["Stereo Camera\n(2 Lensa + SGBM)", "Single Camera\n(1 Lensa Monokular)"],
        [mean_st_fps, mean_mn_fps],
        color=["#16a34a", "#f59e0b"],
        width=0.52,
    )
    for bar, ms_val in zip(bars, [mean_st_ms, mean_mn_ms]):
        yval = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + max(2.0, 0.03 * mean_mn_fps),
            f"{yval:.1f} FPS\n({ms_val:.2f} ms)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_ylim(0, max(mean_st_fps, mean_mn_fps) * 1.28)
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
    parser = argparse.ArgumentParser(description="Perbandingan Stereo Camera vs Single Camera (Poin 3).")
    parser.add_argument("--mode", choices=["dual", "sbs"], default="dual")
    parser.add_argument("--left", default="0", help="Sumber kamera/video kiri")
    parser.add_argument("--right", default="1", help="Sumber kamera/video kanan")
    parser.add_argument("--use-demo", action="store_true", help="Gunakan video simulasi dengan Ground Truth")
    parser.add_argument("--face-width-cm", type=float, default=15.5, help="Referensi lebar wajah untuk Single Cam")
    parser.add_argument("--no-wls", action="store_true", help="Gunakan SGBM cepat tanpa WLS pada sisi Stereo")
    parser.add_argument("--headless", action="store_true", help="Proses langsung ke file MP4, PNG, dan JSON")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame (0 = seluruh video)")
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_all()

    profile = StereoRigProfile.load(paths.stereo_profile_file)
    stereo_engine = StereoMetricEngine(
        profile=profile, disp_cfg=DisparityConfig(use_wls_filter=not args.no_wls)
    )
    mono_engine = SingleCameraEstimator(
        profile=profile, prior=MonocularPrior(reference_face_width_cm=args.face_width_cm)
    )

    analyzer_stereo = SceneTargetAnalyzer()
    analyzer_mono = SceneTargetAnalyzer()

    fps_stereo = FpsMeter(smoothing=0.85)
    fps_mono = FpsMeter(smoothing=0.85)

    gt_data = None
    if args.use_demo:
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
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    with StereoStreamReader(
        mode=args.mode,
        left_source=left_src,
        right_source=right_src,
        target_size=profile.image_size,
    ) as reader:
        while True:
            ok, raw_l, raw_r = reader.read()
            if not ok or raw_l is None or raw_r is None:
                break

            # ===============================================================
            # 1. Jalur STEREO CAMERA (Rektifikasi 2 Citra + Disparitas + 3D)
            # ===============================================================
            t_st0 = time.perf_counter()
            rect_l, rect_r = stereo_engine.rectify_pair(raw_l, raw_r)
            disp_px, gray_l, gray_r = stereo_engine.compute_disparity(rect_l, rect_r)
            p_st_det = analyzer_stereo.detect_person(rect_l, disp_px=disp_px)
            o_st_det = analyzer_stereo.detect_object(rect_l, person=p_st_det, disp_px=disp_px)

            p_st_m = (
                stereo_engine.measure_bbox(
                    "MAHASISWA", p_st_det.body_bbox, disp_px, gray_l, gray_r, p_st_det.mask
                )
                if p_st_det is not None
                else None
            )
            o_st_m = (
                stereo_engine.measure_bbox(
                    "OBJEK", o_st_det.bbox, disp_px, gray_l, gray_r, o_st_det.mask
                )
                if o_st_det is not None
                else None
            )
            dt_stereo = time.perf_counter() - t_st0
            fps_stereo.tick_from_duration(dt_stereo)

            # ===============================================================
            # 2. Jalur SINGLE CAMERA (1 Lensa Saja + Asumsi Prior Monokular)
            # ===============================================================
            t_mn0 = time.perf_counter()
            undist_l = mono_engine.undistort_single(raw_l)
            p_mn_det = analyzer_mono.detect_person(undist_l, disp_px=None)
            o_mn_det = analyzer_mono.detect_object(undist_l, person=p_mn_det, disp_px=None)

            p_mn_m = (
                mono_engine.measure_person_from_face(p_mn_det.face_bbox, p_mn_det.body_bbox)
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
            dt_mono = time.perf_counter() - t_mn0
            fps_mono.tick_from_duration(dt_mono)

            # ===============================================================
            # 3. Visualisasi Side-by-Side & Tabel Selisih Langsung
            # ===============================================================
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

            top_row = np.hstack([panel_st, panel_mn])
            banner = np.full((74, top_row.shape[1], 3), (16, 18, 24), dtype=np.uint8)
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
                line1 = "Mendeteksi Individu (Mahasiswa) dan Objek pada kedua pipeline..."
                line2 = f"FPS Stereo: {fps_stereo.fps:.1f} | FPS Single Camera: {fps_mono.fps:.1f}"

            cv2.putText(banner, line1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(banner, line2, (16, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 230, 255), 1, cv2.LINE_AA)

            canvas = np.vstack([top_row, banner])
            if not args.headless:
                draw_footer_help(canvas, "Tekan [Q] atau [ESC] untuk mengakhiri & membuat grafik perbandingan")

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_video), fourcc, 25.0, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)

            # Simpan frame saat objek berada jauh di depan mahasiswa (sekitar pertengahan video)
            if frame_idx == 58 or frame_idx == 10:
                cv2.imwrite(str(out_frame_png), canvas)

            frame_idx += 1

            if not args.headless:
                cv2.imshow(win_name, canvas)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                    break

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
