"""
00_simulasi_demo.py
-------------------
Generator Dataset Simulasi Fisika Kamera Stereo (Pinhole + Distorsi Lensa Sejati).
Sangat berguna apabila Anda belum memasang 2 kamera / belum merekam video sendiri:
  1. Membuat 18 pasang citra kalibrasi papan catur A4 (10x7 sudut dalam, kotak 25.0 mm)
     dengan rotasi 3D beragam, baseline fisik sejati B = 8.50 cm, dan distorsi lensa.
  2. Membuat sepasang video stereo uji (demo_left.mp4 & demo_right.mp4) yang memuat
     Individu (Mahasiswa) + Objek Kotak yang bergerak maju mendekati kamera, lengkap
     dengan ukuran Ground-Truth untuk memvalidasi akurasi Stereo vs Single Camera.
"""

from __future__ import annotations

import argparse
import json
import cv2
import numpy as np

from pcv_stereo.config import BoardSpec, ProjectPaths


def _build_forward_distortion_maps(
    K: np.ndarray, dist: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Membuat peta remap untuk mengubah citra pinhole ideal menjadi citra terdistorsi lensa.
    Untuk setiap piksel terdistorsi (u_d, v_d), dicari asal piksel idealnya (u_p, v_p).
    """
    w, h = size
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_distorted = np.stack([uu.ravel(), vv.ravel()], axis=-1).reshape(-1, 1, 2)
    pts_pinhole = cv2.undistortPoints(pts_distorted, K, dist, P=K).reshape(h, w, 2)
    return pts_pinhole[:, :, 0].astype(np.float32), pts_pinhole[:, :, 1].astype(np.float32)


def _render_a4_checkerboard_texture(board: BoardSpec, px_per_mm: int = 4) -> tuple[np.ndarray, float]:
    """Menggambar tekstur papan catur A4 (297 x 210 mm) sesuai persis file 'checkboard a4.pdf'."""
    a4_w_mm, a4_h_mm = 297, 210
    tex_w, tex_h = a4_w_mm * px_per_mm, a4_h_mm * px_per_mm
    canvas = np.full((tex_h, tex_w, 3), 248, dtype=np.uint8)

    sq_mm = int(round(board.square_size_mm))
    margin_x_mm = 11
    margin_y_mm = 5
    cols_sq = board.inner_cols + 1  # 11 kotak
    rows_sq = board.inner_rows + 1  # 8 kotak

    for r in range(rows_sq):
        for c in range(cols_sq):
            if (r + c) % 2 == 0:
                x0 = (margin_x_mm + c * sq_mm) * px_per_mm
                y0 = (margin_y_mm + r * sq_mm) * px_per_mm
                x1 = x0 + sq_mm * px_per_mm
                y1 = y0 + sq_mm * px_per_mm
                canvas[y0:y1, x0:x1] = (18, 18, 18)

    # Titik sudut dalam pertama (0,0,0) berada di (margin_x + sq_mm, margin_y + sq_mm)
    return canvas, float(px_per_mm)


def _euler_deg_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    ax, ay, az = np.deg2rad([rx, ry, rz])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _make_room_background(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Membuat tekstur dinding ruang kelas/kamar pada bidang belakang agar SGBM memiliki fitur."""
    w, h = size
    bg = np.full((h, w, 3), (212, 216, 220), dtype=np.uint8)
    noise = rng.integers(-14, 15, size=(h // 2, w // 2, 1), dtype=np.int16)
    noise_up = cv2.resize(noise.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.clip(bg.astype(np.float32) + noise_up[:, :, None], 0, 255).astype(np.uint8)

    # Garis ubin dinding halus & papan tulis supaya tekstur natural
    for gx in range(0, w, 40):
        cv2.line(bg, (gx, 0), (gx, h), (195, 200, 206), 1)
    for gy in range(0, h, 40):
        cv2.line(bg, (0, gy), (w, gy), (195, 200, 206), 1)
    return bg


def _warp_planar_sprite_3d(
    dst_pinhole: np.ndarray,
    sprite_bgr: np.ndarray,
    sprite_mask: np.ndarray | None,
    corners_3d_cam_mm: np.ndarray,
    K: np.ndarray,
) -> None:
    """Memproyeksikan bidang 3D (4 titik sudut dalam mm pada koordinat kamera) ke kanvas pinhole."""
    if np.any(corners_3d_cam_mm[:, 2] <= 50.0):
        return

    proj_2d, _ = cv2.projectPoints(
        corners_3d_cam_mm.astype(np.float64),
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        K,
        None,
    )
    dst_quad = proj_2d.reshape(4, 2).astype(np.float32)
    sh, sw = sprite_bgr.shape[:2]
    src_quad = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)

    H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
    out_h, out_w = dst_pinhole.shape[:2]
    warped = cv2.warpPerspective(
        sprite_bgr, H_mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    if sprite_mask is None:
        mask_src = np.full((sh, sw), 255, dtype=np.uint8)
    else:
        mask_src = sprite_mask

    warped_mask = cv2.warpPerspective(
        mask_src, H_mat, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    sel = warped_mask > 127
    dst_pinhole[sel] = warped[sel]


def _build_student_sprite(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Membuat tekstur representasi Individu (Mahasiswa) berukuran proporsional:
      Lebar kanvas = 44.0 cm, Tinggi kanvas = 66.0 cm, Lebar kepala/wajah = 15.5 cm.
      Dilengkapi tekstur jaket & fitur wajah agar pencocokan stereo dan deteksi akurat.
    """
    px_per_cm = 8
    sw, sh = 44 * px_per_cm, 66 * px_per_cm  # 352 x 528 px
    sprite = np.zeros((sh, sw, 3), dtype=np.uint8)
    mask = np.zeros((sh, sw), dtype=np.uint8)

    cx = sw // 2
    # Bahu & jaket mahasiswa berwarna biru dongker/denim (kontras & tidak mirip warna kulit YCrCb)
    torso_top = int(20.5 * px_per_cm)
    cv2.ellipse(sprite, (cx, sh), (int(21 * px_per_cm), sh - torso_top), 0, 180, 360, (138, 78, 42), -1)
    cv2.ellipse(mask, (cx, sh), (int(21 * px_per_cm), sh - torso_top), 0, 180, 360, 255, -1)

    # Tambahkan pola kotak kemeja/jaket halus supaya disparitas permukaan tubuh sangat padat
    for y in range(torso_top, sh, 12):
        cv2.line(sprite, (0, y), (sw, y), (118, 64, 34), 2)
    for x in range(0, sw, 14):
        cv2.line(sprite, (x, torso_top), (x, sh), (156, 94, 52), 2)
    sprite[mask == 0] = 0

    # Kerah & Leher
    neck_w, neck_h = int(5.0 * px_per_cm), int(5.0 * px_per_cm)
    neck_y = int(17.0 * px_per_cm)
    cv2.rectangle(sprite, (cx - neck_w // 2, neck_y), (cx + neck_w // 2, neck_y + neck_h), (138, 166, 202), -1)
    cv2.rectangle(mask, (cx - neck_w // 2, neck_y), (cx + neck_w // 2, neck_y + neck_h), 255, -1)

    # Wajah oval realistis (Lebar wajah fisik = 15.5 cm -> radius X = 7.75 cm)
    head_cy = int(10.5 * px_per_cm)
    rx_face = int(round(7.75 * px_per_cm))
    ry_face = int(round(9.5 * px_per_cm))
    # Warna kulit natural dalam BGR (agar masuk rentang YCrCb & fitur Haar)
    cv2.ellipse(sprite, (cx, head_cy), (rx_face, ry_face), 0, 0, 360, (142, 172, 212), -1, cv2.LINE_AA)
    cv2.ellipse(mask, (cx, head_cy), (rx_face, ry_face), 0, 0, 360, 255, -1)

    # Rambut atas
    cv2.ellipse(sprite, (cx, int(6.8 * px_per_cm)), (rx_face + 3, int(5.6 * px_per_cm)), 0, 175, 365, (32, 34, 40), -1, cv2.LINE_AA)
    cv2.ellipse(mask, (cx, int(6.8 * px_per_cm)), (rx_face + 3, int(5.6 * px_per_cm)), 0, 175, 365, 255, -1)

    # Alis, Mata, Bayangan Hidung, Mulut (membantu fitur Haar Face & pencocokan StereoSGBM)
    eye_y = int(9.8 * px_per_cm)
    eye_dx = int(3.1 * px_per_cm)
    for sign in (-1, 1):
        ex = cx + sign * eye_dx
        cv2.line(sprite, (ex - 16, eye_y - 12), (ex + 16, eye_y - 10), (35, 35, 42), 4, cv2.LINE_AA)
        cv2.ellipse(sprite, (ex, eye_y), (13, 7), 0, 0, 360, (242, 242, 245), -1, cv2.LINE_AA)
        cv2.circle(sprite, (ex, eye_y), 6, (30, 28, 28), -1, cv2.LINE_AA)

    cv2.line(sprite, (cx, eye_y + 4), (cx - 4, eye_y + 28), (112, 138, 175), 3, cv2.LINE_AA)
    cv2.ellipse(sprite, (cx, eye_y + 30), (10, 5), 0, 0, 180, (108, 132, 168), 2, cv2.LINE_AA)
    cv2.ellipse(sprite, (cx, int(15.0 * px_per_cm)), (20, 7), 0, 10, 170, (82, 88, 155), 3, cv2.LINE_AA)

    # Sedikit tekstur mikro agar korelasi blok stereo tajam
    tex = rng.integers(-6, 7, size=(sh, sw, 1), dtype=np.int16)
    sprite = np.clip(sprite.astype(np.int16) + tex, 0, 255).astype(np.uint8)
    sprite[mask == 0] = 0
    return sprite, mask


def _build_box_object_sprite(rng: np.random.Generator) -> np.ndarray:
    """
    Membuat tekstur Objek Kotak Paket/Buku berwarna kontras (24.0 cm x 18.0 cm)
    dengan label & garis tekstur agar mudah dilacak dan dicocokkan disparitasnya.
    """
    px_per_cm = 10
    ow, oh = 24 * px_per_cm, 18 * px_per_cm
    box = np.full((oh, ow, 3), (52, 172, 68), dtype=np.uint8)  # Hijau zamrud cerah (tidak masuk rentang kulit)
    cv2.rectangle(box, (0, 0), (ow - 1, oh - 1), (28, 105, 38), 6)
    cv2.rectangle(box, (14, 14), (ow - 15, oh - 15), (95, 215, 110), 2)

    for gx in range(24, ow, 24):
        cv2.line(box, (gx, 14), (gx, oh - 14), (40, 145, 55), 1)
    for gy in range(24, oh, 24):
        cv2.line(box, (14, gy), (ow - 14, gy), (40, 145, 55), 1)

    cv2.putText(box, "OBJEK UJI", (26, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (250, 252, 255), 2, cv2.LINE_AA)
    cv2.putText(box, "24 x 18 cm", (32, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (18, 48, 22), 2, cv2.LINE_AA)

    grain = rng.integers(-8, 9, size=(oh, ow, 1), dtype=np.int16)
    return np.clip(box.astype(np.int16) + grain, 0, 255).astype(np.uint8)


def generate_simulation_dataset(num_calib_pairs: int = 18, num_video_frames: int = 120) -> None:
    paths = ProjectPaths()
    paths.ensure_all()
    board = BoardSpec()  # 10x7 sudut dalam, 25.0 mm sesuai 'checkboard a4.pdf'
    rng = np.random.default_rng(2026)

    img_size = (640, 480)
    w, h = img_size

    # Parameter Kamera Stereo Sejati (Ground Truth Rig):
    # Baseline fisik B ≈ 85.0 mm (8.50 cm) seperti jarak webcam laptop + kamera HP di sebelahnya
    K_true_L = np.array([[585.0, 0.0, 322.0], [0.0, 585.0, 238.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true_L = np.array([-0.085, 0.042, 0.0005, -0.0004, 0.0], dtype=np.float64)

    K_true_R = np.array([[588.0, 0.0, 318.5], [0.0, 588.0, 241.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true_R = np.array([-0.078, 0.036, -0.0004, 0.0006, 0.0], dtype=np.float64)

    # Sedikit ketidaksejajaran alami antar kamera (0.7 derajat) yang nanti diluruskan stereoRectify!
    R_true = _euler_deg_to_rotmat(rx=0.45, ry=-0.65, rz=0.55)
    T_true = np.array([[-85.0], [1.2], [-0.8]], dtype=np.float64)  # Kamera kanan berjarak 85 mm di sumbu +X

    fmap_lx, fmap_ly = _build_forward_distortion_maps(K_true_L, dist_true_L, img_size)
    fmap_rx, fmap_ry = _build_forward_distortion_maps(K_true_R, dist_true_R, img_size)

    # Bersihkan pasangan kalibrasi lama bila ada
    for old_f in list(paths.raw_pairs_left.glob("*.png")) + list(paths.raw_pairs_right.glob("*.png")):
        old_f.unlink()

    # =========================================================================
    # BAGIAN 1: Render 18 Pasang Citra Papan Catur A4 (10x7 sudut, 25 mm)
    # =========================================================================
    board_tex, px_per_mm = _render_a4_checkerboard_texture(board, px_per_mm=4)
    # Keempat pojok kertas A4 dalam sistem koordinat papan catur (titik (0,0,0) = sudut dalam pertama)
    # Karena margin kiri 11mm + 1 kotak 25mm = 36mm, margin atas 5mm + 1 kotak 25mm = 30mm:
    a4_corners_board_mm = np.array(
        [
            [-36.0, -30.0, 0.0],
            [297.0 - 36.0, -30.0, 0.0],
            [297.0 - 36.0, 210.0 - 30.0, 0.0],
            [-36.0, 210.0 - 30.0, 0.0],
        ],
        dtype=np.float64,
    )
    board_center_mm = np.array([112.5, 75.0, 0.0], dtype=np.float64)

    bg_calib = _make_room_background(img_size, rng)

    poses = []
    for idx in range(num_calib_pairs):
        # Sebarkan posisi X, Y, Z dan kemiringan 3D papan catur secara merata di bidang pandang kedua kamera
        col_slot = (idx % 3) - 1       # -1, 0, +1
        row_slot = ((idx // 3) % 2)    # 0, 1
        depth_mm = 500.0 + (idx % 5) * 75.0  # 500 mm .. 800 mm
        tx = 42.5 + col_slot * 68.0 + float(rng.uniform(-12.0, 12.0))
        ty = -25.0 + row_slot * 55.0 + float(rng.uniform(-10.0, 10.0))
        rx = float(rng.uniform(-24.0, 24.0))
        ry = float(rng.uniform(-26.0, 26.0))
        rz = float(rng.uniform(-14.0, 14.0))
        poses.append((tx, ty, depth_mm, rx, ry, rz))

    for i, (tx, ty, tz, rx, ry, rz) in enumerate(poses, start=1):
        R_board = _euler_deg_to_rotmat(rx, ry, rz)
        # Putar mengelilingi pusat papan lalu translasikan ke depan kamera kiri
        quad_L = (R_board @ (a4_corners_board_mm - board_center_mm).T).T + np.array([tx, ty, tz])
        quad_R = (R_true @ quad_L.T + T_true).T

        pin_L = bg_calib.copy()
        pin_R = bg_calib.copy()
        _warp_planar_sprite_3d(pin_L, board_tex, None, quad_L, K_true_L)
        _warp_planar_sprite_3d(pin_R, board_tex, None, quad_R, K_true_R)

        # Terapkan distorsi lensa sejati masing-masing kamera
        dist_L = cv2.remap(pin_L, fmap_lx, fmap_ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dist_R = cv2.remap(pin_R, fmap_rx, fmap_ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        fname = f"pair_{i:02d}.png"
        cv2.imwrite(str(paths.raw_pairs_left / fname), dist_L)
        cv2.imwrite(str(paths.raw_pairs_right / fname), dist_R)

    print(f"[OK] {num_calib_pairs} pasang citra kalibrasi papan catur A4 dibuat di: {paths.raw_pairs_left.parent}")

    # =========================================================================
    # BAGIAN 2: Render Video Stereo Uji (Individu Mahasiswa + Objek Bergerak)
    # =========================================================================
    wall_sprite = _make_room_background((960, 720), rng)
    student_sprite, student_mask = _build_student_sprite(rng)
    box_sprite = _build_box_object_sprite(rng)

    left_video_path = paths.demo_videos_dir / "demo_left.mp4"
    right_video_path = paths.demo_videos_dir / "demo_right.mp4"
    fps_out = 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_L = cv2.VideoWriter(str(left_video_path), fourcc, fps_out, img_size)
    writer_R = cv2.VideoWriter(str(right_video_path), fourcc, fps_out, img_size)

    # Dinding belakang pada Z = 2500 mm (250 cm)
    wall_quad_L = np.array(
        [
            [-1600.0, -1200.0, 2500.0],
            [1600.0, -1200.0, 2500.0],
            [1600.0, 1200.0, 2500.0],
            [-1600.0, 1200.0, 2500.0],
        ],
        dtype=np.float64,
    )
    wall_quad_R = (R_true @ wall_quad_L.T + T_true).T

    # Ground truth dimensi fisik
    student_w_mm, student_h_mm = 440.0, 660.0   # 44.0 cm x 66.0 cm (lebar bahu x tinggi kepala-pinggang)
    box_w_mm, box_h_mm = 240.0, 180.0           # Objek Kotak: Panjang/Lebar = 24.0 cm, Tinggi = 18.0 cm

    gt_frames = []
    for f_idx in range(num_video_frames):
        phase = float(f_idx) / max(1, num_video_frames - 1)

        # Mahasiswa berdiri stabil di sisi kanan pada jarak ~150 cm (sedikit goyang alami)
        z_student_mm = 1500.0 + 20.0 * np.sin(2.0 * np.pi * phase)
        x_student_mm = 250.0 + 10.0 * np.cos(2.0 * np.pi * phase)
        y_student_top_mm = -230.0

        stu_quad_L = np.array(
            [
                [x_student_mm - student_w_mm / 2, y_student_top_mm, z_student_mm],
                [x_student_mm + student_w_mm / 2, y_student_top_mm, z_student_mm],
                [x_student_mm + student_w_mm / 2, y_student_top_mm + student_h_mm, z_student_mm],
                [x_student_mm - student_w_mm / 2, y_student_top_mm + student_h_mm, z_student_mm],
            ],
            dtype=np.float64,
        )
        stu_quad_R = (R_true @ stu_quad_L.T + T_true).T

        # Objek Kotak di sisi kiri bergerak dari Z = 145 cm (sebidang mahasiswa) maju ke Z = 75 cm!
        z_box_mm = 1450.0 - 700.0 * np.sin(np.pi * phase) ** 0.85
        x_box_mm = -185.0 + 15.0 * np.sin(2.0 * np.pi * phase)
        y_box_center_mm = 55.0

        box_quad_L = np.array(
            [
                [x_box_mm - box_w_mm / 2, y_box_center_mm - box_h_mm / 2, z_box_mm],
                [x_box_mm + box_w_mm / 2, y_box_center_mm - box_h_mm / 2, z_box_mm],
                [x_box_mm + box_w_mm / 2, y_box_center_mm + box_h_mm / 2, z_box_mm],
                [x_box_mm - box_w_mm / 2, y_box_center_mm + box_h_mm / 2, z_box_mm],
            ],
            dtype=np.float64,
        )
        box_quad_R = (R_true @ box_quad_L.T + T_true).T

        pin_L = np.zeros((h, w, 3), dtype=np.uint8)
        pin_R = np.zeros((h, w, 3), dtype=np.uint8)

        # Render berurutan dari belakang ke depan (Painter's Algorithm sesuai Z)
        _warp_planar_sprite_3d(pin_L, wall_sprite, None, wall_quad_L, K_true_L)
        _warp_planar_sprite_3d(pin_R, wall_sprite, None, wall_quad_R, K_true_R)

        _warp_planar_sprite_3d(pin_L, student_sprite, student_mask, stu_quad_L, K_true_L)
        _warp_planar_sprite_3d(pin_R, student_sprite, student_mask, stu_quad_R, K_true_R)

        _warp_planar_sprite_3d(pin_L, box_sprite, None, box_quad_L, K_true_L)
        _warp_planar_sprite_3d(pin_R, box_sprite, None, box_quad_R, K_true_R)

        frame_L = cv2.remap(pin_L, fmap_lx, fmap_ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame_R = cv2.remap(pin_R, fmap_rx, fmap_ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        writer_L.write(frame_L)
        writer_R.write(frame_R)

        gt_frames.append(
            {
                "frame": f_idx,
                "student_distance_cm": round(float(z_student_mm / 10.0), 2),
                "object_distance_cm": round(float(z_box_mm / 10.0), 2),
                "object_width_cm": round(float(box_w_mm / 10.0), 2),
                "object_height_cm": round(float(box_h_mm / 10.0), 2),
            }
        )

    writer_L.release()
    writer_R.release()

    gt_meta = {
        "true_baseline_cm": round(float(np.linalg.norm(T_true) / 10.0), 3),
        "board_inner_corners": list(board.pattern_size),
        "board_square_mm": board.square_size_mm,
        "object_true_width_cm": 24.0,
        "object_true_height_cm": 18.0,
        "frames": gt_frames,
    }
    gt_path = paths.demo_videos_dir / "ground_truth_simulasi.json"
    gt_path.write_text(json.dumps(gt_meta, indent=2), encoding="utf-8")

    print(f"[OK] Video stereo uji ({num_video_frames} frame) dibuat:")
    print(f"     - Kiri : {left_video_path}")
    print(f"     - Kanan: {right_video_path}")
    print(f"     - Ground Truth: {gt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator dataset simulasi kamera stereo PCV.")
    parser.add_argument("--pairs", type=int, default=18, help="Jumlah pasangan foto papan catur A4")
    parser.add_argument("--frames", type=int, default=120, help="Jumlah frame video uji stereo")
    args = parser.parse_args()
    generate_simulation_dataset(num_calib_pairs=args.pairs, num_video_frames=args.frames)


if __name__ == "__main__":
    main()
