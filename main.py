"""
main.py
-------
Menu Peluncur Terpadu Tugas Pengolahan Citra Visual (PCV) - Stereo Camera.
Memudahkan mahasiswa menjalankan seluruh tahapan tugas (0 s/d 3) secara berurutan.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Menjalankan: {' '.join(cmd)}\n")
    subprocess.run(cmd, cwd=str(ROOT), check=False)


def main() -> None:
    while True:
        print("\n======================================================================")
        print("   SISTEM VISI STEREO - TUGAS PENGOLAHAN CITRA VISUAL (PCV)           ")
        print("======================================================================")
        print("  [1] Buat Data Simulasi Demo (Coba sekarang tanpa perlu 2 kamera!)")
        print("  [2] Ambil Foto Papan Catur A4 Live (Webcam Laptop + HP DroidCam)")
        print("  [3] Poin 0: Jalankan Kalibrasi Stereo Kamera (Papan Catur 10x7)")
        print("  [4] Poin 1 & 2: Ukur Jarak/Tinggi/Panjang/Lebar + FPS (Mode Demo)")
        print("  [5] Poin 1 & 2: Ukur Jarak/Tinggi/Panjang/Lebar + FPS (Kamera Live)")
        print("  [6] Poin 3: Bandingkan Stereo vs Single Kamera (Mode Demo)")
        print("  [7] Poin 3: Bandingkan Stereo vs Single Kamera (Kamera Live)")
        print("  [0] Keluar")
        print("----------------------------------------------------------------------")
        choice = input("Pilih nomor menu [0-7]: ").strip()

        if choice == "0":
            break
        elif choice == "1":
            _run([PY, "00_simulasi_demo.py"])
        elif choice == "2":
            left = input("Masukkan indeks/URL Kamera Kiri [default: 0]: ").strip() or "0"
            right = input("Masukkan indeks/URL Kamera Kanan [default: 1]: ").strip() or "1"
            sq = input("Ukuran kotak papan catur A4 dalam mm [default: 25.0]: ").strip() or "25.0"
            _run([PY, "01_ambil_data_kalibrasi.py", "--left", left, "--right", right, "--square-mm", sq])
        elif choice == "3":
            sq = input("Ukuran kotak papan catur A4 dalam mm [default: 25.0]: ").strip() or "25.0"
            _run([PY, "02_kalibrasi_stereo.py", "--square-mm", sq])
        elif choice == "4":
            _run([PY, "03_ukur_objek_stereo.py", "--use-demo", "--loop"])
        elif choice == "5":
            left = input("Masukkan indeks/URL/file Kamera Kiri [default: 0]: ").strip() or "0"
            right = input("Masukkan indeks/URL/file Kamera Kanan [default: 1]: ").strip() or "1"
            _run([PY, "03_ukur_objek_stereo.py", "--left", left, "--right", right])
        elif choice == "6":
            _run([PY, "04_bandingkan_single_kamera.py", "--use-demo"])
        elif choice == "7":
            left = input("Masukkan indeks/URL/file Kamera Kiri [default: 0]: ").strip() or "0"
            right = input("Masukkan indeks/URL/file Kamera Kanan [default: 1]: ").strip() or "1"
            _run([PY, "04_bandingkan_single_kamera.py", "--left", left, "--right", right])
        else:
            print("[!] Pilihan tidak dikenali.")


if __name__ == "__main__":
    main()
