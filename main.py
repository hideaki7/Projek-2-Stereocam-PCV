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
        print("  [1] Buat Data Simulasi Demo (tanpa perlu 2 kamera)")
        print("  [2] Ambil Foto Papan Catur Live")
        print("  [3] Kalibrasi Stereo Kamera")
        print("  [4] Ukur Subjek & Objek + FPS (Playback Rekaman)")
        print("  [5] Ukur Subjek & Objek + FPS (Kamera Live / Rekam [K])")
        print("  [6] Bandingkan Stereo vs Single Kamera (Playback Rekaman)")
        print("  [7] Bandingkan Stereo vs Single Kamera (Kamera Live)")
        print("  [0] Keluar")
        print("----------------------------------------------------------------------")
        choice = input("Pilih nomor menu [0-7]: ").strip()

        if choice == "0":
            break
        elif choice == "1":
            _run([PY, "00_simulasi_demo.py"])
        elif choice == "2":
            left = input("Indeks/URL Kamera Kiri [default: 2]: ").strip() or "2"
            right = input("Indeks/URL Kamera Kanan [default: 1]: ").strip() or "1"
            cols = input("Sudut dalam horizontal [default: 9]: ").strip() or "9"
            rows = input("Sudut dalam vertikal [default: 6]: ").strip() or "6"
            sq = input("Ukuran kotak dalam mm [default: 25.0]: ").strip() or "25.0"
            _run([PY, "01_ambil_data_kalibrasi.py", "--left", left, "--right", right, "--cols", cols, "--rows", rows, "--square-mm", sq])
        elif choice == "3":
            cols = input("Sudut dalam horizontal [default: 9]: ").strip() or "9"
            rows = input("Sudut dalam vertikal [default: 6]: ").strip() or "6"
            sq = input("Ukuran kotak dalam mm [default: 25.0]: ").strip() or "25.0"
            _run([PY, "02_kalibrasi_stereo.py", "--cols", cols, "--rows", rows, "--square-mm", sq])
        elif choice == "4":
            _run([PY, "03_ukur_objek_stereo.py", "--playback"])
        elif choice == "5":
            left = input("Indeks/URL/file Kamera Kiri [default: 2]: ").strip() or "2"
            right = input("Indeks/URL/file Kamera Kanan [default: 1]: ").strip() or "1"
            _run([PY, "03_ukur_objek_stereo.py", "--left", left, "--right", right])
        elif choice == "6":
            _run([PY, "04_bandingkan_single_kamera.py", "--playback"])
        elif choice == "7":
            left = input("Indeks/URL/file Kamera Kiri [default: 2]: ").strip() or "2"
            right = input("Indeks/URL/file Kamera Kanan [default: 1]: ").strip() or "1"
            _run([PY, "04_bandingkan_single_kamera.py", "--left", left, "--right", right])
        else:
            print("[!] Pilihan tidak dikenali.")


if __name__ == "__main__":
    main()
