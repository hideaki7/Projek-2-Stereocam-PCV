# Projek 2 - Stereo Camera (Pengolahan Citra Visual)

Repositori ini merupakan implementasi awal untuk tugas mata kuliah **Pengolahan Citra Visual (PCV)** mengenai sistem kalibrasi dan estimasi dimensi objek menggunakan **Stereo Camera**.

> **Catatan Status:** Proyek ini masih dalam tahap pengembangan awal (*draft*) dan pengujian menggunakan data simulasi, serta belum didemokan secara langsung menggunakan perangkat stereo kamera fisik.

## Tujuan Proyek

1. **Kalibrasi Stereo Kamera** menggunakan pola papan catur (*checkerboard*) ukuran A4 (`10x7` titik sudut dalam).
2. **Pengukuran Objek & Individu** untuk mengestimasi jarak, tinggi, dan panjang/lebar objek beserta individu di dalam video.
3. **Monitoring FPS** secara *real-time* selama pemrosesan video berlangsung.
4. **Evaluasi Perbandingan** antara pendekatan *Stereo Camera* (dua lensa) dengan *Single Camera* (monokular).

## Struktur Utama

- `pcv_stereo/` — Modul inti (konfigurasi, pembaca stream kamera/video, kalibrasi, estimasi disparitas & kedalaman, detektor, dan tampilan HUD).
- `00_simulasi_demo.py` — Generator data simulasi sementara untuk pengujian alur program.
- `01_ambil_data_kalibrasi.py` — Skrip pengambilan pasangan citra papan catur untuk kalibrasi.
- `02_kalibrasi_stereo.py` — Proses kalibrasi intrinsik, ekstrinsik, dan rektifikasi stereo.
- `03_ukur_objek_stereo.py` — Pengukuran jarak dan dimensi objek pada video stereo beserta indikator FPS.
- `04_bandingkan_single_kamera.py` — Perbandingan hasil estimasi dan FPS antara stereo kamera dengan single kamera.
- `main.py` — Menu CLI untuk menjalankan tahapan program.
- `checkboard a4.pdf` — Pola papan catur ukuran A4.

## Instalasi & Penggunaan Singkat

1. Instal pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan menu utama:
   ```bash
   python main.py
   ```
