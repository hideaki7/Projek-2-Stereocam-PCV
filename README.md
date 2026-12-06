# Sistem Kalibrasi & Pengukuran Dimensi 3D Berbasis Stereo Camera (PCV)

Laporan dan implementasi tugas mata kuliah **Pengolahan Citra Visual (PCV)** mengenai kalibrasi stereo kamera berbasis papan catur, rektifikasi epipolar, estimasi peta kedalaman (*disparity / depth map*), pengukuran tinggi subjek (mahasiswa) dan dimensi objek dalam video ber-FPS *real-time*, serta evaluasi perbandingannya terhadap ukuran fisik asli dan *single camera* (monokular).

---

## 1. Spesifikasi Perangkat & Lingkungan

- **Perangkat Stereo Kamera:** Rig stereo lab berbahan 2× webcam **EMEET SmartCam C960 4K** (`--left 2 --right 1`, resolusi `640×480`, format `MJPG` agar tidak terjadi rebutan *bandwidth* USB).
- **Target Kalibrasi:** Papan catur (*checkerboard*) dengan **`9 × 6` titik sudut dalam** (`10 × 7` kotak) dan ukuran fisik sisi kotak **`25.0 mm`**.
- **Pustaka Pemrosesan Video:** Murni **OpenCV (`opencv-contrib-python`)** dan **NumPy** *(Matplotlib hanya dimuat secara lazy saat mengekspor grafik evaluasi laporan)*.
- **Input Pengukuran:** Video stereo tersinkronisasi (`rekaman_left.mp4` & `rekaman_right.mp4`) yang direkam langsung di lab, dengan mahasiswa berdiri penuh sambil memegang satu kotak teh celup **Tong Tji**.

---

## 2. Alur Kerja & Logika Program

### A. Kalibrasi Stereo Kamera ([01_ambil_data_kalibrasi.py](01_ambil_data_kalibrasi.py), [02_kalibrasi_stereo.py](02_kalibrasi_stereo.py), [calibrator.py](pcv_stereo/calibrator.py))
1. **Akuisisi Pasangan Citra:** Mengambil pasangan foto papan catur dari berbagai posisi dan kemiringan menggunakan deteksi cepat skala 0.5× + fitur *auto-timer* 2 detik dan `grab()` ganda agar jeda waktu antar-lensa minimal.
2. **Kalibrasi Intrinsik & Penyaringan *Outlier*:** Sudut papan catur dideteksi sub-piksel (`cv2.findChessboardCornersSB` dengan *fallback* `findChessboardCorners` + `cornerSubPix`) terhadap grid koordinat 3D metrik dalam satuan milimeter (`25.0 mm`). `cv2.calibrateCamera` dijalankan untuk masing-masing lensa, lalu pasangan citra ber-error tertinggi disaring otomatis (`keep_fraction = 0.88`) dan dikalibrasi ulang.
3. **Kalibrasi Ekstrinsik Stereo:** `cv2.stereoCalibrate` (`CALIB_FIX_INTRINSIC`) menghitung rotasi $R$ dan vektor translasi $T$ antar-kamera sehingga diperoleh jarak fisik antar-lensa (**Baseline** $B = \|T\|_2$).

| Parameter Kalibrasi | Hasil |
| :--- | :--- |
| Pasangan Citra Valid Terpakai | `27` pasang (`640 × 480 px`) |
| RMS Error Kamera Kiri / Kanan | `0.3179 px` / `0.3114 px` |
| **RMS Error Stereo Gabungan** | **`0.3915 px`** |
| **Baseline Fisik ($B = \|T\|_2$)** | **`10.70 cm` (`107.04 mm`)** |
| *Focal Length* Intrinsik Kiri / Kanan ($f_x$) | `502.43 px` / `502.15 px` |
| *Focal Length* Terektifikasi ($f_{\text{rect}}$) | `505.01 px` (`alpha = 0.75`) |
| Vektor Translasi $T$ | `[-107.02, -1.32, +1.04] mm` |

| Deteksi Sudut Papan Catur (`9×6`) | Evaluasi Error Reproyeksi & Sebaran Residu |
| :---: | :---: |
| ![Deteksi Sudut](outputs/kalibrasi/deteksi_sudut_papan_catur.png) | ![Evaluasi Error Kalibrasi](outputs/kalibrasi/evaluasi_error_kalibrasi.png) |

---

### B. Rektifikasi Epipolar Stereo ([calibrator.py](pcv_stereo/calibrator.py))
- Menggunakan `cv2.stereoRectify(..., flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.75)` dan `cv2.initUndistortRectifyMap` (`CV_16SC2`) untuk meluruskan distorsi lensa sekaligus menyejajarkan bidang epipolar kiri dan kanan pada baris piksel $y$ yang sama.
- Penggunaan `alpha=0.75` menjaga panjang fokus terektifikasi (`505.01 px`) tetap mendekati skala asli (`502.4 px`) sehingga tidak terjadi *zoom-crop* berlebih dan seluruh tubuh subjek dari kepala hingga kaki tetap utuh dalam *frame*.
- **Verifikasi Epipolar:** Pemeriksaan titik fitur ORB pada pasangan video terektifikasi menghasilkan selisih vertikal **`median |dy| = 0.00 px`**, membuktikan titik yang sama berada pada garis horizontal yang sejajar.

![Perbandingan Rektifikasi Epipolar](outputs/kalibrasi/perbandingan_rektifikasi_epipolar.png)

---

### C. Disparity, Depth Map, & Pengukuran 3D dalam Video ([03_ukur_objek_stereo.py](03_ukur_objek_stereo.py), [depth_engine.py](pcv_stereo/depth_engine.py), [detectors.py](pcv_stereo/detectors.py))
1. **Estimasi Disparitas & Depth Map:** Menggunakan **StereoSGBM 3-Way** (`numDisparities = 128`, `blockSize = 7`) dengan pra-pemrosesan CLAHE + *Gaussian blur* dan penyaringan tepi **WLS Filter (`ximgproc`)** + `medianBlur(5)`. Tersedia juga pergantian mode langsung saat *runtime* (`SGBM+WLS`, `SGBM-HQ+WLS` 8-arah `HH4`, `StereoBM+WLS`, dan `SGBM-FAST`), serta visualisasi **Depth Map Metrik** berskala logaritmik (`0.5 m – 5.5 m`).
2. **Ekstraksi Jarak Tahan Bocor Latar:** Untuk setiap target, disparitas $d$ dihitung dari kombinasi persentil ke-65 area inti tengah (65% ROI) dan sampel pencocokan template epipolar 1D sub-piksel (`TM_CCOEFF_NORMED` + interpolasi parabola). Khusus **Subjek (Mahasiswa)**, area kedalaman dikunci pada inti torso atas agar latar belakang di sela kaki tidak memengaruhi jarak $Z$.
3. **Konversi Metrik 3D (cm):**
   $$Z = \frac{f \cdot B}{d}, \qquad W = \frac{\Delta u \cdot Z}{f}, \qquad H = \frac{\Delta v \cdot Z}{f}$$
   *(Tersedia juga penggaris 3D 2-titik $L_{3D} = \sqrt{\Delta X^2 + \Delta Y^2 + \Delta Z^2}$ dengan klik cepat 2 titik.)*
4. **Alur Video & Pelacakan:** Mendukung rekam video stereo mentah (`[K]`) pada kecepatan tinggi lalu *playback* (`--playback`) dengan *pause* (`[SPACE]`) untuk mengotaki **Subjek (`[S]`)** dan **Objek (`[O]`)**, diikuti pelacakan otomatis lintas *frame* menggunakan **CSRT Tracker** beserta penghitung **FPS** (`Exponential Moving Average`).

| Objek Fisik Asli (Kotak Teh Tong Tji: P = 13 cm, L = 7 cm) | Hasil Pengukuran Stereo 3D + Depth Map Metrik + FPS |
| :---: | :---: |
| <img src="outputs/pengukuran/objek_asli_tongtji.jpg" width="320" alt="Objek Asli Tong Tji"> | ![Hasil Pengukuran Stereo](outputs/pengukuran/hasil_pengukuran_stereo.png) |

**Video Dokumentasi Pengukuran Stereo (Wajib):**
- [Lihat / Unduh Video Hasil Pengukuran Stereo (`outputs/pengukuran/hasil_ukur_stereo.mp4`)](outputs/pengukuran/hasil_ukur_stereo.mp4)

---

### D. Perbandingan Stereo Camera vs Single Camera ([04_bandingkan_single_kamera.py](04_bandingkan_single_kamera.py), [monocular_baseline.py](pcv_stereo/monocular_baseline.py))
- Pipeline **Single Camera** hanya memproses citra lensa kiri (`undistort_single`). Tanpa *baseline* $B$, kamera tunggal mengalami *scale ambiguity* sehingga terpaksa memakai prinsip *Triangle Similarity* dengan asumsi lebar tubuh rata-rata ($W_{\text{tubuh}} = 45\text{ cm}$) untuk menaksir jarak subjek dan mengasumsikan objek berada sebidang dengan subjek.
- Agar kotak Subjek dan Objek yang dipilih pada panel kiri (*Stereo*) menunjuk target yang persis sama pada panel kanan (*Single Camera*), koordinat ROI dipetakan melalui homografi eksak:
  $$H_{\text{rect}\to\text{mono}} = K_{\text{mono}} \cdot R_1^T \cdot P_{1,3\times 3}^{-1}$$

![Perbandingan Stereo vs Single Camera](outputs/perbandingan/frame_stereo_vs_single.png)

![Grafik Perbandingan Stereo vs Single Camera](outputs/perbandingan/grafik_perbandingan_stereo_vs_single.png)

**Video Dokumentasi Perbandingan Stereo vs Single Camera (Wajib):**
- [Lihat / Unduh Video Perbandingan Stereo vs Single Camera (`outputs/perbandingan/video_stereo_vs_single.mp4`)](outputs/perbandingan/video_stereo_vs_single.mp4)

---

## 3. Evaluasi Hasil Pengukuran vs Ukuran Fisik Asli

Pengujian dilakukan pada **145 *frame* video rekaman lab** (jarak berdiri $\approx 3{,}37\text{ m}$ dari kamera, kotak teh Tong Tji dipegang dalam posisi tegak sehingga sisi vertikal = Panjang `13.0 cm` dan sisi horizontal = Lebar `7.0 cm`):

| Target & Dimensi | Ukuran Asli (Manual) | Hasil Stereo Camera (Mean) | Error Stereo | Hasil Single Camera (Mean) | Error Single Cam |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Subjek — Jarak ($Z$)** | ~`335–340 cm` | **`336.82 cm`** | — | `300.60 cm` | *underestimate* `~36 cm` |
| **Subjek — Tinggi Badan** | **`174.0 cm`** | **`174.74 cm`** | **`0.43%` (`+0.74 cm`)** | `153.77 cm` | `11.62%` (`-20.23 cm`) |
| **Objek (Tong Tji) — Panjang / Tinggi ($P$)** | **`13.0 cm`** | **`13.26 ± 0.03 cm`** | **`2.02%` (`+0.26 cm`)** | `11.87 ± 0.12 cm` | `8.69%` (`-1.13 cm`) |
| **Objek (Tong Tji) — Lebar ($L$)** | **`7.0 cm`** | **`9.28 ± 0.02 cm`** | `32.63%` (`+2.28 cm`) | `8.48 ± 0.09 cm` | `21.14%` (`+1.48 cm`) |
| **Kecepatan Pemrosesan (FPS, dgn 2× CSRT)** | — | `6.86 FPS` (`146.2 ms`) | — | **`10.95 FPS` (`91.8 ms`)** | **`1.60×` lebih cepat** |

### Analisis Singkat Hasil Evaluasi
1. **Akurasi Dimensi Vertikal & Tinggi Sangat Baik:** Stereo camera mengukur tinggi badan dengan error **`0.43%`** (`174.74 cm` vs `174.0 cm`) dan panjang vertikal kotak Tong Tji dengan error **`2.02%`** (`13.26 cm` vs `13.0 cm`), jauh lebih presisi dibanding *Single Camera* (`11.62%` & `8.69%`) yang bias akibat asumsi skala.
2. **Penyebab Selisih pada Lebar Kotak (`9.28 cm` vs `7.0 cm`):** Pada jarak `3.37 m` dengan resolusi `640×480` ($f = 505\text{ px}$), **1 piksel setara `0.67 cm`**. Kotak yang dipegang sedikit miring membuat sisi ketebalan samping kotak dan jari tangan ikut tampak sekitar `3–4 piksel` (`~2.3 cm`) pada dimensi horizontalnya.
3. ***Trade-off* Stereo vs Single Camera:** *Stereo Camera* unggul telak dalam akurasi kedalaman & konsistensi dimensi absolut (std `±0.03 cm`) tanpa perlu mengetahui ukuran target sebelumnya, namun membutuhkan komputasi lebih berat (FPS lebih rendah dibanding *Single Camera*) serta menuntut posisi dudukan kedua lensa yang kaku agar kalibrasi epipolar tidak bergeser.

---

## 4. Struktur Program & Cara Menjalankan

- `pcv_stereo/` — Modul inti (`config.py`, `video_sources.py`, `calibrator.py`, `depth_engine.py`, `monocular_baseline.py`, `detectors.py`, `hud.py`).
- `01_ambil_data_kalibrasi.py` — Akuisisi pasangan citra papan catur stereo.
- `02_kalibrasi_stereo.py` — Kalibrasi intrinsik, ekstrinsik, rektifikasi Bouguet, & grafik evaluasi.
- `03_ukur_objek_stereo.py` — Rekam video stereo (`[K]`), *playback* (`--playback`), peta kedalaman, pengukuran Subjek (`[S]`) & Objek (`[O]`), serta FPS.
- `04_bandingkan_single_kamera.py` — Perbandingan langsung *Stereo* vs *Single Camera* beserta ekspor grafik & ringkasan JSON.
- `main.py` — Menu peluncur CLI terpadu.

```bash
pip install -r requirements.txt

# 1. Ambil foto papan catur & kalibrasi stereo
python 01_ambil_data_kalibrasi.py --left 2 --right 1 --cols 9 --rows 6 --square-mm 25.0
python 02_kalibrasi_stereo.py --cols 9 --rows 6 --square-mm 25.0

# 2. Rekam video stereo [K] lalu playback & ukur Subjek [S] + Objek [O]
python 03_ukur_objek_stereo.py --left 2 --right 1
python 03_ukur_objek_stereo.py --playback

# 3. Bandingkan Stereo Camera vs Single Camera
python 04_bandingkan_single_kamera.py --playback
```

---

## 5. Daftar Pustaka

1. Orr, C. *Stereo Camera Calibration*. GitHub Repository. https://github.com/ChristianOrr/stereo-camera-calibration
2. OpenCV Documentation. *Camera Calibration and 3D Reconstruction (`calib3d`) & Disparity Map Post-Filtering (`ximgproc`)*. https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
3. Zhang, Z. (2000). *A Flexible New Technique for Camera Calibration*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11), 1330–1334.
4. Hirschmüller, H. (2008). *Stereo Processing by Semiglobal Matching and Mutual Information*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 30(2), 328–341.
5. Bradski, G., & Kaehler, A. (2008). *Learning OpenCV: Computer Vision with the OpenCV Library* (Bab Stereo Calibration & Bouguet's Rectification). O'Reilly Media.
