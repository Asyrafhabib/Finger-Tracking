# Finger Tracking

Aplikasi Python untuk melacak dua tangan melalui webcam dan menampilkan tiga efek visual pada area di antara jari-jari. Pelacakan menggunakan MediaPipe Hand Landmarker, sedangkan pemrosesan gambar dan tampilan kamera menggunakan OpenCV.

## Fitur

- Mendeteksi hingga dua tangan secara real-time.
- Membentuk tiga area poligon dari ujung ibu jari, telunjuk, jari manis, dan kelingking pada kedua tangan.
- Menerapkan efek berbeda pada setiap area:
  - **Pop-art kartun** dengan garis tepi bergaya komik.
  - **Halftone merah-biru** dengan pola kotak.
  - **Glitch/CRT** dengan pergeseran warna dan scanline.
- Mencerminkan tampilan kamera agar gerakan terasa seperti bercermin.

Efek pada area tangan hanya muncul ketika kedua tangan terdeteksi.

## Persyaratan

- Python 3 yang didukung oleh MediaPipe.
- Webcam.
- File model `hand_landmarker.task` di folder yang sama dengan `main.py`.

## Instalasi

Buka terminal di folder proyek, lalu (opsional) buat dan aktifkan virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Pasang dependensi:

```powershell
py -m pip install opencv-python mediapipe numpy
```

## Menjalankan

Pastikan `hand_landmarker.task` berada di folder proyek, lalu jalankan:

```powershell
py main.py
```

Program menggunakan kamera default (`0`). Jika webcam tidak terbuka, ubah angka pada `cv2.VideoCapture(0)` di `main.py` ke indeks kamera lain yang tersedia.

Tekan **Q** atau **Esc** pada jendela kamera untuk keluar.
