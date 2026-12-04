import cv2
import mediapipe as mp
import numpy as np
import time

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Inisialisasi HandLandmarker (Task API)
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2)

landmarker = HandLandmarker.create_from_options(options)

# Drawing Utils
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles
# Kita ambil koneksi dari drawing_styles atau modul terkait jika tersedia, 
# Atau definisikan secara manual jika tidak ada.
# Untuk HandLandmarker, koneksi tersimpan di mp.tasks.vision.HandLandmarksConnections
try:
    HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
except AttributeError:
    # Fallback
    HAND_CONNECTIONS = frozenset([(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)])

# === FUNGSI-FUNGSI EFEK (Spider-Man Brand New Day Style) ===

def effect_front(img):
    """Top 1: Efek Kartun Komik (High Saturation Pop-art Spider-Verse)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    # Tepi garis komik yang tebal
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    
    # Warna yang di-saturasi tinggi (Pop-art)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.add(s, 60) # Naikkan saturasi
    hsv_boost = cv2.merge((h, s, v))
    color_boost = cv2.cvtColor(hsv_boost, cv2.COLOR_HSV2BGR)
    
    color = cv2.bilateralFilter(color_boost, 9, 250, 250)
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return cartoon

def effect_top(img):
    """Top 2: Efek Halftone Retro Merah-Biru (Ben-Day Dots)"""
    h, w = img.shape[:2]
    # Resize ke kecil untuk efek grid/titik saat dibesarkan kembali
    small = cv2.resize(img, (w // 6, h // 6), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    
    # Thresholding tinggi kontras
    _, binary = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
    bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    # Warna Merah dan Biru khas Spider-Man klasik
    red = np.array([40, 40, 220], dtype=np.uint8)  # BGR
    blue = np.array([220, 100, 40], dtype=np.uint8) # BGR
    
    bgr[np.all(bgr == [0, 0, 0], axis=-1)] = blue
    bgr[np.all(bgr == [255, 255, 255], axis=-1)] = red
    
    # Perbesar ulang dengan NEAREST agar titik-titiknya kotak tegas (Halftone komik)
    halftone = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_NEAREST)
    return halftone

def effect_bottom(img):
    """Top 3: Efek Glitch / Chromatic Aberration CRT Spider-Verse"""
    shift = 20
    b, g, r = cv2.split(img)
    
    # Geser channel merah ke kanan bawah
    M_r = np.float32([[1, 0, shift], [0, 1, shift//2]])
    r_shifted = cv2.warpAffine(r, M_r, (img.shape[1], img.shape[0]))
    
    # Geser channel biru ke kiri atas
    M_b = np.float32([[1, 0, -shift], [0, 1, -shift//2]])
    b_shifted = cv2.warpAffine(b, M_b, (img.shape[1], img.shape[0]))
    
    merged = cv2.merge((b_shifted, g, r_shifted))
    
    # Tambahkan tekstur garis Horizontal Scanline CRT (TV lama / Glitch)
    merged[::4, :] = merged[::4, :] // 2
    return merged

def effect_sides(img):
    """Efek Duotone Merah-Biru (Red/Blue Tint)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blue_tint = np.full_like(img, (200, 50, 50)) # BGR Blue
    red_tint = np.full_like(img, (50, 50, 200))  # BGR Red
    mask = gray > 120
    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
    res = np.where(mask_3d, red_tint, blue_tint)
    gray_3d = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    final = cv2.addWeighted(res, 0.7, gray_3d, 0.3, 0)
    return final

def effect_back(img):
    """Efek Invert/Negative untuk Quad ke-5"""
    return cv2.bitwise_not(img)

# === FUNGSI WARPING KOTAK 3D ===

def draw_quad(canvas, points, texture, outline_opacity=0.3):
    """
    Hanya menempelkan efek pada area di dalam polygon (masking).
    Serta menambahkan outline tipis di sekelilingnya dengan opacity tertentu.
    """
    points = np.array(points, dtype=np.int32)
    
    # Buat mask dari polygon
    mask = np.zeros((canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, points, 255)
    
    # Inverse mask untuk memotong area background
    mask_inv = cv2.bitwise_not(mask)
    
    # Background adalah canvas asli tanpa area polygon
    bg = cv2.bitwise_and(canvas, canvas, mask=mask_inv)
    
    # Foreground adalah gambar efek yang hanya muncul di area polygon
    fg = cv2.bitwise_and(texture, texture, mask=mask)
    
    # Gabungkan
    result = cv2.add(bg, fg)
    
    # Tambahkan garis outline tipis dengan opacity
    overlay = result.copy()
    cv2.polylines(overlay, [points], isClosed=True, color=(255, 255, 255), thickness=1)
    
    # Blend
    cv2.addWeighted(overlay, outline_opacity, result, 1 - outline_opacity, 0, result)
    
    return result


# === PROGRAM UTAMA ===

def main():
    cap = cv2.VideoCapture(0)
    # Ubah angka 0 di atas menjadi 1 atau 2 jika Anda menggunakan kamera HP (DroidCam / Iriun)
    
    cv2.namedWindow('Finger Tracking - Spider-Man Box Effect', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Finger Tracking - Spider-Man Box Effect', 960, 720)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
            
        frame = cv2.flip(frame, 1) # Mirror
        h, w = frame.shape[:2]
        
        # Konversi warna untuk MediaPipe
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)
        
        # Hasil render akhir
        output_canvas = frame.copy()
        
        frame_front = effect_front(frame)
        frame_top = effect_top(frame)
        frame_bottom = effect_bottom(frame)
        frame_sides = effect_sides(frame)
        frame_back = effect_back(frame)
        
        if results.hand_landmarks and len(results.hand_landmarks) == 2:
            h1 = results.hand_landmarks[0]
            h2 = results.hand_landmarks[1]
            x1 = h1[0].x # Wrist X
            x2 = h2[0].x # Wrist X
            
            if x1 < x2:
                lh, rh = h1, h2
            else:
                lh, rh = h2, h1
            # Ambil 4 titik utama untuk membagi layar menjadi 3 segmen yang simetris dan proporsional
            # Thumb(4), Index(8), Ring(16), Pinky(20)
            tips = [4, 8, 16, 20]
            pts_l = [(int(lh[idx].x * w), int(lh[idx].y * h)) for idx in tips]
            pts_r = [(int(rh[idx].x * w), int(rh[idx].y * h)) for idx in tips]
            
            # --- Perhitungan Jaring Segmen Jari (Webbing) 3 Segmen ---
            # Quad 1: Jempol - Telunjuk (Area Kiri/Atas)
            quad1 = [pts_l[0], pts_l[1], pts_r[1], pts_r[0]]
            output_canvas = draw_quad(output_canvas, quad1, frame_front)
            
            # Quad 2: Telunjuk - Manis (Area Tengah, melewati jari tengah agar simetris)
            quad2 = [pts_l[1], pts_l[2], pts_r[2], pts_r[1]]
            output_canvas = draw_quad(output_canvas, quad2, frame_top)
            
            # Quad 3: Manis - Kelingking (Area Kanan/Bawah)
            quad3 = [pts_l[2], pts_l[3], pts_r[3], pts_r[2]]
            output_canvas = draw_quad(output_canvas, quad3, frame_bottom)

        cv2.imshow('Finger Tracking - Spider-Man Box Effect', output_canvas)
        
        key = cv2.waitKey(5) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
