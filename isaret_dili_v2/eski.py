# eski.py — v1'in (pilot) ön işlemesi ve CNN'i. Yalnızca karşılaştırma için: eski modeli aynı kliplerde
# ölçmek ve "yalnızca veri artışı" deneyini yapmak. Yeni modelde kullanılmaz.
# v1: OpenCV ile BGR'ye çözülmüş kare -> ortadan kare kırpma -> INTER_AREA ile 224 -> RGB -> /255 ->
#     ImageNet normalizasyonu (A53'te) -> float 3x224x224 -> CNN.

import cv2
import numpy as np

from ortak import ESKI_FPS, GORUNTU, ORTALAMA, SAPMA


def eski_kareler(yol):
    """v1 kare seçimi: OpenCV ile çöz, 7,5 FPS (ESKI_FPS) seç (BGR)."""
    cap = cv2.VideoCapture(str(yol))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hepsi = []
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        hepsi.append(kare)
    cap.release()
    if not hepsi:
        return []
    adet = max(1, int(len(hepsi) / fps * ESKI_FPS))
    return [hepsi[min(round(k / ESKI_FPS * fps), len(hepsi) - 1)] for k in range(adet)]


def eski_on_isle(kare_bgr, kutu=None):
    """v1 ön işleme. kutu=None: ortadan kare (v1 ile aynı); kutu=(x0, y0, w, h): o bölge."""
    y, x = kare_bgr.shape[:2]
    if kutu is None:
        k = min(x, y)
        kutu = ((x - k) // 2, (y - k) // 2, k, k)
    x0, y0, w, h = kutu
    kare = kare_bgr[y0:y0 + h, x0:x0 + w]
    kare = cv2.resize(kare, (GORUNTU, GORUNTU), interpolation=cv2.INTER_AREA)
    kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((kare - ORTALAMA) / SAPMA).transpose(2, 0, 1)
