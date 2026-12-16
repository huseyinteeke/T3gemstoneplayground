# canli_pc.py — kart olmadan, bilgisayarın kamerasıyla canlı tanıma (macOS, Linux, Windows). Kartın zincirinin
# aynısı: 15 FPS kare seçimi, uzun kenar 512, 640x640 gri tuval, NV12 giriş, iskelet + el + zaman modeli (ONNX,
# float), aynı karar kuralı (--esik, --el-esik, --yumusat, --yok-kayma; canli_tani.py'nin varsayılanları).
# Kartla farkı: modeller float (kartta 8/16 bit) ve kamera farklı (kartta IMX500 + ISP). FPS karttakini göstermez.
#
# Kurulum (bir kez):   python3 -m pip install onnxruntime opencv-python numpy
# Çalıştırma (isaret_dili_v3 klasöründe):   python3 pc/canli_pc.py            [--iskelet-her 1] [--kamera 1]
# Çıkış: pencerede q ya da Esc.
#
# Bilgisayar 15 kareyi yetiştiremezse kareler atılmaz, sıraya girer (zaman modeli kartta olduğu gibi 15 FPS'lik
# diziyi görsün diye); ekranda "gecikme" büyür. Gecikme 2 s'yi geçerse sıra boşaltılır ve uyarı yazılır: o
# zaman doğruluk karttakini temsil etmez (--iskelet-her 2 bilgisayarı da hızlandırır).

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
import argparse
import os
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

import ortak
import tanima
from ortak import ISARET_YOK, KELIMELER, N

KOK = _Path(__file__).resolve().parents[1]


def girdi(bgr):
    """Kameranın karesi -> kartın girdisi (canli_tani.py'nin kamera dışı kaynak yolu): uzun kenar 512 (INTER_AREA),
    BT.601 sınırlı aralık I420, 640x640 gri tuval. Dönüş: Y, UV, ölçek."""
    gh, gw = bgr.shape[:2]
    pw, ph = ortak.poz_boyutu(gw, gh)
    kucuk = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    i420 = cv2.cvtColor(kucuk, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y = i420[:pw * ph].reshape(ph, pw)
    u = i420[pw * ph:pw * ph * 5 // 4].reshape(ph // 2, pw // 2)
    v = i420[pw * ph * 5 // 4:].reshape(ph // 2, pw // 2)
    Y, UV = ortak.poz_tuvali(y, np.stack([u, v], axis=-1))
    return Y, UV, pw / gw


def kamera_dongusu(kap, sira, dur, son_kare, video_fps=None):
    """Kameradan okur; 15 FPS'lik zaman çizelgesine düşen kareleri sıraya koyar (kartın kare seçimi gibi).
    video_fps: kaynak video dosyasıysa gerçek hızında okunur."""
    aralik = 1.0 / ortak.HEDEF_FPS
    sonraki = t0 = time.perf_counter()
    j = 0
    while not dur.is_set():
        ok, bgr = kap.read()
        if not ok:
            if video_fps:
                dur.set()
                break
            time.sleep(0.01)
            continue
        if video_fps:
            j += 1
            time.sleep(max(0.0, t0 + j / video_fps - time.perf_counter()))
        simdi = time.perf_counter()
        son_kare[0] = bgr
        if simdi < sonraki - 0.5 * aralik:
            continue
        sonraki = max(sonraki + aralik, simdi - 0.5 * aralik)
        sira.put((simdi, bgr))


def yaz(img, metin, xy, olcek=0.7, renk=(255, 255, 255), kalin=2):
    cv2.putText(img, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), kalin + 3, cv2.LINE_AA)
    cv2.putText(img, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--video", default=None, help="kamera yerine video dosyası (gerçek hızında oynatılır)")
    ap.add_argument("--onnx", default=str(KOK / "onnx"))
    ap.add_argument("--iskelet-her", type=int, default=2, help="iskelet modeli K karede bir (kartın varsayılanı 2)")
    ap.add_argument("--el-bulucu", default="iskelet_takip_avuc", choices=tanima.EL_BULUCULAR)
    ap.add_argument("--esik", type=float, default=0.6)
    ap.add_argument("--el-esik", type=float, default=0.25)
    ap.add_argument("--yumusat", type=int, default=3)
    ap.add_argument("--karar-her", type=int, default=2)
    ap.add_argument("--yok-kayma", type=float, default=1.0)
    a = ap.parse_args()

    tanici = tanima.Tanici(a.onnx, None, yok_kayma=a.yok_kayma, el_bulucu=a.el_bulucu, iskelet_her=a.iskelet_her)
    if a.video:
        kap = cv2.VideoCapture(a.video)
    else:
        kap = cv2.VideoCapture(a.kamera, cv2.CAP_AVFOUNDATION) if sys_mac() else cv2.VideoCapture(a.kamera)
        kap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        kap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not kap.isOpened():
        raise SystemExit("Kamera açılmadı (macOS: Ayarlar > Gizlilik ve Güvenlik > Kamera'dan Terminal'e izin ver).")
    sira, dur, son_kare = queue.Queue(), threading.Event(), [None]
    video_fps = kap.get(cv2.CAP_PROP_FPS) if a.video else None
    if a.video and not 1 <= video_fps <= 120:     # bozuk zaman bilgisi
        video_fps = 30.0
    threading.Thread(target=kamera_dongusu, args=(kap, sira, dur, son_kare, video_fps), daemon=True).start()

    gecmis = deque(maxlen=max(1, round(a.yumusat / a.karar_her)))
    karar, onceki_karar, p, el_orani, islenen = None, None, None, 0.0, 0
    zamanlar, gecikme, uyari = deque(maxlen=30), 0.0, 0.0
    pencere = "canli_pc (q: cik)"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    print(f"model: {a.onnx}/zaman.onnx; iskelet {a.iskelet_her} karede bir; el bulucu {a.el_bulucu}", flush=True)
    try:
        while True:
            try:
                t_kare, bgr = sira.get(timeout=1.0)
            except queue.Empty:
                if dur.is_set():                # video bitti
                    break
                continue
            gecikme = time.perf_counter() - t_kare
            if gecikme > 2.0:                   # bilgisayar yetişemiyor: sırayı boşalt, baştan başla
                while not sira.empty():
                    sira.get_nowait()
                tanici.sifirla()
                gecmis.clear()
                uyari = time.perf_counter()
                print("UYARI: bilgisayar 15 FPS'i yetiştiremiyor, sıra boşaltıldı (doğruluk karttakini temsil etmez)",
                      flush=True)
                continue
            Y, UV, olcek = girdi(bgr)
            tanici.kare(Y, UV, olcek)
            if len(tanici.iskeletler) > 300:    # liste sınırsız büyümesin (canli_tani.kirp gibi)
                del tanici.iskeletler[:-300]
                del tanici.el_ozellikleri[:-300]
                del tanici.sureler[:-300]
            if len(tanici.el_ozellikleri) >= N and islenen % a.karar_her == 0:
                gecmis.append(tanici.son_pencere())
                p = np.mean(gecmis, axis=0)
                el = np.stack(tanici.el_ozellikleri[-N:])
                el_orani = float(((el[:, ortak.EL_OZ - 1] > 0) | (el[:, -1] > 0)).mean())
                karar = KELIMELER[int(p.argmax())] if p.max() >= a.esik and el_orani >= a.el_esik else None
                if karar == ISARET_YOK:
                    karar = None
            islenen += 1
            zamanlar.append(time.perf_counter())
            if karar != onceki_karar:
                if karar:
                    print(f"[{time.strftime('%H:%M:%S')}] {karar.upper()} ({p.max():.2f})", flush=True)
                onceki_karar = karar

            # ekran: aynalı görüntü, iskelet ve el noktaları, ilk 3 sınıf, karar
            g = bgr.copy()
            isk, eller = tanima.cizim_verisi(tanici.son_iskelet, tanici.son_eller)
            for x, y, gv in (isk or []):
                if gv >= 0.3:
                    cv2.circle(g, (int(x), int(y)), 5, (0, 200, 255), -1)
            el_say = 0
            for el in eller:
                if el and el.get("n"):
                    el_say += 1
                    for x, y in el["n"]:
                        cv2.circle(g, (int(x), int(y)), 3, (0, 255, 0), -1)
            g = cv2.flip(g, 1)
            fps = (len(zamanlar) - 1) / max(1e-6, zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
            yaz(g, f"islenen {fps:.1f} FPS (bilgisayar)  gecikme {gecikme * 1000:.0f} ms  el: {el_say}  "
                   f"pencerede el %{el_orani * 100:.0f}", (15, 30), 0.6)
            if p is not None:
                for j, i in enumerate(np.argsort(-p)[:3]):
                    yaz(g, f"{KELIMELER[i]} {p[i]:.2f}", (15, 65 + 28 * j), 0.7)
            yaz(g, (karar or "-").upper(), (15, g.shape[0] - 30), 2.0, (0, 255, 255) if karar else (180, 180, 180), 4)
            if time.perf_counter() - uyari < 5:
                yaz(g, "BILGISAYAR YETISEMIYOR: sira bosaltildi", (15, 170), 0.8, (0, 0, 255))
            cv2.imshow(pencere, g)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        dur.set()
        kap.release()
        cv2.destroyAllWindows()
        os._exit(0)     # Tanici'nin iş parçacığı havuzlarını beklemeden çık


def sys_mac():
    return _sys.platform == "darwin"


if __name__ == "__main__":
    main()
