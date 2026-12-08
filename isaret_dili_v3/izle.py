# izle.py — MacBook'ta (ya da başka bir bilgisayarda) canlı izleme: kamerayı açar, görüntüyü karta gönderir,
# kartın sonuçlarını kendi görüntüsünün üzerine çizer: iskelet noktaları, el kırpma kutuları, el noktaları,
# o anki tahmin (ilk 3 sınıf) ve tanınan son kelime.
#
# Kurulum (bir kez):  brew install ffmpeg   ve   pip3 install opencv-python numpy
# Önce kartta:        sudo python3 canli.py "tcp://0.0.0.0:5000?listen=1"
# Sonra burada:       python3 izle.py KART_IP            (ör. python3 izle.py 192.168.1.245)
#
# Görüntü, sonucu karttan gelen kareyle eşlenir (kare numarasıyla): çizimler tam o karenin üzerindedir, görüntü
# yalnızca gecikme kadar (ağ + işleme, ekranda yazar) geriden gelir. Çıkış: pencerede q ya da Esc. a: ayna aç/kapa.
# Seçenekler: --kamera 1 (başka kamera), --boyut 640x480 (kart yetişemezse), --kaydet izleme.mp4 (çizimli kayıt),
#             --video dosya.mp4 (kamera yerine video).

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

GOSTER = {"tesekkur": "TESEKKUR", "hayir": "HAYIR", "yardim": "YARDIM", "ozur_dilemek": "OZUR DILEMEK",
          "hoscakal": "HOSCA KAL", "arkadas": "ARKADAS", "icmek": "ICMEK", "nasil": "NASIL",
          "isaret_yok": "isaret yok"}
ISKELET_KENAR = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]
EL_KENAR = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
RENK_ISKELET, RENK_EL = (80, 220, 255), [(255, 160, 60), (90, 230, 90)]   # BGR: sarı; sol el mavi, sağ el yeşil


def ad(s):
    return GOSTER.get(s, s.upper()) if s else ""


class Sonuclar:
    """Karttan (port 5001) gelen sonuçlar: kare numarası -> sonuç. Bağlantı koparsa yeniden dener."""

    def __init__(self, kart, port):
        self.kart, self.port = kart, port
        self.sonuclar = OrderedDict()
        self.son_no = None
        self.bagli = False
        self.kilit = threading.Lock()
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        while True:
            try:
                s = socket.create_connection((self.kart, self.port), timeout=3)
                s.settimeout(None)
                self.bagli = True
                tampon = b""
                while True:
                    veri = s.recv(65536)
                    if not veri:
                        break
                    tampon += veri
                    *satirlar, tampon = tampon.split(b"\n")
                    for satir in satirlar:
                        r = json.loads(satir)
                        r["varis"] = time.monotonic()
                        with self.kilit:
                            self.sonuclar[r["i"]] = r
                            self.son_no = r["i"]
                            while len(self.sonuclar) > 300:
                                self.sonuclar.popitem(last=False)
            except (OSError, ValueError):
                pass
            self.bagli = False
            time.sleep(0.5)

    def son(self):
        with self.kilit:
            return None if self.son_no is None else self.sonuclar[self.son_no]


def ciz(goruntu, r, ayna):
    """Sonucu (orijinal piksellerde) görüntüye çizer; ayna: çizimden sonra yatay çevrilir, yazılar ondan sonra."""
    g = goruntu.copy()
    H, W = g.shape[:2]
    olc = W / r["w"] if r.get("w") else 1.0
    kalin = max(2, W // 400)
    if r.get("iskelet"):
        k = np.array(r["iskelet"], np.float32)
        for a, b in ISKELET_KENAR:
            if k[a, 2] >= 0.3 and k[b, 2] >= 0.3:
                cv2.line(g, tuple(int(v) for v in k[a, :2] * olc), tuple(int(v) for v in k[b, :2] * olc),
                         RENK_ISKELET, kalin, cv2.LINE_AA)
        for x, y, guven in k:
            if guven >= 0.3:
                cv2.circle(g, (int(x * olc), int(y * olc)), kalin + 2, RENK_ISKELET, -1, cv2.LINE_AA)
    for i, e in enumerate(r.get("eller") or []):
        if not e:
            continue
        cx, cy, kenar = (v * olc for v in e["k"])
        renk = RENK_EL[i]
        cv2.rectangle(g, (int(cx - kenar / 2), int(cy - kenar / 2)), (int(cx + kenar / 2), int(cy + kenar / 2)),
                      renk, kalin if e.get("n") else 1, cv2.LINE_AA)
        if e.get("n"):
            n = np.array(e["n"], np.float32) * olc
            for a, b in EL_KENAR:
                cv2.line(g, (int(n[a, 0]), int(n[a, 1])), (int(n[b, 0]), int(n[b, 1])), renk, kalin, cv2.LINE_AA)
            for x, y in n:
                cv2.circle(g, (int(x), int(y)), kalin + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return cv2.flip(g, 1) if ayna else g


def yazilar(g, r, gecikme_ms, kart_fps, durum):
    H, W = g.shape[:2]
    o = W / 1280.0
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(g, (0, 0), (int(430 * o), int(175 * o)), (0, 0, 0), -1)
    if r and r.get("p"):
        for j, (sinif, p) in enumerate(r["p"]):
            y = int((40 + 42 * j) * o)
            renk = (120, 120, 120) if sinif == "isaret_yok" else (255, 255, 255)
            cv2.rectangle(g, (int(10 * o), y - int(26 * o)), (int(10 * o + 200 * o * p), y + int(8 * o)),
                          (70, 70, 70) if sinif == "isaret_yok" else (40, 120, 40), -1)
            cv2.putText(g, f"{ad(sinif)}  {p:.2f}", (int(16 * o), y), yazi, 0.9 * o, renk, max(1, int(2 * o)),
                        cv2.LINE_AA)
    cv2.putText(g, durum, (int(16 * o), int(160 * o)), yazi, 0.6 * o, (200, 200, 200), 1, cv2.LINE_AA)
    if r and r.get("kelime"):
        metin = ad(r["kelime"])
        (tw, th), _ = cv2.getTextSize(metin, yazi, 2.2 * o, max(2, int(5 * o)))
        x, y = (W - tw) // 2, H - int(40 * o)
        cv2.rectangle(g, (x - int(20 * o), y - th - int(20 * o)), (x + tw + int(20 * o), y + int(20 * o)),
                      (0, 0, 0), -1)
        cv2.putText(g, metin, (x, y), yazi, 2.2 * o, (80, 255, 80), max(2, int(5 * o)), cv2.LINE_AA)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kart", help="kartın IP adresi (kartta: hostname -I)")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--boyut", default="1280x720", help="kamera çözünürlüğü; kart yetişemezse 640x480")
    ap.add_argument("--video", default=None, help="kamera yerine video dosyası (gerçek hızında oynatılır)")
    ap.add_argument("--port", type=int, default=5000, help="kartta canli.py'nin dinlediği port")
    ap.add_argument("--sonuc-portu", type=int, default=5001)
    ap.add_argument("--kaydet", default=None, help="çizimli görüntüyü bu .mp4'e de yaz")
    ap.add_argument("--ayna", type=int, default=1, help="1: ayna gibi göster (yalnız ekranda; karta çevrilmeden gider)")
    ap.add_argument("--pencere-yok", action="store_true", help="pencere açma (yalnız --kaydet; deneme için)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()

    if a.video:
        kamera = cv2.VideoCapture(a.video)
        video_fps = kamera.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        kamera = cv2.VideoCapture(a.kamera, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" \
            else cv2.VideoCapture(a.kamera)
        w, h = (int(v) for v in a.boyut.lower().split("x"))
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        kamera.set(cv2.CAP_PROP_FPS, 30)
        video_fps = None
    tamam, kare = kamera.read()
    if not tamam:
        raise SystemExit("Kamera açılamadı. macOS: Sistem Ayarları > Gizlilik ve Güvenlik > Kamera'da Terminal'e "
                         "izin verin; başka bir program kamerayı kullanıyorsa kapatın.")
    H, W = kare.shape[:2]
    print(f"Kamera {W}x{H}. Karta gönderiliyor: tcp://{a.kart}:{a.port}", flush=True)
    # Kareler ham olarak ffmpeg'e verilir; her kareye sırası kadar zaman damgası (1/30 s) verilir. Kart, kare
    # numarasını bu damgadan bulur ve sonucu numarayla gönderir.
    ffmpeg = subprocess.Popen(
        [a.ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate",
         "30", "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
         "-g", "15", "-b:v", "3M", "-f", "mpegts", f"tcp://{a.kart}:{a.port}"], stdin=subprocess.PIPE)
    sonuclar = Sonuclar(a.kart, a.sonuc_portu)
    kayit = None
    gonderilen = OrderedDict()          # kare numarası -> (görüntü, gönderilme anı)
    ayna = bool(a.ayna)
    no, t_bas, gosterilen = 0, time.monotonic(), None
    varislar = []
    try:
        while True:
            if no > 0:
                tamam, kare = kamera.read()
                if not tamam:
                    break
            if video_fps:                                   # video: gerçek hızında
                bekle = t_bas + no / video_fps - time.monotonic()
                if bekle > 0:
                    time.sleep(bekle)
            try:
                ffmpeg.stdin.write(kare.tobytes())
            except (BrokenPipeError, OSError):
                raise SystemExit("\nKarta bağlantı yok: kartta canli.py çalışıyor ve 'Akış bekleniyor' yazıyor mu? "
                                 "IP doğru mu?")
            gonderilen[no] = (kare, time.monotonic())
            while len(gonderilen) > 150:
                gonderilen.popitem(last=False)
            no += 1

            r = sonuclar.son()
            if r is not None and r["i"] in gonderilen and (gosterilen is None or r["i"] != gosterilen[0]):
                goruntu, t_gonder = gonderilen[r["i"]]
                gecikme = (r["varis"] - t_gonder) * 1000
                varislar.append(r["varis"])
                varislar = [v for v in varislar if r["varis"] - v < 2.0]
                kart_fps = (len(varislar) - 1) / max(1e-6, varislar[-1] - varislar[0]) if len(varislar) > 1 else 0
                durum = f"gecikme {gecikme:.0f} ms | kartta islenen {kart_fps:.1f} FPS"
                gosterilen = (r["i"], yazilar(ciz(goruntu, r, ayna), r, gecikme, kart_fps, durum))
            elif gosterilen is None or not sonuclar.bagli and time.monotonic() - t_bas > 3:
                g = cv2.flip(kare, 1) if ayna else kare.copy()
                durum = "sonuc bekleniyor (kart: canli.py, port 5001)" if not sonuclar.bagli else "bekleniyor"
                gosterilen = (None, yazilar(g, None, 0, 0, durum))
            if kayit is None and a.kaydet:
                kayit = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            if kayit is not None:
                kayit.write(gosterilen[1])
            if not a.pencere_yok:
                cv2.imshow("Isaret dili - kart sonucu (q: cikis, a: ayna)", gosterilen[1])
                tus = cv2.waitKey(1) & 0xFF
                if tus in (ord("q"), 27):
                    break
                if tus == ord("a"):
                    ayna = not ayna
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ffmpeg.stdin.close()
        except OSError:
            pass
        ffmpeg.wait(timeout=5)
        if kayit is not None:
            kayit.release()
        kamera.release()
        if not a.pencere_yok:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
