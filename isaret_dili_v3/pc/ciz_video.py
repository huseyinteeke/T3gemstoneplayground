# ciz_video.py — kart testinin sonuçlarını test videolarının üzerine çizer (MacBook'ta ya da PC'de çalışır).
# Her kareye: iskelet, el kutuları ve el noktaları (kartın bulduğu), kartın o karedeki işleme süresi ve FPS'i,
# zaman modelinin o anki ilk 3 tahmini (son 2 sn'lik pencere); videonun sonunda kartın kararı (doğru/yanlış).
#
# 1) Kartta (her kelimeden 1 video, yarım dakika kadar):
#      sudo python3 kart/kart_tani.py ~/kart_testi/etiketli --orneklem 1 --kareler cikti/kareler.json
# 2) Bilgisayarda:  scp gemstone@KART_IP:~/t3gemstoneplayground/isaret_dili_v3/cikti/kareler.json ~/
#      python3 pc/ciz_video.py ~/kareler.json ~/Downloads/kart_testi/etiketli ~/kart_videolari
#    Çıktı: her video için <kelime>_<video>.mp4 ve hepsi arka arkaya hepsi.mp4.
# Gerekenler: izle.py aynı klasörde, opencv-python ve numpy (izle.py'nin ortamı yeter).
#
# Çizim kartın işlediği karelerin üzerinedir (videodan saniyede 15 kare, kartla aynı seçim); çıktı da 15 FPS'tir,
# yani video gerçek hızında oynar. Gösterilen FPS kartın ölçtüğü süredir (ölçekleme + iskelet + eller), çizim
# kartta yapılmadığı için ölçüme karışmaz.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from izle import ad, ciz, yazilar  # noqa: E402

BEKLE_S = 1.5        # video sonunda kararın ekranda kaldığı süre


class Yazici:
    """mp4 yazar: ffmpeg varsa H.264 (her oynatıcıda açılır), yoksa OpenCV (avc1, olmazsa mp4v)."""

    def __init__(self, yol, boyut, fps):
        self.ffmpeg = None
        if shutil.which("ffmpeg"):
            self.ffmpeg = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                 f"{boyut[0]}x{boyut[1]}", "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast",
                 "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(yol)], stdin=subprocess.PIPE)
            return
        for kod in ("avc1", "mp4v"):
            self.cv = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*kod), fps, boyut)
            if self.cv.isOpened():
                return
        raise SystemExit(f"{yol} yazılamadı: ffmpeg kurun (brew install ffmpeg)")

    def write(self, g):
        if self.ffmpeg:
            self.ffmpeg.stdin.write(np.ascontiguousarray(g).tobytes())
        else:
            self.cv.write(g)

    def release(self):
        if self.ffmpeg:
            self.ffmpeg.stdin.close()
            self.ffmpeg.wait()
        else:
            self.cv.release()


def videoyu_oku(yol):
    kap = cv2.VideoCapture(str(yol))
    fps = kap.get(cv2.CAP_PROP_FPS) or 30.0
    kareler = []
    while True:
        tamam, kare = kap.read()
        if not tamam:
            break
        kareler.append(kare)
    kap.release()
    return kareler, fps


def yaz(g, metin, xy, olcek, renk, kalin, arka=(0, 0, 0), sag=False):
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(metin, yazi, olcek, kalin)
    x, y = xy
    if sag:
        x -= tw
    p = max(4, int(th * 0.35))
    cv2.rectangle(g, (x - p, y - th - p), (x + tw + p, y + p), arka, -1)
    cv2.putText(g, metin, (x, y), yazi, olcek, renk, kalin, cv2.LINE_AA)
    return tw, th


def sonuc_bandi(g, v):
    H, W = g.shape[:2]
    o = W / 1280.0
    dogru = not v["gercek"] or v["tahmin"] == v["gercek"]
    renk = (80, 255, 80) if dogru else (80, 80, 255)
    metin = f"KARAR: {ad(v['tahmin'])} {v['olasilik']:.2f}"
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(metin, yazi, 1.6 * o, max(2, int(4 * o)))
    y = H - int(70 * o)
    yaz(g, metin, ((W - tw) // 2, y), 1.6 * o, renk, max(2, int(4 * o)))
    if v["gercek"]:
        alt = "DOGRU" if dogru else f"YANLIS (dogrusu: {ad(v['gercek'])})"
        (tw2, _), _ = cv2.getTextSize(alt, yazi, 0.9 * o, max(1, int(2 * o)))
        yaz(g, alt, ((W - tw2) // 2, H - int(18 * o)), 0.9 * o, renk, max(1, int(2 * o)))


def videoyu_ciz(v, kaynak, genislik, islenen_fps, kim="kart"):
    """Bir videonun çizimli kareleri (üreteç)."""
    kareler, fps = videoyu_oku(kaynak)
    if not kareler:
        print(f"{kaynak}: okunamadı, atlandı")
        return
    h0, w0 = kareler[0].shape[:2]
    if (w0, h0) != (v["w"], v["h"]):
        print(f"  not: video {w0}x{h0}, kartın gördüğü {v['w']}x{v['h']} (döndürülmüş video?); çizim ölçeklenir")
    yukseklik = int(round(h0 * genislik / w0 / 2)) * 2
    n = len(v["kareler"])
    p, ms_gecmis = None, []
    for k, kk in enumerate(v["kareler"]):
        i = min(round(k / islenen_fps * fps), len(kareler) - 1)   # kartla aynı seçim (ortak.secilecek_kareler)
        g = cv2.resize(kareler[i], (genislik, yukseklik), interpolation=cv2.INTER_CUBIC)
        # koordinatlar kartın gördüğü boyutta (v["w"]); ciz genislik / w ile ölçekler
        r = {"w": v["w"], "iskelet": kk["iskelet"], "eller": kk["eller"]}
        g = ciz(g, r, False)
        p = kk["p"] or p
        ms_gecmis.append(kk["ms"])
        ort = float(np.mean(ms_gecmis[-15:]))
        durum = f"{kim}: {kk['ms']:.0f} ms/kare | son 1 sn {1000 / ort:.1f} FPS"
        g = yazilar(g, {"p": p}, 0, 0, durum)
        o = genislik / 1280.0
        yaz(g, f"video: {v['video']}", (genislik - int(12 * o), int(34 * o)), 0.65 * o, (230, 230, 230),
            max(1, int(2 * o)), sag=True)
        yaz(g, f"kare {k + 1}/{n}  (15 FPS)", (genislik - int(12 * o), int(70 * o)), 0.6 * o, (200, 200, 200),
            max(1, int(2 * o)), sag=True)
        if k == n - 1:
            sonuc_bandi(g, v)
            for _ in range(int(BEKLE_S * islenen_fps)):
                yield g
        yield g


def main():
    ap = argparse.ArgumentParser(description="kart_tani.py --kareler çıktısını videoların üzerine çizer")
    ap.add_argument("kareler", help="kart_tani.py --kareler ile yazılan JSON")
    ap.add_argument("videolar", help="kartta kullanılan test klasörünün bu bilgisayardaki kopyası")
    ap.add_argument("cikti", help="çizimli videoların yazılacağı klasör")
    ap.add_argument("--genislik", type=int, default=960, help="çıktı genişliği (piksel)")
    ap.add_argument("--hepsi-yok", action="store_true", help="hepsi.mp4 yazılmasın")
    a = ap.parse_args()

    veri = json.loads(Path(a.kareler).read_text())
    islenen_fps = veri.get("islenen_fps", 15)
    kok = Path(a.videolar)
    if (kok / "goruntuler").is_dir():
        kok = kok / "goruntuler"
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    def yazici(yol, boyut):
        return Yazici(yol, boyut, islenen_fps)

    hepsi, hepsi_boyut = None, None
    ms_tum, dogru = [], []
    for v in veri["videolar"]:
        kaynak = kok / v["video"]
        if not kaynak.exists():
            print(f"{kaynak} yok, atlandı (klasör kartta kullanılanla aynı mı?)")
            continue
        ad_ = v["video"].replace("/", "_").rsplit(".", 1)[0] + ".mp4"
        tek = None
        for g in videoyu_ciz(v, kaynak, a.genislik, islenen_fps,
                                 "kart" if veri.get("c7x", True) else "A53/PC (float)"):
            if tek is None:
                tek = yazici(cikti / ad_, (g.shape[1], g.shape[0]))
                if hepsi is None and not a.hepsi_yok:
                    hepsi_boyut = (g.shape[1], g.shape[0])
                    hepsi = yazici(cikti / "hepsi.mp4", hepsi_boyut)
            tek.write(g)
            if hepsi is not None:
                if (g.shape[1], g.shape[0]) != hepsi_boyut:     # farklı boyutlu video: siyah kenarla sığdır
                    t = np.zeros((hepsi_boyut[1], hepsi_boyut[0], 3), np.uint8)
                    s = min(hepsi_boyut[0] / g.shape[1], hepsi_boyut[1] / g.shape[0])
                    k = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)))
                    y0, x0 = (t.shape[0] - k.shape[0]) // 2, (t.shape[1] - k.shape[1]) // 2
                    t[y0:y0 + k.shape[0], x0:x0 + k.shape[1]] = k
                    g = t
                hepsi.write(g)
        if tek is not None:
            tek.release()
            ms = [kk["ms"] for kk in v["kareler"]]
            ms_tum += ms
            if v["gercek"]:
                dogru.append(v["tahmin"] == v["gercek"])
            isaret = "" if not v["gercek"] else ("✓ " if dogru[-1] else "✗ ")
            print(f"{isaret}{cikti / ad_}: {v['tahmin']} {v['olasilik']:.2f}, kart {np.mean(ms):.0f} ms/kare")
    if hepsi is not None:
        hepsi.release()
        print(f"\nHepsi bir arada: {cikti / 'hepsi.mp4'}")
    if ms_tum:
        print(f"Kart: ortalama {np.mean(ms_tum):.1f} ms/kare (ölçekleme + modeller, {1000 / np.mean(ms_tum):.1f} FPS)"
              + (f"; doğruluk {sum(dogru)}/{len(dogru)}" if dogru else ""))


if __name__ == "__main__":
    main()
