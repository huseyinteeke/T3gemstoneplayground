# test_et.py — videoları baştan sona tanır: doğruluk, karışıklık matrisi; istenirse eski modelle karşılaştırma.
# Kullanım (bu klasörde):
#   python test_et.py benim_testim                       yeni model, PC'de float (onnx/ klasörü)
#   python test_et.py benim_testim --eski ../pilot       eski modeli (v1) de aynı videolarda çalıştırır
#   python3 test_et.py benim_testim --artifacts artifacts_16 --eski ../pilot --eski-artifacts ../pilot/artifacts_16
#       TI ortamında (Ubuntu/WSL, önce source ~/ti_ortam.sh): kartın C7x'i taklit edilir (TIDL emülasyonu),
#       yani kartta çıkacak doğruluğun tahmini.
# Klasör düzeni: <klasör>/<kelime>/<video> ya da yarışmanın biçimi <klasör>/goruntuler/<kelime>/<video>.
# Yeni model kartın zincirini taklit eder: YUV çözme (PyAV), VPAC ölçekleme taklidi, NV12 giriş, iskelet.
# Eski model v1 zinciriyle çalışır: OpenCV ile çözme, INTER_AREA, normalizasyon modelin dışında.
# Bu videolar eğitimde asla kullanılmaz.

import argparse
import json
import math
import os
import time

import numpy as np

import ortak
import tanima
from ortak import KELIMELER


def softmaks(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class EskiTanici:
    """v1 modeli: onnx/cnn.onnx (girdi: float RGB 3x224x224) ve onnx/zaman.onnx (girdi: [1,1280,16,1])."""

    def __init__(self, klasor, artifacts=None):
        art = (lambda ad: None) if artifacts is None else (lambda ad: os.path.join(artifacts, ad))
        self.cnn = tanima.oturum(os.path.join(klasor, "onnx", "cnn.onnx"), art("cnn"))
        self.zaman = tanima.oturum(os.path.join(klasor, "onnx", "zaman.onnx"), art("zaman"))
        yol = os.path.join(klasor, "siniflar.txt")
        siniflar = open(yol, encoding="utf-8").read().split() if os.path.exists(yol) else KELIMELER
        if siniflar != KELIMELER:
            raise SystemExit(f"eski modelin sınıf sırası farklı: {siniflar}")

    def video(self, yol):
        import eski                                   # OpenCV yalnızca eski model için gerekir
        kareler = eski.eski_kareler(yol)
        if not kareler:
            return None
        oz = np.concatenate([self.cnn.run(None, {"girdi": eski.eski_on_isle(k)[None]})[0] for k in kareler])
        x = ortak.pencere_al(oz, ortak.orta_baslangic(len(oz)))[None]
        return softmaks(self.zaman.run(None, {"girdi": x})[0][0])


def mcnemar(a, b):
    """Eşleştirilmiş iki doğru/yanlış dizisi için kesin McNemar testi (iki yönlü p)."""
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    p = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def karisiklik_yaz(gercek, tahmin):
    m = np.zeros((len(KELIMELER), len(KELIMELER)), int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    gen = max(len(s) for s in KELIMELER)
    print(" " * (gen + 2) + " ".join(s[:8].rjust(8) for s in KELIMELER))
    for i, s in enumerate(KELIMELER):
        if m[i].sum():
            print(s.rjust(gen) + "  " + " ".join(str(v).rjust(8) for v in m[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--onnx", default="onnx", help="yeni modelin ONNX klasörü")
    ap.add_argument("--artifacts", default=None, help="derleme klasörü (TIDL emülasyonu); yoksa float")
    ap.add_argument("--iskeletsiz", action="store_true", help="iskelet modelini çalıştırma (yalnız cnn girişli model)")
    ap.add_argument("--eski", default=None, help="v1 proje klasörü (onnx/cnn.onnx, onnx/zaman.onnx)")
    ap.add_argument("--eski-artifacts", default=None, help="v1 derleme klasörü (TIDL emülasyonu)")
    ap.add_argument("--json", default=None, help="ayrıntılı sonuçların yazılacağı dosya")
    ap.add_argument("--poz-onbellek", default=None, help="iskelet modeli çıktılarını sakla/kullan (emülasyon yavaş)")
    ap.add_argument("--poz-float", action="store_true", help="--artifacts ile: iskelet modelini float çalıştır")
    a = ap.parse_args()

    videolar = ortak.videolari_listele(a.klasor)
    if not videolar:
        raise SystemExit("video bulunamadı")
    yeni = tanima.Tanici(a.onnx, a.artifacts, iskelet=not a.iskeletsiz, poz_onbellek=a.poz_onbellek,
                         poz_float=a.poz_float)
    eski = EskiTanici(a.eski, a.eski_artifacts) if a.eski else None
    tur = f"kart taklidi ({a.artifacts})" if a.artifacts else "float"
    print(f"{len(videolar)} video; yeni model: {tur}" + (f"; eski model: {a.eski_artifacts or 'float'}" if eski else ""))

    kayit = []
    t0 = time.time()
    for kelime, yol in videolar:
        g = KELIMELER.index(kelime)
        p = tanima.video_tani(yeni, yol)
        satir = {"video": f"{kelime}/{yol.name}", "gercek": g, "yeni": int(p.argmax()), "yeni_olasilik": p.round(4).tolist()}
        metin = f"{'✓' if satir['yeni'] == g else '✗'} {kelime}/{yol.name}: {KELIMELER[satir['yeni']]} ({p.max():.2f})"
        if eski:
            q = eski.video(yol)
            satir.update(eski=int(q.argmax()), eski_olasilik=q.round(4).tolist())
            metin += f"   eski: {'✓' if satir['eski'] == g else '✗'} {KELIMELER[satir['eski']]} ({q.max():.2f})"
        print(metin, flush=True)
        kayit.append(satir)
        if len(kayit) % 10 == 0:
            yeni.onbellek_kaydet()
    yeni.onbellek_kaydet()

    g = np.array([k["gercek"] for k in kayit])
    y = np.array([k["yeni"] for k in kayit])
    print(f"\n{len(kayit)} video, {time.time() - t0:.0f} s")
    print(f"Yeni model doğruluğu: {(y == g).sum()}/{len(g)} = {(y == g).mean():.3f}")
    karisiklik_yaz(g, y)
    ozet = {"video_sayisi": len(g), "yeni_dogruluk": float((y == g).mean()), "yeni_tur": tur}
    if eski:
        e = np.array([k["eski"] for k in kayit])
        p, n01, n10 = mcnemar(e == g, y == g)
        print(f"\nEski model doğruluğu: {(e == g).sum()}/{len(g)} = {(e == g).mean():.3f}")
        karisiklik_yaz(g, e)
        print(f"\nEski -> yeni: {(e == g).mean():.3f} -> {(y == g).mean():.3f}; yalnız eskinin bildiği {n01}, "
              f"yalnız yeninin bildiği {n10} video; McNemar kesin testi p = {p:.3f}"
              + ("  (anlamlı, p < 0,05)" if p < 0.05 else "  (bu kadar videoyla anlamlı değil)"))
        ozet.update(eski_dogruluk=float((e == g).mean()), yalniz_eski=n01, yalniz_yeni=n10, mcnemar_p=p)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"ozet": ozet, "videolar": kayit}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
