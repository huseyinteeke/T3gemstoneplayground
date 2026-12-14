# test_et.py — videoları baştan sona tanır (kartın zinciri, PC'de): doğruluk, karışıklık matrisi, "işaret yok" ölçüleri.
# Kullanım (bu klasörde):
#   python egitim/test_et.py benim_testlerim                    PC'de float (onnx/ klasörü)
#   python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl
#       TI ortamında (Ubuntu/WSL, önce source ~/ti_ortam.sh): kartın C7x'i taklit edilir (TIDL emülasyonu),
#       yani kartta çıkacak doğruluğun tahmini. Emülasyon yavaştır; --onbellek model çıktılarını saklar.
# Klasör düzeni: <klasör>/<kelime>/<video> ya da yarışmanın biçimi <klasör>/goruntuler/<kelime>/<video>.
# İşaret yapılmayan videolar (bekleme, el sallamadan durma, başka hareketler) isaret_yok/ klasörüne konur.
# Zincir kartınkiyle aynıdır: YUV çözme (PyAV), 15 FPS kare seçimi, VPAC ölçekleme taklidi, NV12 giriş, iskelet,
# model içi el kırpması (90°'lik adımlar), zaman modeli. Bu videolar eğitimde asla kullanılmaz.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import json
import time

import numpy as np

import ortak
import tanima
from ortak import ISARET_YOK, KELIMELER

YOK = KELIMELER.index(ISARET_YOK)


def karisiklik_yaz(gercek, tahmin):
    """Satır: gerçek, sütun: tahmin. Yalnız videosu olan satırlar ve tahmin edilen sütunlar yazılır."""
    m = np.zeros((len(KELIMELER), len(KELIMELER)), int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    sutun = [j for j in range(len(KELIMELER)) if m[:, j].sum() or m[j].sum()]
    gen = max(len(KELIMELER[i]) for i in sutun)
    print(" " * (gen + 2) + " ".join(KELIMELER[j][:6].rjust(6) for j in sutun))
    for i in sutun:
        if m[i].sum():
            print(KELIMELER[i].rjust(gen) + "  " + " ".join((str(m[i, j]) if m[i, j] else ".").rjust(6) for j in sutun))


def ozet_cikar(g, t):
    """Doğruluk ve "işaret yok" ölçüleri (g, t: gerçek ve tahmin sınıf numaraları)."""
    kel, yok = g != YOK, g == YOK
    ozet = {"video_sayisi": int(len(g)), "dogruluk": float((g == t).mean())}
    if kel.any():
        ozet["kelime_dogrulugu"] = float((g[kel] == t[kel]).mean())
        ozet["kelime_videosunda_isaret_yok_dedi"] = float((t[kel] == YOK).mean())     # kaçırılan işaret
    if yok.any():
        ozet["isaret_yok_videosunda_kelime_dedi"] = float((t[yok] != YOK).mean())      # yanlış alarm
    return ozet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--onnx", default="onnx", help="ONNX klasörü")
    ap.add_argument("--artifacts", default=None, help="derleme klasörü (TIDL emülasyonu); yoksa float")
    ap.add_argument("--onbellek", default=None, help="iskelet ve el modeli çıktılarını sakla/kullan (emülasyon yavaş)")
    ap.add_argument("--poz-float", action="store_true", help="--artifacts ile: iskelet modelini float çalıştır")
    ap.add_argument("--json", default=None, help="ayrıntılı sonuçların yazılacağı dosya")
    ap.add_argument("--yok-kayma", type=float, default=0.0, help="'işaret yok' logit'inden çıkarılır (tanima.py)")
    ap.add_argument("--iskelet-her", type=int, default=2, metavar="K",
                    help="iskelet modeli K karede bir (2: seyrek iskelet, varsayılan; aradaki karede iskelet özelliği bir önceki karenin aynısı, boşalan C7x_2'de avuç bulucu çalışır). 1: eski davranış, her karede iskelet")
    ap.add_argument("--el-bulucu", default="avuc", choices=tanima.EL_BULUCULAR,
                    help="el kırpması: avuc (varsayılan; zaman modeli bununla eğitildi), iskelet_takip (kartın yolu) ya da iskelet")
    ap.add_argument("--takipsiz", action="store_true", help="yalnız avuç bulucu (takip ve iskelet yedeği yok; zaman modeli takipli yolla eğitildi)")
    a = ap.parse_args()

    videolar = ortak.videolari_listele(a.klasor)
    if not videolar:
        raise SystemExit("video bulunamadı")
    tanici = tanima.Tanici(a.onnx, a.artifacts, onbellek=a.onbellek, poz_float=a.poz_float, yok_kayma=a.yok_kayma, el_bulucu=a.el_bulucu, takip=not a.takipsiz,
                           iskelet_her=a.iskelet_her)
    tur = f"kart taklidi ({a.artifacts})" if a.artifacts else "float"
    print(f"{len(videolar)} video; model: {tur}")

    kayit = []
    t0 = time.time()
    for kelime, yol in videolar:
        g = KELIMELER.index(kelime)
        p = tanima.video_tani(tanici, yol)
        t = int(p.argmax())
        ilk3 = np.argsort(-p)[:3]
        kayit.append({"video": f"{kelime}/{yol.name}", "gercek": g, "tahmin": t, "olasilik": p.round(4).tolist()})
        print(f"{'✓' if t == g else '✗'} {kelime}/{yol.name}: {KELIMELER[t]} ({p.max():.2f})   "
              + "  ".join(f"{KELIMELER[i]} {p[i]:.2f}" for i in ilk3), flush=True)
        if len(kayit) % 10 == 0:
            tanici.onbellek_kaydet()
    tanici.onbellek_kaydet()

    g = np.array([k["gercek"] for k in kayit])
    t = np.array([k["tahmin"] for k in kayit])
    ozet = ozet_cikar(g, t)
    ozet["tur"] = tur
    print(f"\n{len(kayit)} video, {time.time() - t0:.0f} s")
    print(f"Doğruluk: {(g == t).sum()}/{len(g)} = {ozet['dogruluk']:.3f}")
    if "kelime_dogrulugu" in ozet and "isaret_yok_videosunda_kelime_dedi" in ozet:
        print(f"  kelime videoları: doğru {ozet['kelime_dogrulugu']:.3f}, 'işaret yok' dediği "
              f"{ozet['kelime_videosunda_isaret_yok_dedi']:.3f}; 'işaret yok' videoları: kelime dediği "
              f"{ozet['isaret_yok_videosunda_kelime_dedi']:.3f}")
    karisiklik_yaz(g, t)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"ozet": ozet, "videolar": kayit}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
