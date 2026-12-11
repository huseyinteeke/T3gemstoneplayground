# deney.py — el üst sınır deneyi: S6b ayarlarıyla (egit.py) zaman modelini verilen el türü ve kare hızıyla sıfırdan
# eğitir, AUTSL'in ayrılmış testinde (ve varsa bozulmalı test klasörlerinde) her tohumu ayrı ölçer.
# El türleri (özellik dosyasındaki "el_<tür>_*"): avuct = kartın avuç yolu, q90 = kartın iskelet yolu
# (--el-bulucu iskelet), mp = MediaPipe Hands referansı (mp_cikar.py).
# 7,5 FPS: pencere 16 kare (saniye olarak aynı, ≈2,1 s); genişlemeler [1,2,4,4] -> [1,1,2,2] (16 karede [1,2,4,4]
# sığmaz: dolgusuz 3x1 evrişimler 22 kare yer); kare sayısıyla tanımlı çoğaltmalar (el düşürme 2-12, zaman maskesi
# 2-6 kare) yarıya iner, saniye olarak aynı kalır.
# Kullanım (ozellik_env):
#   python deneyler/el_ust_sinir/deney.py <özellik> --el mp --fps 15 --tohumlar 0,1,2 --cihaz cuda \
#          --cikti sonuc/mp_15.npz [--test-ek gurultu=<klasör> ...] [--ek <klasör> ...] [--dogrulama]
# --dogrulama: AUTSL doğrulama bölümü (6 işaretçi, eğitimde yok) bütün klasörlerden eğitim havuzundan çıkarılır ve
#   dog_<sıra> testleri olarak ölçülür (0 = ana klasör, 1.. = --ek klasörleri). Eşik/kaydırma seçimi testten değil
#   buradan yapılsın diye.
import argparse
import copy
import os
import sys

import numpy as np
import torch

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
import egit       # noqa: E402
import ortak      # noqa: E402


def ayar_kur(el, fps):
    ayar = copy.deepcopy(egit.DENEYLER["S6b"])
    ayar["el"] = el
    if fps == 7.5:
        ayar.update(fps=7.5, n=16, genislemeler=[1, 1, 2, 2])
    return ayar


def kisa_cogaltmalar():
    """7,5 FPS: kare sayısıyla tanımlı çoğaltmaları yarıya indirir (saniye olarak aynı)."""
    def el_dusur(xe, rng):
        xe = xe.copy()
        n = xe.shape[1]
        o = int(rng.integers(2)) * ortak.EL_OZ
        u = int(rng.integers(1, 7)); b = int(rng.integers(0, max(1, n - u)))
        xe[o:o + ortak.EL_OZ, b:b + u] = 0
        return xe

    def zaman_maskesi(xi, xe, rng):
        xi, xe = xi.copy(), xe.copy()
        n = xi.shape[1]
        u = int(rng.integers(1, 4)); b = int(rng.integers(0, n - u))
        xi[:, b:b + u] = 0
        xe[:, b:b + u] = 0
        return xi, xe
    egit.el_dusur, egit.zaman_maskesi = el_dusur, zaman_maskesi


def test_kumesi(klasor, ayar):
    return [k for k in egit.veri_yukle(klasor, ayar["el"], ayar["fps"]) if egit.test_mi(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--el", required=True)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--tohumlar", default="0,1,2")
    ap.add_argument("--donem", type=int, default=egit.DONEM)
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--test-ek", nargs="*", default=[], help="ad=klasör: ek (bozulmalı) test klasörleri")
    ap.add_argument("--ek", nargs="*", default=[], help="eğitim havuzuna katılacak ek özellik klasörleri (ör. karma "
                    "bozulmalı kopyalar; yalnız eğitim bölümleri alınır)")
    ap.add_argument("--dogrulama", action="store_true", help="doğrulama bölümünü havuzdan çıkarıp ayrıca ölç")
    a = ap.parse_args()
    egit.CIHAZ = a.cihaz
    torch.set_num_threads(1)
    fps = 15 if a.fps == 15 else 7.5
    ayar = ayar_kur(a.el, fps)
    if fps == 7.5:
        kisa_cogaltmalar()
    havuz, test = egit.havuz_ve_test(a.klasor, ayar)
    havuzlar = [havuz] + [egit.havuz_ve_test(kl, ayar)[0] for kl in a.ek]
    dogrulama = {}
    if a.dogrulama:
        for i, hv in enumerate(havuzlar):
            dogrulama[f"dog_{i}"] = [k for k in hv if k["bolum"] == "val"]
        havuzlar = [[k for k in hv if k["bolum"] != "val"] for hv in havuzlar]
    havuz = [k for hv in havuzlar for k in hv]
    testler = {"temiz": test}
    for t in a.test_ek:
        ad, kl = t.split("=", 1)
        testler[ad] = test_kumesi(kl, ayar)
    testler.update({ad: v for ad, v in dogrulama.items() if v})
    print(f"el={a.el} fps={fps} n={ayar['n']}: havuz {len(havuz)}, test {len(test)}", flush=True)
    sonuc = {"ayar": repr(ayar)}
    for ad, liste in testler.items():
        sonuc[f"{ad}_gercek"] = np.array([k["etiket"] for k in liste])
        sonuc[f"{ad}_klip"] = np.array([k["dosya"] for k in liste])
    tohumlar = [int(t) for t in a.tohumlar.split(",")]
    durumlar = []
    for t in tohumlar:
        model = egit.egit(havuz, ayar, t, a.donem)
        durumlar.append(model.state_dict())
        for ad, liste in testler.items():
            p = egit.tahmin(model, liste, ayar)
            sonuc[f"{ad}_p{t}"] = p
            print(f"  tohum {t} {ad}: {(p.argmax(1) == sonuc[f'{ad}_gercek']).mean():.4f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.cikti)), exist_ok=True)
    np.savez_compressed(a.cikti, tohumlar=np.array(tohumlar), **sonuc)
    torch.save({"durumlar": durumlar, "tohumlar": tohumlar, "ayar": ayar, "deney": f"ust_{a.el}_{fps}",
                "siniflar": ortak.KELIMELER}, a.cikti.replace(".npz", ".pt"))
    print("kaydedildi:", a.cikti)


if __name__ == "__main__":
    main()
