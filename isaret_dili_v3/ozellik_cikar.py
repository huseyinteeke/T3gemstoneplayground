# ozellik_cikar.py — her AUTSL klibi için iskelet ve el noktalarını çıkarır (eğitimden önce, bir kez; PC, float).
# Kullanım:  python ozellik_cikar.py <video klasörü> <çıktı klasörü> [--parca 0/4]
#            <video klasörü>: secim.csv ve train/, val/, test/ (AUTSL'in renkli videoları; autsl_indir.py üretir)
#            --parca i/n: kliplerin yalnız i. parçası (n süreç aynı anda çalıştırılabilir)
# Her klip için <çıktı>/<bölüm>__<klip>.npz yazılır; 15 FPS (OZELLIK_FPS), kart ile aynı kareler:
#   noktalar [T, 11, 3]  iskelet noktaları (orijinal piksel, güven 0..1); kutu [T, 4]; var [T]
#   k640     [T, 11, 3]  aynı noktalar iskelet modelinin 640'lık girişinde (el kırpmaları buradan)
#   el_kutu  [T, 2, 4]   sol ve sağ elin kırpması (merkez x, y, kenar, açı; el yoksa NaN)
#   el_<tür>_noktalar [T, 2, 21, 3], el_<tür>_var [T, 2], el_<tür>_fark [T, 2]   el modelinin çıktısı
#       (el modeli çalışmadıysa var = -1), fark: kırpmanın önkol yönünden kalan açısı (radyan)
#     tür: "q90" = model içi kırpma (90°'lik adımlarla döndürme; v3'ün kartı)
#          "a53" = v2'nin kırpması (tam açıyla döndürme, A53'te numpy; karşılaştırma için)
#          "yok" = döndürmesiz kırpma (karşılaştırma için)
#     "işaret yok" kliplerinde yalnız "q90" (karşılaştırmalar 20 kelimenin klipleriyle yapılır)
# Kartla aynı: iskelet girişi uzun kenarı 512'ye ölçeklenmiş görüntü (AUTSL'de ölçekleme yok), 640x640 tuvalde.
# El kırpması iskelet girişinden alınır; model içi kırpmanın numpy karşılığı (ortak.el_kirp_model_ici) kullanılır
# (C7x'teki kırpmayla aynı; kart taklidinde fark < 0,02 gri seviye).

import csv
import os
import sys
import time

import numpy as np
import onnxruntime as ort

import ortak
from ortak import NOKTA

ESIK = 0.3                  # kişi skoru eşiği
TURLER = ("q90", "a53", "yok")


def el_noktalari(el, Y, UV, kutu, tur):
    """Bir elin kırpması + el modeli: (noktalar [21,3], var, fark)."""
    if tur == "a53":
        y, uv = ortak.el_kirp_a53(Y, UV, kutu)
        fark = 0.0
    else:
        m = ortak.el_kirpma(kutu, 90 if tur == "q90" else 0)
        y, uv = ortak.el_kirp_model_ici(Y, UV, m)
        fark = m["fark"]
    n, v = el.run(None, {"y": y[None, None], "uv": uv[None]})
    return n.reshape(21, 3), float(v.ravel()[0]), fark


def iskelet_ve_el(kareler, poz, el, turler=TURLER):
    T = len(kareler)
    d = dict(noktalar=np.zeros((T, NOKTA, 3), np.float32), kutu=np.zeros((T, 4), np.float32),
             var=np.zeros(T, bool), k640=np.zeros((T, NOKTA, 3), np.float32),
             el_kutu=np.full((T, 2, 4), np.nan, np.float32))
    for tur in turler:
        d[f"el_{tur}_noktalar"] = np.zeros((T, 2, 21, 3), np.float32)
        d[f"el_{tur}_var"] = np.full((T, 2), -1.0, np.float32)
        d[f"el_{tur}_fark"] = np.zeros((T, 2), np.float32)
    for t, yuv in enumerate(kareler):
        Y, UV, olcek = ortak.poz_girisi(yuv)
        tespit = ortak.kisi_sec(poz.run(None, {"y": Y, "uv": UV})[0], ESIK)
        if tespit is None:
            continue
        d["noktalar"][t], d["kutu"][t] = ortak.ham_noktalar(tespit, olcek)
        d["var"][t] = True
        d["k640"][t], _ = ortak.ham_noktalar(tespit, 1.0)
        for e, kutu in enumerate(ortak.el_kutulari(d["k640"][t])):
            if kutu is None:
                continue
            d["el_kutu"][t, e] = kutu
            for tur in turler:
                n, v, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, tur)
                d[f"el_{tur}_noktalar"][t, e], d[f"el_{tur}_var"][t, e], d[f"el_{tur}_fark"][t, e] = n, v, fark
    return d


def main():
    veri, cikti = sys.argv[1], sys.argv[2]
    parca, adet = 0, 1
    if "--parca" in sys.argv:
        parca, adet = map(int, sys.argv[sys.argv.index("--parca") + 1].split("/"))
    os.makedirs(cikti, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # süreç başına tek iş parçacığı: n süreç birlikte en hızlısı
    so.inter_op_num_threads = 1
    poz = ort.InferenceSession("onnx/poz.onnx", so, providers=["CPUExecutionProvider"])
    el = ort.InferenceSession("onnx/el_kirpik.onnx", so, providers=["CPUExecutionProvider"])
    satirlar = list(csv.DictReader(open(os.path.join(veri, "secim.csv"), encoding="utf-8")))
    # önce 20 kelimenin klipleri, sonra "işaret yok" klipleri (yarıda kesilirse ilk deneyler başlayabilsin)
    satirlar.sort(key=lambda s: (s["etiket"] == ortak.ISARET_YOK, s["bolum"] != "test", s["klip"]))
    satirlar = satirlar[parca::adet]
    bas = time.time()
    kare_say = 0
    for n, s in enumerate(satirlar):
        hedef = os.path.join(cikti, f"{s['bolum']}__{s['klip']}.npz")
        if os.path.exists(hedef):
            continue
        yol = os.path.join(veri, s["bolum"], s["klip"] + "_color.mp4")
        kareler, fps = ortak.yuv_kareleri(yol, ortak.OZELLIK_FPS)
        gh, gw = kareler[0][0].shape
        etiket = dict(fps=fps, boyut=np.array([gw, gh]), bolum=s["bolum"], klip=s["klip"], etiket=s["etiket"],
                      autsl_sinif=int(s["autsl_sinif"]), autsl_ad=s["autsl_ad"], olumsuz_grup=s["olumsuz_grup"],
                      isaretci=s["klip"].split("_")[0])
        turler = TURLER if s["etiket"] != ortak.ISARET_YOK else ("q90",)   # karşılaştırmalar yalnız 20 kelimede
        np.savez_compressed(hedef + ".part.npz", **iskelet_ve_el(kareler, poz, el, turler), **etiket)
        os.replace(hedef + ".part.npz", hedef)
        kare_say += len(kareler)
        if (n + 1) % 20 == 0 or n + 1 == len(satirlar):
            gecen = time.time() - bas
            print(f"parça {parca}: {n + 1}/{len(satirlar)}  {gecen / 60:.1f} dk, {kare_say / gecen:.2f} kare/s", flush=True)


if __name__ == "__main__":
    main()
