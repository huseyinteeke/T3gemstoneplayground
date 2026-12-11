# incelt_cikar.py — el üst sınır deneyi, kartta uygulanabilir iyileştirme adayı: "iki geçişli el" (kutu inceltme).
# Fark analizi: el modeli aynı, fark kutudan geliyor (tani_cikar.py: MediaPipe'ın kutusuyla bizim model ≈ MediaPipe).
# Kartta bunun karşılığı: el modelini bir kez çalıştır, çıkan noktalardan (el_bulucu.noktalardan_kutu, takip
# kuralı) yeni kutu kur, el modelini o kutuyla bir kez daha çalıştır. 7,5 FPS'te C7x_1'de açılan bütçeye sığar
# (el başına 2 x ~22 ms). Yazılan türler (kaynağın bütün anahtarları korunur):
#   avr  avuct'un ikinci geçişi (birinci geçişte el var >= TAKIP_ESIK ise; değilse birinci geçiş aynen)
#   q9r  q90'ın (iskelet yolu, kartın şimdiki yolu) ikinci geçişi
# Kullanım: python deneyler/el_ust_sinir/incelt_cikar.py <kaynak> <çıktı> [--parca i/n] [--video autsl]
#           [--bozulma tür]  (bozulmalı test klasörleri için aynı bozulmayla)
import glob
import os
import sys
import time

import numpy as np
import onnxruntime as ort

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(KOK)
import bozulma                            # noqa: E402
import el_bulucu                          # noqa: E402
import ortak                              # noqa: E402
from ozellik_cikar import el_noktalari    # noqa: E402

KAYNAK_TUR = (("avr", "avuct", "el_avuct_kutu"), ("q9r", "q90", "el_kutu"))


def arg(ad, vars_):
    return sys.argv[sys.argv.index(ad) + 1] if ad in sys.argv else vars_


def main():
    kaynak, cikti = sys.argv[1], sys.argv[2]
    i, n = map(int, arg("--parca", "0/1").split("/"))
    video = arg("--video", os.path.join(KOK, "autsl"))
    boz = arg("--bozulma", "yok")
    os.makedirs(cikti, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    el = ort.InferenceSession("onnx/el_kirpik.onnx", so, providers=["CPUExecutionProvider"])
    dosyalar = sorted(f for f in glob.glob(os.path.join(kaynak, "*.npz")) if not f.endswith(".part.npz"))[i::n]
    bas = time.time()
    for j, f in enumerate(dosyalar):
        hedef = os.path.join(cikti, os.path.basename(f))
        if os.path.exists(hedef):
            continue
        d = dict(np.load(f))
        klip = str(d["klip"])
        kareler, _ = bozulma.kareler(os.path.join(video, str(d["bolum"]), klip + "_color.mp4"), boz, klip)
        T = len(kareler)
        assert T == len(d["var"])
        for yeni, eski, _ in KAYNAK_TUR:
            for alan in ("noktalar", "var", "fark"):
                d[f"el_{yeni}_{alan}"] = d[f"el_{eski}_{alan}"].copy()
        for t, yuv in enumerate(kareler):
            Y = UV = None
            for yeni, eski, kutu_ad in KAYNAK_TUR:
                for e in range(2):
                    v = d[f"el_{eski}_var"][t, e]
                    if v < el_bulucu.TAKIP_ESIK or not np.isfinite(d[kutu_ad][t, e]).all():
                        continue
                    if Y is None:
                        Y, UV, _ = ortak.poz_girisi(yuv)
                    n640 = ortak.el_noktalari_giriste(tuple(d[kutu_ad][t, e]), d[f"el_{eski}_noktalar"][t, e])
                    kutu = el_bulucu.noktalardan_kutu(n640)
                    nk, v2, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, "q90")
                    d[f"el_{yeni}_noktalar"][t, e], d[f"el_{yeni}_var"][t, e], d[f"el_{yeni}_fark"][t, e] = nk, v2, fark
        np.savez_compressed(hedef + ".part.npz", **d)
        os.replace(hedef + ".part.npz", hedef)
        if (j + 1) % 50 == 0 or j + 1 == len(dosyalar):
            print(f"[{i}/{n}] {j + 1}/{len(dosyalar)}  {(time.time() - bas) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
