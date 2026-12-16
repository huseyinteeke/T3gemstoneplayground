# gurultu_tani.py — el modeli gürültüde neden çöküyor, kırpmadan önce yumuşatma kurtarır mı: test kliplerinin bir
# alt kümesinde, temiz özelliklerin q90 kutularıyla (kutu sabit: yalnız el modelinin girdisi değişir) el modelini
# bozulmalı karelerde, farklı ön süzgeçlerle çalıştırır. Ölçüler: el var oranı (>= EL_VAR_ESIK) ve temiz karedeki
# noktalara göre özellik sapması (ikisinin de el bulduğu karelerde).
# Kullanım: python deneyler/el_ust_sinir/gurultu_tani.py [klip sayısı]
import glob
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(KOK)
import bozulma                            # noqa: E402
import ortak                              # noqa: E402
from ozellik_cikar import el_noktalari    # noqa: E402

SUZGECLER = {"yok": None, "g3": (3, 0.8), "g5": (5, 1.2), "g7": (7, 1.8)}


def suz(yuv, s):
    if s is None:
        return yuv
    k, sig = s
    Y, U, V = yuv
    return (cv2.GaussianBlur(Y, (k, k), sig), cv2.GaussianBlur(U, (k // 2 * 2 - 1 or 1,) * 2, sig / 2),
            cv2.GaussianBlur(V, (k // 2 * 2 - 1 or 1,) * 2, sig / 2))


def main():
    adet = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    el = ort.InferenceSession("onnx/el_kirpik.onnx", so, providers=["CPUExecutionProvider"])
    dosyalar = sorted(glob.glob("ozellik/test__*.npz"))[::max(1, 426 // adet)][:adet]
    sonuc = {}
    for f in dosyalar:
        d = np.load(f)
        klip = str(d["klip"])
        yol = os.path.join("autsl", "test", klip + "_color.mp4")
        temiz_oz = {}
        for boz in ("yok", "gurultu", "hepsi"):
            kareler, _ = bozulma.kareler(yol, boz, klip)
            for sad, s in SUZGECLER.items():
                if boz == "yok" and sad != "yok" and sad != "g3":
                    continue
                r = sonuc.setdefault((boz, sad), [0, 0, []])
                for t, yuv in enumerate(kareler):
                    Y, UV, _ = ortak.poz_girisi(suz(yuv, s))
                    for e in range(2):
                        kutu = d["el_kutu"][t, e]
                        if not np.isfinite(kutu).all():
                            continue
                        n, v, fark = el_noktalari(el, Y[0, 0], UV[0], tuple(kutu), "q90")
                        oz = ortak.el_ozelligi(n, v, fark)
                        r[1] += 1
                        if boz == "yok" and sad == "yok":
                            temiz_oz[(t, e)] = oz
                        if oz[-1] > 0:
                            r[0] += 1
                            ref = temiz_oz.get((t, e))
                            if ref is not None and ref[-1] > 0:
                                r[2].append(np.abs(oz[:-1] - ref[:-1]).mean())
        print(f"{os.path.basename(f)} bitti", flush=True)
    print(f"\n{'bozulma':<9}{'süzgeç':<7}{'el var':>8}{'sapma':>8}  ({len(dosyalar)} klip, q90 kutuları sabit)")
    for (boz, sad), (v, n, s) in sonuc.items():
        print(f"{boz:<9}{sad:<7}{v / max(n, 1):>8.3f}{np.mean(s) if s else float('nan'):>8.4f}")


if __name__ == "__main__":
    main()
