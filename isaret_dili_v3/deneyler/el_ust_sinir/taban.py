# taban.py — el üst sınır deneyi, 1. adım: kayıtlı zaman modelini (varsayılan zaman_modeli.pt = S6b) AUTSL'in
# ayrılmış testinde farklı el yollarının özellikleriyle ölçer: top-1, makro F1, sınıf başına doğruluk, karışıklık matrisi.
# Kullanım: python deneyler/el_ust_sinir/taban.py <özellik> [--model zaman_modeli.pt] [--el avuct,q90,mp]
import argparse
import os
import sys

import numpy as np
import torch

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
import egit       # noqa: E402
import ortak      # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ozet import makro_f1   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--model", default=os.path.join(KOK, "zaman_modeli.pt"))
    ap.add_argument("--el", default="avuct,q90,mp")
    a = ap.parse_args()
    torch.set_num_threads(1)
    kayit = torch.load(a.model, weights_only=False)
    ayar = dict(kayit["ayar"])
    K = len(ortak.KELIMELER)
    for el in a.el.split(","):
        ayar["el"] = el
        test = [k for k in egit.veri_yukle(a.klasor, el, ayar["fps"]) if egit.test_mi(k)]
        zs = []
        for d in kayit["durumlar"]:
            m = egit.model_kur(ayar); m.load_state_dict(d); m.eval()
            zs.append(np.log(np.clip(egit.tahmin(m, test, ayar), 1e-9, 1)))
        p = np.mean(zs, 0).argmax(1)
        g = np.array([k["etiket"] for k in test])
        tek = [(z.argmax(1) == g).mean() for z in zs]
        print(f"\n=== {os.path.basename(a.model)} ({kayit.get('deney')}), el yolu {el}: top-1 {(p == g).mean():.4f} "
              f"({(p == g).sum()}/{len(g)}), makro F1 {makro_f1(g, p):.4f}; tek modeller {np.round(tek, 4).tolist()}")
        print("sınıf başına: " + ", ".join(f"{ortak.KELIMELER[c]} {(p[g == c] == c).mean():.2f}" for c in range(K)
                                          if (g == c).any()))
        m = egit.karisiklik(g, p, K)
        print("karışıklık (satır gerçek, sütun tahmin; sütunlar sınıf sırasıyla):")
        for i in range(K):
            print(f"  {ortak.KELIMELER[i][:8]:>8s} " + " ".join(f"{x:3d}" if x else "  ." for x in m[i]))


if __name__ == "__main__":
    main()
