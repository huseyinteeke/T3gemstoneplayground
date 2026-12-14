# ozet.py — deney.py sonuçlarının tablosu: her hücre için tohumların topluluğu (kartta olduğu gibi log-olasılık
# ortalaması) ve tek tohum ortalaması; top-1, 19 kelime doğruluğu, "işaret yok" reddi, makro F1 (20 sınıf).
# Kullanım:  python deneyler/zaman_yeniden/ozet.py [sonuç klasörü] [--kume dog] [--hucreler a,b]
#   --kume dog|test|hepsi (varsayılan dog: model seçimi doğrulamada yapılır)
#   --sec <dosya>: --hucreler arasından doğrulama kümelerinin (dog_*) topluluk makro F1 ortalaması en yüksek olanı
#     dosyaya yazar (ad ve puanlar). 39 kelimelik dalda "ilk 19" sütunu: ilk 19 kelimenin klipleri üzerinde doğruluk.
import argparse
import json
import glob
import os
import sys
from collections import defaultdict

import numpy as np

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402
import ortak   # noqa: E402

YOK = ortak.KELIMELER.index(ortak.ISARET_YOK)
VERI = os.path.expanduser("~/isaret_v3_calisma/yeniden_egitim/sonuc")


def makro_f1(g, z, n=len(ortak.KELIMELER)):
    f = []
    for c in range(n):
        tp = np.sum((z == c) & (g == c)); fp = np.sum((z == c) & (g != c)); fn = np.sum((z != c) & (g == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def olcu(g, p):
    z = p.argmax(1)
    k = g != YOK
    i19 = g < 19
    return dict(top1=float((z == g).mean()), kelime=float((z[k] == g[k]).mean()), yok=float((z[~k] == YOK).mean()),
                f1=makro_f1(g, z), yanlis_alarm=float((z[~k] != YOK).mean()), ilk19=float((z[i19] == g[i19]).mean()))


def yukle(klasor):
    h = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(klasor, "*__t*.npz"))):
        h[os.path.basename(f).split("__t")[0]].append(dict(np.load(f)))
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", nargs="?", default=VERI)
    ap.add_argument("--kume", default="dog")
    ap.add_argument("--hucreler", default=None)
    ap.add_argument("--sec", default=None)
    a = ap.parse_args()
    h = yukle(a.klasor)
    adlar = a.hucreler.split(",") if a.hucreler else sorted(h)
    kumeler = [k[:-2] for k in sorted(next(iter(h.values()))[0]) if k.endswith("_p")]
    if a.kume != "hepsi":
        kumeler = [k for k in kumeler if k.startswith(a.kume)]
    print(f"{'hücre':<14} {'tohum':>5} {'küme':<16} {'top-1':>6} {'19 kel.':>7} {'iş. yok':>7} {'mak. F1':>7}"
          f" {'tek F1 ort±std':>14}" + (f" {'ilk 19':>6}" if len(ortak.KELIMELER) > 20 else ""))
    puan = {}
    for ad in adlar:
        if ad not in h:
            continue
        ts = h[ad]
        for km in kumeler:
            g = ts[0][f"{km}_g"]
            lp = np.mean([np.log(np.clip(t[f"{km}_p"], 1e-9, 1)) for t in ts], 0)
            o = olcu(g, lp)
            tek = [olcu(g, t[f"{km}_p"])["f1"] for t in ts]
            print(f"{ad:<14} {len(ts):>5} {km:<16} {o['top1']:6.3f} {o['kelime']:7.3f} {o['yok']:7.3f} {o['f1']:7.3f}"
                  f" {np.mean(tek):8.3f}±{np.std(tek):.3f}" + (f" {o['ilk19']:6.3f}" if len(ortak.KELIMELER) > 20 else ""))
            puan.setdefault(ad, {})[km] = o
        print()
    if a.sec:
        ort = {ad: float(np.mean([o["f1"] for km, o in v.items() if km.startswith("dog")])) for ad, v in puan.items()}
        en = max(ort, key=ort.get)
        print("doğrulama makro F1 ortalaması (4 küme): " + ", ".join(f"{k} {v:.4f}" for k, v in ort.items())
              + f" -> seçilen {en}")
        json.dump({"secilen": en, "dog_f1": ort}, open(a.sec, "w"), indent=1)


if __name__ == "__main__":
    main()
