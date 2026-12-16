# ozet.py — el üst sınır deneyi: deney.py sonuçlarından tablo (tek model top-1 ortalaması ± std, topluluk, kelime /
# işaret yok ayrımı, makro F1: 20 sınıfın F1'lerinin ortalaması) ve isteğe bağlı sınıf başına doğruluk. Aynı adın ek tohum dosyaları (<ad>__*.npz) birleştirilir.
# Kullanım: python deneyler/el_ust_sinir/ozet.py <sonuç klasörü> [--sinif] [--test temiz]
import glob
import os
import sys

import numpy as np

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
from ortak import ISARET_YOK, KELIMELER   # noqa: E402

YOK = KELIMELER.index(ISARET_YOK)


def makro_f1(g, z, n=len(KELIMELER)):
    f = []
    for c in range(n):
        tp = np.sum((z == c) & (g == c))
        fp = np.sum((z == c) & (g != c))
        fn = np.sum((z != c) & (g == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def yukle(klasor):
    hucreler = {}
    for f in sorted(glob.glob(os.path.join(klasor, "*.npz"))):
        ad = os.path.basename(f)[:-4].split("__")[0]
        d = np.load(f)
        h = hucreler.setdefault(ad, {})
        for k in d.files:
            if "_p" in k and k.rsplit("_p", 1)[1].isdigit():
                test, t = k.rsplit("_p", 1)
                h.setdefault(test, {"p": {}, "g": d[f"{test}_gercek"]})["p"][int(t)] = d[k]
    return hucreler


def main():
    klasor = sys.argv[1]
    hucreler = yukle(klasor)
    testler = sorted({t for h in hucreler.values() for t in h}, key=lambda t: (t != "temiz", t))
    for test in testler:
        print(f"\n## test: {test}")
        print(f"{'hücre':<12} {'tohum':>5} {'top-1 ort':>9} {'std':>6} {'topluluk':>8} {'kelime':>7} {'işaret yok':>10} {'F1 ort':>7} {'F1 std':>6} {'F1 topl':>7}")
        for ad, h in hucreler.items():
            if test not in h:
                continue
            g = h[test]["g"]
            ps = h[test]["p"]
            tek = np.array([(p.argmax(1) == g).mean() for p in ps.values()])
            f1 = np.array([makro_f1(g, p.argmax(1)) for p in ps.values()])
            z = np.mean([np.log(np.clip(p, 1e-9, 1)) for p in ps.values()], 0).argmax(1)
            k = g != YOK
            print(f"{ad:<12} {len(ps):>5} {tek.mean():>9.4f} {tek.std(ddof=1) if len(tek) > 1 else 0:>6.4f} "
                  f"{(z == g).mean():>8.4f} {(z[k] == g[k]).mean():>7.4f} {(z[~k] == g[~k]).mean():>10.4f} "
                  f"{f1.mean():>7.4f} {f1.std(ddof=1) if len(f1) > 1 else 0:>6.4f} {makro_f1(g, z):>7.4f}")
        if "--sinif" in sys.argv and test == "temiz":
            print("\nsınıf başına (topluluk):")
            adlar = [a for a in hucreler if test in hucreler[a]]
            print(f"{'sınıf':<13}" + "".join(f"{a:>12}" for a in adlar))
            for c in range(len(KELIMELER)):
                satir = f"{KELIMELER[c]:<13}"
                for a in adlar:
                    g = hucreler[a][test]["g"]
                    z = np.mean([np.log(np.clip(p, 1e-9, 1)) for p in hucreler[a][test]["p"].values()], 0).argmax(1)
                    satir += f"{(z[g == c] == c).mean():>12.2f}" if (g == c).any() else f"{'-':>12}"
                print(satir)


if __name__ == "__main__":
    main()
