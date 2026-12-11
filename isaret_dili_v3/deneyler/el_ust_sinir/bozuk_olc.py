# bozuk_olc.py — el üst sınır deneyi: deney.py'nin kaydettiği modelleri (<hücre>.pt, her tohum ayrı) bozulmalı test
# klasörlerinde ölçer (her model kendi el türü ve kare hızıyla). Tablolar: tek model top-1 ve makro F1, ort ± std.
# Kullanım: python deneyler/el_ust_sinir/bozuk_olc.py <sonuç klasörü> [--hucre avuct_15,q90_15] [--ilk] ad=klasör ...
#   --ilk: yalnız ana dosyalar (ilk 3 tohum; <ad>__*.pt ek tohumları atlanır)
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import torch

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
import egit   # noqa: E402
from ozet import makro_f1   # noqa: E402


def main():
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    args = sys.argv[2:]
    secili = None
    if "--hucre" in args:
        i = args.index("--hucre"); secili = set(args[i + 1].split(",")); del args[i:i + 2]
    ilk = "--ilk" in args
    klasorler = dict(a.split("=", 1) for a in args if "=" in a)
    dogru = defaultdict(list)
    f1 = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.pt"))):
        hucre = os.path.basename(f)[:-3].split("__")[0]
        if (secili and hucre not in secili) or (ilk and "__" in os.path.basename(f)):
            continue
        kayit = torch.load(f, weights_only=False)
        ayar = kayit["ayar"]
        for ad, kl in klasorler.items():
            test = [k for k in egit.veri_yukle(kl, ayar["el"], ayar["fps"]) if egit.test_mi(k)]
            g = np.array([k["etiket"] for k in test])
            for d in kayit["durumlar"]:
                m = egit.model_kur(ayar); m.load_state_dict(d); m.eval()
                z = egit.tahmin(m, test, ayar).argmax(1)
                dogru[(hucre, ad)].append((z == g).mean())
                f1[(hucre, ad)].append(makro_f1(g, z))
    hucreler = sorted({h for h, _ in dogru})
    for baslik, tablo in (("top-1", dogru), ("makro F1", f1)):
        print(f"\n## {baslik}")
        print(f"{'hücre':<12}" + "".join(f"{ad:>18}" for ad in klasorler))
        for h in hucreler:
            print(f"{h:<12}" + "".join(f"{np.mean(tablo[(h, ad)]):>10.4f} ± {np.std(tablo[(h, ad)], ddof=1):.3f}"
                                       for ad in klasorler))


if __name__ == "__main__":
    main()
