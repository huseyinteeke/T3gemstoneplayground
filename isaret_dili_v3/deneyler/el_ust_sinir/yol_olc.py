# yol_olc.py — karar ölçümü (yeni eğitim yok): kayıtlı zaman modelini (varsayılan zaman_modeli.pt = S6b, 3'lü
# topluluk) AUTSL testinin 426 klibinde el kırpma yollarına ve kadrajlara göre ölçer.
# El yolları (ozellik_cikar.py --turler): avuct = avuç + takip (eğitimdeki yol), q90 = yalnız iskelet (kartın
# --el-bulucu iskelet yolu), iskt = iskelet + takip (avuç bulucu yok).
# Çıktı: top-1, 19 kelime doğruluğu, "işaret yok" doğruluğu, makro F1, el bulma oranı (kelime kliplerinde, kişinin
# göründüğü karelerde: el başına "el var" >= 0,5 oranı ve en az bir elin bulunduğu kare oranı).
# Kullanım: python deneyler/el_ust_sinir/yol_olc.py tam=<özellik> kirpik=<özellik> [--model zaman_modeli.pt]
#           [--el avuct,q90,iskt]
import argparse
import glob
import os
import sys

import numpy as np
import torch

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egit                      # noqa: E402
import ortak                     # noqa: E402
from ozet import YOK, makro_f1   # noqa: E402


def el_bulma(klasor, el):
    """Test kelime kliplerinde, kişinin göründüğü karelerde: (el başına bulma oranı, en az bir el oranı)."""
    el_say = el_top = kare_say = bir_say = 0
    for f in sorted(glob.glob(os.path.join(klasor, "test__*.npz"))):
        d = np.load(f)
        if str(d["etiket"]) == ortak.ISARET_YOK:
            continue
        var = d[f"el_{el}_var"][d["var"]] >= ortak.EL_VAR_ESIK
        el_say += var.sum(); el_top += var.size
        bir_say += var.any(1).sum(); kare_say += len(var)
    return el_say / max(el_top, 1), bir_say / max(kare_say, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasorler", nargs="+", help="ad=özellik klasörü")
    ap.add_argument("--model", default=os.path.join(KOK, "zaman_modeli.pt"))
    ap.add_argument("--el", default="avuct,q90,iskt")
    a = ap.parse_args()
    torch.set_num_threads(1)
    kayit = torch.load(a.model, weights_only=False)
    print(f"model: {a.model} ({kayit.get('deney')}, {len(kayit['durumlar'])} tohum, topluluk)")
    print(f"{'kadraj':<8} {'el yolu':<7} {'klip':>4} {'top-1':>6} {'19 kelime':>9} {'işaret yok':>10} {'makro F1':>8} "
          f"{'el/el':>6} {'≥1 el':>6}")
    for kd in a.klasorler:
        ad, kl = kd.split("=", 1)
        for el in a.el.split(","):
            ayar = dict(kayit["ayar"]); ayar["el"] = el
            test = [k for k in egit.veri_yukle(kl, el, ayar["fps"]) if egit.test_mi(k)]
            zs = []
            for d in kayit["durumlar"]:
                m = egit.model_kur(ayar); m.load_state_dict(d); m.eval()
                zs.append(np.log(np.clip(egit.tahmin(m, test, ayar), 1e-9, 1)))
            p = np.mean(zs, 0).argmax(1)
            g = np.array([k["etiket"] for k in test])
            k = g != YOK
            b1, b2 = el_bulma(kl, el)
            print(f"{ad:<8} {el:<7} {len(g):>4} {(p == g).mean():>6.4f} {(p[k] == g[k]).mean():>9.4f} "
                  f"{(p[~k] == g[~k]).mean():>10.4f} {makro_f1(g, p):>8.4f} {b1:>6.3f} {b2:>6.3f}", flush=True)


if __name__ == "__main__":
    main()
