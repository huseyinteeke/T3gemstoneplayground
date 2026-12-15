# canli_rapor.py — zaman modellerini kartın yaptığı gibi karşılaştırır (15 Aralık 2026): tohumların logit ortalaması,
# "işaret yok" logit'inden --yok-kayma çıkarılır, en büyük sınıf seçilir (cekirdek/tanima.py ile aynı). Her klibin
# orta penceresi (kartta dosya kipi de böyle).
# Kümeler: AUTSL test (tam ve kart kadrajı; iskt ve avuct el yolu), ayrılmış canlı klipler (test_canli_*), istenirse
# AUTSL doğrulama (dog_*: yalnız doğrulamayla eğitilmemiş modeller için anlamlı).
# Kullanım (isaret_dili_v3/ içinde):
#   python deneyler/zaman_yeniden/canli_rapor.py --model "S6b=zaman_modeli_S6b.pt:0" "eski S7=zaman_modeli_S7.pt:0,2" \
#          --canli ~/isaret_v3_calisma/canli [--kayma-sec hücre.pt] [--json rapor.json]
#   --kayma-sec: doğrulamayla eğitilmemiş bir modelin dog_* kümelerinde 0..3 arası kaymalardan makro F1 ortalaması en
#     yüksek olanı önerir (canlı ve AUTSL test bu seçime girmez).
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney   # noqa: E402  (yollar, egit, ortak)
import egit    # noqa: E402
import ortak   # noqa: E402
from ozet import makro_f1   # noqa: E402

YOK = ortak.KELIMELER.index(ortak.ISARET_YOK)


@torch.no_grad()
def logitler(yol, kumeler):
    kayit = torch.load(yol, weights_only=False, map_location="cpu")
    assert kayit["siniflar"] == ortak.KELIMELER, yol
    ayar = kayit["ayar"]
    n = ayar["n"]
    top = {}
    for durum in kayit["durumlar"]:
        model = egit.model_kur(ayar)
        model.load_state_dict(durum)
        model.eval()
        for ad, liste in kumeler.items():
            pw = [egit.pencere(k, ortak.orta_baslangic(len(k["iskelet"]), n), n) for k in liste]
            xi = torch.from_numpy(np.stack([p[0] for p in pw]))
            xe = torch.from_numpy(np.stack([p[1] for p in pw]))
            top[ad] = top.get(ad, 0) + egit.girdi(model, xi, xe).numpy()
    return {ad: v / len(kayit["durumlar"]) for ad, v in top.items()}


def olc(g, lg, kayma):
    lg = lg.copy()
    lg[:, YOK] -= kayma
    z = lg.argmax(1)
    k = g != YOK
    return dict(f1=makro_f1(g, z), kelime=float((z[k] == g[k]).mean()), yok=float((z[~k] == YOK).mean()),
                kelime_n=f"{int((z[k] == g[k]).sum())}/{int(k.sum())}", yok_n=f"{int((z[~k] == YOK).sum())}/{int((~k).sum())}",
                kelime_hata_yok=int(((z != g) & k & (z == YOK)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help='"ad=yol.pt:kayma1,kayma2"')
    ap.add_argument("--veri", default=deney.VERI)
    ap.add_argument("--canli", default=None)
    ap.add_argument("--kayma-sec", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    kumeler = deney.kumeler_kur([a.veri], a.canli)
    gercek = {ad: np.array([x["etiket"] for x in v]) for ad, v in kumeler.items()}
    rapor = {}
    if a.kayma_sec:
        dog = {k: v for k, v in kumeler.items() if k.startswith("dog")}
        lg = logitler(a.kayma_sec, dog)
        tablo = {}
        for kay in np.arange(0, 3.01, 0.5):
            tablo[float(kay)] = float(np.mean([olc(gercek[k], lg[k], kay)["f1"] for k in dog]))
        en = max(tablo, key=tablo.get)
        print("kayma seçimi (AUTSL doğrulama, makro F1 ortalaması):",
              ", ".join(f"{k:g}: {v:.4f}" for k, v in tablo.items()), "->", en)
        rapor["kayma_secimi"] = dict(tablo=tablo, secilen=en, model=a.kayma_sec)
    test = {k: v for k, v in kumeler.items() if k.startswith("test")}
    print(f"{'model':<16} {'kayma':>5} {'küme':<17} {'mak. F1':>7} {'kelime':>14} {'işaret yok':>14}")
    for tanim in a.model:
        ad, gerisi = tanim.split("=", 1)
        yol, kaymalar = (gerisi.rsplit(":", 1) + ["0"])[:2] if ":" in gerisi else (gerisi, "0")
        lg = logitler(yol, test)
        for kay in map(float, kaymalar.split(",")):
            for km in sorted(test):
                o = olc(gercek[km], lg[km], kay)
                rapor.setdefault(f"{ad} (kayma {kay:g})", {})[km] = o
                print(f"{ad:<16} {kay:>5g} {km:<17} {o['f1']:7.3f} {o['kelime']:6.3f} {o['kelime_n']:>7} "
                      f"{o['yok']:6.3f} {o['yok_n']:>7}")
            print()
    if a.json:
        json.dump(rapor, open(a.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
