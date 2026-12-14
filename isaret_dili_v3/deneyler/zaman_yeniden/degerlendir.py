# degerlendir.py — kayıtlı bir zaman modelini (egit.py biçimi, "durumlar" = tohumlar) deney.py'nin ölçüm kümelerinde
# değerlendirir; her tohum için <çıktı>/<ad>__t<i>.npz yazar (ozet.py okur). S6b (zaman_modeli.pt) ile yeni modeli
# aynı kümelerde karşılaştırmak için. Not: S6b doğrulama bölümüyle eğitildi; onun "dog_" sonuçları ölçü değildir.
# Kullanım:  python deneyler/zaman_yeniden/degerlendir.py <model.pt> <ad> <çıktı klasörü> [--ek-veri <kök> ...]
#            [--birlestir a.pt b.pt ...]   (tek tohumlu .pt'leri tek dosyada birleştirip <model.pt>'ye yazar)
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney   # noqa: E402  (yollar, egit, ortak)
import egit    # noqa: E402
import ortak   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ad")
    ap.add_argument("cikti")
    ap.add_argument("--veri", default=deney.VERI)
    ap.add_argument("--ek-veri", nargs="*", default=[])
    ap.add_argument("--birlestir", nargs="*", default=[])
    a = ap.parse_args()
    if a.birlestir:
        parca = [torch.load(f, weights_only=False) for f in a.birlestir]
        k = dict(parca[0])
        k["durumlar"] = [d for p in parca for d in p["durumlar"]]
        k["tohumlar"] = [t for p in parca for t in p["tohumlar"]]
        torch.save(k, a.model)
        print(f"birleştirildi: {a.model} ({k['tohumlar']})")
    kayit = torch.load(a.model, weights_only=False)
    assert kayit["siniflar"] == ortak.KELIMELER, "model bu dalın sınıf listesinin değil"
    ayar = kayit["ayar"]
    kumeler = deney.kumeler_kur([a.veri] + a.ek_veri)
    os.makedirs(a.cikti, exist_ok=True)
    for i, durum in enumerate(kayit["durumlar"]):
        model = egit.model_kur(ayar)
        model.load_state_dict(durum)
        model.eval()
        sonuc = {}
        for ad, liste in kumeler.items():
            p = egit.tahmin(model, liste, ayar)
            sonuc[f"{ad}_p"], sonuc[f"{ad}_g"] = p, np.array([x["etiket"] for x in liste])
            sonuc[f"{ad}_klip"] = np.array([x["dosya"] for x in liste])
        np.savez_compressed(f"{a.cikti}/{a.ad}__t{i}.npz", **sonuc)
    print(f"{a.ad}: {len(kayit['durumlar'])} tohum değerlendirildi -> {a.cikti}")


if __name__ == "__main__":
    main()
