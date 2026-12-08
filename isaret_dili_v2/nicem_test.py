# nicem_test.py — derlenmiş (nicemlenmiş) zaman modelinin doğruluğunu AUTSL ayrılmış test setinde float ile karşılaştırır.
# İki adım (TI ortamında PyTorch yok, özellik venv'inde TIDL yok):
#   1) özellik venv'i:  python nicem_test.py hazirla ozellik_autsl nicem_test_pencereleri.npz
#                       test kliplerinin orta ve "son" pencereleri (egit.py ile aynı kurallar)
#   2) TI ortamı:       source ~/ti_ortam.sh && python3 nicem_test.py olc nicem_test_pencereleri.npz artifacts_8
#                       float ONNX ve TIDL taklidi (kartın C7x'i ile birebir aynı sayısal sonuç) yan yana
# Çıktı: doğruluklar, aynı tahmin oranı, olasılıkların en büyük farkı; ayrıca <artifacts>/nicem_test.json

import json
import os
import sys

import numpy as np


def hazirla(klasor, cikti):
    import egit
    import ortak
    test = [k for k in egit.veri_yukle(klasor) if egit.test_mi(k)]
    isk, el, etiket, kip = [], [], [], []
    for k in test:
        i, e = k["fazlar"][0]
        T = len(i)
        for ad, bas in (("orta", ortak.orta_baslangic(T)), ("son", T - ortak.N)):
            isk.append(ortak.pencere_al(i, bas))
            el.append(ortak.pencere_al(e, bas))
            etiket.append(k["etiket"])
            kip.append(ad)
    np.savez_compressed(cikti, iskelet=np.stack(isk), el=np.stack(el), etiket=np.array(etiket), kip=np.array(kip),
                        siniflar=np.array(ortak.KELIMELER))
    print(f"{len(test)} klip, {len(etiket)} pencere -> {cikti}")


def olc(dosya, artifacts):
    import tanima
    d = np.load(dosya)
    f = tanima.oturum("onnx/zaman.onnx")
    q = tanima.oturum("onnx/zaman.onnx", os.path.join(artifacts, "zaman"))
    pf, pq = [], []
    for i in range(len(d["etiket"])):
        g = {"iskelet": d["iskelet"][i:i + 1], "el": d["el"][i:i + 1]}
        pf.append(f.run(None, g)[0][0])
        pq.append(q.run(None, g)[0][0])
    pf, pq = np.array(pf), np.array(pq)
    sm = lambda x: np.exp(x - x.max(1, keepdims=True)) / np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
    sonuc = {}
    for kip in ("orta", "son"):
        m = d["kip"] == kip
        g = d["etiket"][m]
        af, aq = pf[m].argmax(1), pq[m].argmax(1)
        sonuc[kip] = dict(float=float((af == g).mean()), kart=float((aq == g).mean()), ayni_tahmin=float((af == aq).mean()),
                          olasilik_fark_max=float(np.abs(sm(pf[m]) - sm(pq[m])).max()), adet=int(m.sum()))
        print(f"{kip} pencere ({m.sum()} klip): float {sonuc[kip]['float']:.3f}, kart (TIDL) {sonuc[kip]['kart']:.3f}, "
              f"aynı tahmin %{100 * sonuc[kip]['ayni_tahmin']:.1f}, olasılık farkı en çok {sonuc[kip]['olasilik_fark_max']:.3f}")
    with open(os.path.join(artifacts, "nicem_test.json"), "w", encoding="utf-8") as fp:
        json.dump(sonuc, fp, indent=1)


if __name__ == "__main__":
    {"hazirla": hazirla, "olc": olc}[sys.argv[1]](*sys.argv[2:])
