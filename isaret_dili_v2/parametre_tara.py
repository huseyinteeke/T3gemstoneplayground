# parametre_tara.py — zaman modelinin eğitim ayarlarını AUTSL val bölümünde karşılaştırır (GPU).
# Kullanım:  python parametre_tara.py ozellik_autsl tarama.jsonl [--parca=K/N]
#   Her ayar x tohum için bir satır (json) yazar; yarıda kalırsa yazılmış satırlar atlanır. --parca ile N süreç
#   aynı GPU'yu paylaşabilir (model küçük, GPU'nun çoğu boşta kalır).
# Seçim val'e göre yapılır (orta pencere: kartın dosya kipi; son pencere: canlıya yakın). Test de kaydedilir
# ama yalnızca raporlanır.
# Özet:      python parametre_tara.py --ozet tarama.jsonl

import itertools
import json
import os
import sys
import time

import numpy as np

AYARLAR = dict(
    donem=[80, 150],
    kapasite=["kucuk", "buyuk"],   # kucuk: iskelet/el 32, ortak 128 (eski); buyuk: iskelet/el 64, ortak 192
    birakma=[0.3, 0.5],
    yerlesim=[False, True],
)
TOHUMLAR = [0, 1, 2]
KAPASITE = {"kucuk": dict(iskelet_gizli=32, el_gizli=32, gizli=128), "buyuk": dict(iskelet_gizli=64, el_gizli=64, gizli=192)}


def isler():
    adlar = list(AYARLAR)
    for degerler in itertools.product(*AYARLAR.values()):
        for t in TOHUMLAR:
            yield dict(zip(adlar, degerler), tohum=t)


def anahtar(i):
    return json.dumps({k: i[k] for k in sorted(i)})


def ozet(dosya):
    satirlar = [json.loads(s) for s in open(dosya, encoding="utf-8")]
    gruplar = {}
    for s in satirlar:
        k = tuple((a, s["is"][a]) for a in AYARLAR)
        gruplar.setdefault(k, []).append(s)
    tablo = []
    for k, ss in gruplar.items():
        ort = {m: np.mean([s[m] for s in ss]) for m in ("val_orta", "val_son", "test_orta", "test_son")}
        sap = np.std([s["val_orta"] for s in ss])
        tablo.append((ort["val_orta"], dict(k), ort, sap, len(ss), np.mean([s["sure_s"] for s in ss])))
    tablo.sort(key=lambda x: -x[0])
    print(f"{'dönem':>5} {'kapasite':>8} {'bırakma':>7} {'yerleşim':>8} | {'val orta':>8} {'±':>5} {'val son':>8} | "
          f"{'test orta':>9} {'test son':>8} | tohum  süre")
    for _, a, o, sap, n, sure in tablo:
        print(f"{a['donem']:>5} {a['kapasite']:>8} {a['birakma']:>7} {str(a['yerlesim']):>8} | {o['val_orta']:8.3f} "
              f"{sap:5.3f} {o['val_son']:8.3f} | {o['test_orta']:9.3f} {o['test_son']:8.3f} | {n:5d} {sure:5.0f}s")


def main():
    if sys.argv[1] == "--ozet":
        return ozet(sys.argv[2])
    import torch
    import egit
    klasor, cikti = sys.argv[1], sys.argv[2]
    parca = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--parca=")), "0/1")
    pk, pn = (int(x) for x in parca.split("/"))
    yapilan = set()
    if os.path.exists(cikti):
        yapilan = {anahtar(json.loads(s)["is"]) for s in open(cikti, encoding="utf-8")}
    benim = [i for n, i in enumerate(isler()) if n % pn == pk and anahtar(i) not in yapilan]
    if not benim:
        return
    torch.set_num_threads(1)
    klipler = egit.veri_yukle(klasor)
    ayar = egit.DENEYLER["B1"]
    dogrulama = [k for k in klipler if egit.dogrulama_mi(k)]
    havuz = [k for k in klipler if not egit.test_mi(k) and not egit.dogrulama_mi(k)]
    test = [k for k in klipler if egit.test_mi(k)]
    gv = np.array([k["etiket"] for k in dogrulama])
    gt = np.array([k["etiket"] for k in test])
    print(f"parça {parca}: {len(benim)} iş; eğitim {len(havuz)}, val {len(dogrulama)}, test {len(test)}", flush=True)
    for i in benim:
        bas = time.time()
        model_ayar = dict(KAPASITE[i["kapasite"]], birakma=i["birakma"])
        model = egit.egit_gpu(havuz, ayar, i["tohum"], donem=i["donem"], yerlesim=i["yerlesim"], model_ayar=model_ayar)
        sonuc = {"is": i, "sure_s": round(time.time() - bas, 1),
                 "parametre": sum(p.numel() for p in model.parameters())}
        for ad, kl, g in (("val", dogrulama, gv), ("test", test, gt)):
            for kip in ("orta", "son"):
                sonuc[f"{ad}_{kip}"] = float((egit.tahmin(model, kl, ayar, kip=kip).argmax(1) == g).mean())
        with open(cikti, "a", encoding="utf-8") as f:
            f.write(json.dumps(sonuc) + "\n")
        print(json.dumps(sonuc), flush=True)


if __name__ == "__main__":
    main()
