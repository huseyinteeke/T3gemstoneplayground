# karsilastir.py — v3'ün kararlarını ölçer: eski hat (v2, S1) -> yeni hat (S4) aynı kliplerde, "işaret yok" ölçüleri
# ve öğrenme eğrileri (dönem ve işaretçi sayısı).
# Kullanım:  python egitim/karsilastir.py <özellik klasörü> --sonuc <klasör> [--isler merdiven,donem,isaretci]
#                                  [--deneyler S0,S1,...] [--surec 4]
#            python egitim/karsilastir.py <özellik klasörü> --sonuc <klasör> --rapor     (yeniden eğitmeden tablolar)
# Ölçümler:
#   merdiven  her deney: eğitim havuzunda (AUTSL train + val, 37 işaretçi) işaretçiye göre gruplu 5 katlı çapraz
#             doğrulama (3 tohum) ve ayrılmış test (AUTSL test, 6 işaretçi; havuzun tamamıyla 3 tohum).
#             Testte ayrıca "işaret yok" klipleri (eğitimde görülmüş ve hiç görülmemiş AUTSL kelimeleri), durgun
#             pencereler (işaret öncesi/sonrası duruş) ve boş pencereler (kişi yok) tahmin edilir.
#   donem     son ayarla dönem eğrisi: AUTSL train'de eğitilir, AUTSL val'de (6 işaretçi) her dönem ölçülür;
#             ayrıca 20-300 dönemlik eğitimler (kosinüs öğrenme hızı her birinde baştan) val'de karşılaştırılır:
#             dönem sayısı test setine bakmadan seçilir.
#   isaretci  veri miktarı eğrisi: havuzdan 4-37 işaretçiyle eğitilir, ayrılmış testte ölçülür.
# Sonuçlar <klasör>/*.pkl (her iş bir dosya: yarıda kalırsa kaldığı yerden sürer) ve <klasör>/ozet.json.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import pickle

import numpy as np

import ortak

AD = {"S0": "yalnız iskelet (v2 ayarı: 7,5 FPS, 16 kare)",
      "S1": "v2 hattı: iskelet + el, 7,5 FPS, el kırpması A53'te",
      "S2": "S1 + 15 FPS (32 kare)",
      "S2g": "S2, genişlemeli evrişim",
      "S2k": "S2, iki ortak katman",
      "S3": "S2k + model içi el kırpması (90°'lik adımlar)",
      "S3y": "S2k, döndürmesiz el kırpması",
      "S4": "S3 + 'işaret yok' sınıfı (v3, son model)"}
CIFTLER = [("S0", "S1"), ("S1", "S2"), ("S2", "S2g"), ("S2", "S2k"), ("S2k", "S3"), ("S2k", "S3y"), ("S3", "S4"),
           ("S1", "S3"), ("S1", "S4")]
TOPLULUK_CIFTLER = [("S1", "S4"), ("S2k", "S3"), ("S3", "S4")]   # eski boru hattı -> son model; kırpma
ISARETCI_SAYILARI = (4, 8, 16, 24)      # + 37 (bütün havuz): merdivenin test işleri
DONEM_EGRISI = 300
DONEM_SECENEKLERI = (20, 40, 60, 100, 150, 200, 300)


def mcnemar(a, b):
    """Eşleştirilmiş iki doğru/yanlış dizisi için kesin McNemar testi (iki yönlü p)."""
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    p = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def bootstrap(d, tekrar=5000, tohum=0):
    rng = np.random.default_rng(tohum)
    ort = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(tekrar)]
    return float(np.percentile(ort, 2.5)), float(np.percentile(ort, 97.5))


# ---------------------------------------------------------------- işler (ayrı süreçlerde)

def _veri(klasor, ayar):
    import egit
    from ortak import ISARET_YOK
    klipler = egit.veri_yukle(klasor, ayar["el"] or "q90", ayar["fps"])
    havuz = [k for k in klipler if not egit.test_mi(k) and (ayar["yok"] or k["kelime"] != ISARET_YOK)]
    test = [k for k in klipler if egit.test_mi(k)]
    return havuz, test


def _calistir(is_):
    import torch
    torch.set_num_threads(1)
    import egit
    import ortak
    anahtar, tur, deney, klasor, tohum, ek, cikti = is_
    ayar = dict(egit.DENEYLER[deney], **ek.get("ayar", {}))
    donem = ek.get("donem", egit.DONEM)
    havuz, test = _veri(klasor, ayar)
    if tur == "cv":
        p = egit.capraz_dogrulama(havuz, ayar, (tohum,), donem=donem)[0]
        sonuc = {"p": p, "dosya": [k["dosya"] for k in havuz]}
    elif tur == "test":
        model = egit.egit(havuz, ayar, tohum, donem)
        n = ayar["n"]
        bos = (np.zeros((ortak.P, n, 1), np.float32), np.zeros((ortak.E, n, 1), np.float32))
        sonuc = {"p": egit.tahmin(model, test, ayar), "dosya": [k["dosya"] for k in test],
                 "durgun": egit.tahmin_pencereler(model, egit.durgun_test_pencereleri(test, n)),
                 "bos": egit.tahmin_pencereler(model, [bos])}
    elif tur == "donem":
        egitim = [k for k in havuz if k["bolum"] == "train"]
        val = [k for k in havuz if k["bolum"] == "val"]
        rng = np.random.default_rng(tohum)
        ornek = [egitim[i] for i in rng.permutation(len(egitim))[:600]]
        model = egit.egit(egitim, ayar, tohum, donem, izle=[(val, "val"), (ornek, "egitim")])
        sonuc = {"gecmis": model.gecmis}
    elif tur == "donem_sec":
        egitim = [k for k in havuz if k["bolum"] == "train"]
        val = [k for k in havuz if k["bolum"] == "val"]
        model = egit.egit(egitim, ayar, tohum, donem)
        sonuc = {"p": egit.tahmin(model, val, ayar), "dosya": [k["dosya"] for k in val]}
    elif tur == "isaretci":
        rng = np.random.default_rng(1000 + tohum)
        adlar = sorted({k["isaretci"] for k in havuz})
        rng.shuffle(adlar)
        secilen = set(adlar[:ek["sayi"]])
        egitim = [k for k in havuz if k["isaretci"] in secilen]
        model = egit.egit(egitim, ayar, tohum, donem)
        sonuc = {"p": egit.tahmin(model, test, ayar), "dosya": [k["dosya"] for k in test],
                 "klip": sum(k["kelime"] != ortak.ISARET_YOK for k in egitim)}
    else:
        raise ValueError(tur)
    sonuc.update(anahtar=anahtar, tur=tur, deney=deney, tohum=tohum, ek=ek)
    with open(os.path.join(cikti, anahtar + ".pkl.tmp"), "wb") as f:
        pickle.dump(sonuc, f)
    os.replace(os.path.join(cikti, anahtar + ".pkl.tmp"), os.path.join(cikti, anahtar + ".pkl"))
    return anahtar


def isler_kur(a):
    isler = []
    secilen = a.isler.split(",")
    if "merdiven" in secilen:
        for tur in ("cv", "test"):
            for d in a.deneyler.split(","):
                for t in (0, 1, 2):
                    isler.append((f"{tur}_{d}_t{t}", tur, d, a.klasor, t, {"donem": a.donem}, a.sonuc))
    if "donem" in secilen:
        for t in (0, 1, 2):
            isler.append((f"donem_{a.son}_t{t}", "donem", a.son, a.klasor, t, {"donem": a.donem_egrisi}, a.sonuc))
    if "donem" in secilen:
        for d in DONEM_SECENEKLERI:
            for t in (0, 1, 2):
                isler.append((f"donemsec_{a.son}_{d}_t{t}", "donem_sec", a.son, a.klasor, t, {"donem": d}, a.sonuc))
    if "isaretci" in secilen:
        for sayi in ISARETCI_SAYILARI:
            for t in (0, 1, 2):
                isler.append((f"isaretci_{a.son}_{sayi}_t{t}", "isaretci", a.son, a.klasor, t,
                              {"sayi": sayi, "donem": a.donem}, a.sonuc))
    return [i for i in isler if not os.path.exists(os.path.join(a.sonuc, i[0] + ".pkl"))]


# ---------------------------------------------------------------- rapor

def yukle(klasor):
    sonuc = {}
    for f in glob.glob(os.path.join(klasor, "*.pkl")):
        with open(f, "rb") as g:
            d = pickle.load(g)
        sonuc[d["anahtar"]] = d
    return sonuc


def etiketler(klasor_oz, dosyalar):
    """Dosya adlarından etiket ve olumsuz grup (özellik dosyalarından, önbellekli)."""
    yol = os.path.join(klasor_oz, "_etiketler.json")
    tablo = json.load(open(yol)) if os.path.exists(yol) else {}
    eksik = [f for f in dosyalar if f not in tablo]
    for f in eksik:
        d = np.load(os.path.join(klasor_oz, f))
        tablo[f] = [str(d["etiket"]), str(d["olumsuz_grup"]), ortak.isaretci_adi(str(d["klip"]))]
    if eksik:
        json.dump(tablo, open(yol, "w"))
    return [tablo[f] for f in dosyalar]


def yok_olculeri(p, etiket, grup, durgun, bos, esik=None):
    """Bir modelin testteki "işaret yok" ölçüleri. p: [klip, K] olasılıklar. esik: 20 sınıflı model için güven eşiği
    (en yüksek olasılık eşiğin altındaysa "işaret yok" sayılır); 21 sınıflıda None (sınıfın kendisi)."""
    from ortak import ISARET_YOK, KELIMELER
    yok = KELIMELER.index(ISARET_YOK)

    def kelime_mi(q):
        if q.shape[1] == len(KELIMELER) and esik is None:
            return q.argmax(1) != yok
        return q.max(1) >= (esik or 0.0)

    hedef = np.array([e != ISARET_YOK for e in etiket])
    g = np.array([KELIMELER.index(e) for e in etiket])
    kel = kelime_mi(p)
    tahmin = p[:, :20].argmax(1) if p.shape[1] > 20 else p.argmax(1)
    return {"kelime_dogrulugu": float((kel[hedef] & (tahmin[hedef] == g[hedef])).mean()),
            "kacirilan": float((~kel[hedef]).mean()),
            "yanlis_alarm_gorulmus": float(kel[np.array(grup) == "egitimde_var"].mean()),
            "yanlis_alarm_gorulmemis": float(kel[np.array(grup) == "hic_gorulmeyen"].mean()),
            "yanlis_alarm_durgun": float(kelime_mi(durgun).mean()) if len(durgun) else float("nan"),
            "yanlis_alarm_bos": float(kelime_mi(bos).mean())}


def rapor(a):
    import egit
    from ortak import ISARET_YOK, KELIMELER
    S = yukle(a.sonuc)
    ozet = {"merdiven": {}, "ciftler": [], "ciftler_topluluk": [], "yok": {}, "donem": {}, "isaretci": {}}
    deneyler = [d for d in egit.DENEYLER if f"test_{d}_t0" in S]
    # ---- merdiven: 20 kelimenin doğruluğu
    dogru_test, dogru_cv, top_test, top_cv = {}, {}, {}, {}

    def logit_ortalamasi(liste):
        """3 tohumun topluluğu: log-olasılıkların ortalaması (kartta tek ONNX: logit ortalaması, aynı karar)."""
        return np.mean([np.log(np.clip(x["p"], 1e-9, 1)) for x in liste], 0)

    print("\nDoğruluk, 20 kelimenin klipleri (3 tohumun ortalaması) [%95 güven aralığı]. Test: AUTSL test, eğitimde "
          "olmayan 6 işaretçi. Çapraz doğrulama (ÇD): 37 işaretçi, işaretçiye göre gruplu 5 kat.")
    for d in deneyler:
        test = [S[f"test_{d}_t{t}"] for t in range(3) if f"test_{d}_t{t}" in S]
        et = etiketler(a.klasor, test[0]["dosya"])
        hedef = np.array([e[0] != ISARET_YOK for e in et])
        g = np.array([KELIMELER.index(e[0]) for e in et])
        dizi = np.array([x["p"].argmax(1)[hedef] == g[hedef] for x in test])          # [tohum, klip]
        dogru_test[d] = dizi
        topluluk = logit_ortalamasi(test).argmax(1)[hedef] == g[hedef]
        top_test[d] = topluluk
        satir = {"test": float(dizi.mean()), "test_ga": bootstrap(dizi.mean(0)),
                 "test_tohumlar": dizi.mean(1).round(4).tolist(), "test_topluluk": float(topluluk.mean()),
                 "test_topluluk_ga": bootstrap(topluluk.astype(float)),
                 "test_sinif": {KELIMELER[c]: float(dizi[:, g[hedef] == c].mean()) for c in sorted(set(g[hedef]))}}
        cv = [S[f"cv_{d}_t{t}"] for t in range(3) if f"cv_{d}_t{t}" in S]
        if cv:
            etc = etiketler(a.klasor, cv[0]["dosya"])
            hc = np.array([e[0] != ISARET_YOK for e in etc])
            gc = np.array([KELIMELER.index(e[0]) for e in etc])
            dc = np.array([x["p"].argmax(1)[hc] == gc[hc] for x in cv])
            dogru_cv[d] = dc
            top_cv[d] = logit_ortalamasi(cv).argmax(1)[hc] == gc[hc]
            satir.update(cv=float(dc.mean()), cv_ga=bootstrap(dc.mean(0)), cv_tohumlar=dc.mean(1).round(4).tolist(),
                         cv_topluluk=float(top_cv[d].mean()), cv_topluluk_ga=bootstrap(top_cv[d].astype(float)))
        if test[0]["p"].shape[1] > 20:     # 21 sınıf: "işaret yok" dışındaki 20 kelimeden en olası (zorla seçim)
            satir["test_zorla"] = float(np.mean([x["p"][:, :20].argmax(1)[hedef] == g[hedef] for x in test]))
            satir["test_zorla_topluluk"] = float(np.mean(logit_ortalamasi(test)[:, :20].argmax(1)[hedef] == g[hedef]))
            if cv:
                satir["cv_zorla"] = float(np.mean([x["p"][:, :20].argmax(1)[hc] == gc[hc] for x in cv]))
                satir["cv_zorla_topluluk"] = float(np.mean(logit_ortalamasi(cv)[:, :20].argmax(1)[hc] == gc[hc]))
                satir["cv_kacirma"] = float(np.mean([x["p"].argmax(1)[hc] == KELIMELER.index(ISARET_YOK) for x in cv]))
            satir["test_kacirma"] = float(np.mean([x["p"].argmax(1)[hedef] == KELIMELER.index(ISARET_YOK) for x in test]))
        satir["test_klip"] = int(hedef.sum())
        if cv:
            satir["cv_klip"] = int(hc.sum())
        ozet["merdiven"][d] = satir
        print(f"  {d:4s} test {satir['test']:.3f} [{satir['test_ga'][0]:.3f}-{satir['test_ga'][1]:.3f}]   "
              + (f"ÇD {satir['cv']:.3f} [{satir['cv_ga'][0]:.3f}-{satir['cv_ga'][1]:.3f}]" if cv else "ÇD -") +
              f"   ({satir['test_klip']} / {satir.get('cv_klip', 0)} klip)  {AD.get(d, '')}")
    print("  Topluluk (3 tohumun logit ortalaması, kartta tek model): "
          + ", ".join(f"{d} test {v['test_topluluk']:.3f}" + (f" / ÇD {v['cv_topluluk']:.3f}" if "cv_topluluk" in v else "")
                      for d, v in ozet["merdiven"].items()))
    for d, v in ozet["merdiven"].items():
        if "test_zorla" in v:
            print(f"  {d}: 'işaret yok' denen kelime klipleri (kaçırma) test {v['test_kacirma']:.3f}"
                  + (f" / ÇD {v['cv_kacirma']:.3f}" if "cv_kacirma" in v else "") +
                  f"; işaret yok hariç 20 kelimeden seçtirilince test {v['test_zorla']:.3f}"
                  + (f" / ÇD {v['cv_zorla']:.3f}" if "cv_zorla" in v else ""))
    print("\nEşleştirilmiş karşılaştırmalar (McNemar kesin testi; klip başına 3 tohumun çoğunluğu):")
    for kume, dogru in (("test", dogru_test), ("cv", dogru_cv)):
        for x, y in CIFTLER:
            if x in dogru and y in dogru:
                ax, ay = dogru[x].mean(0) >= 0.5, dogru[y].mean(0) >= 0.5
                p, n01, n10 = mcnemar(ax, ay)
                ozet["ciftler"].append({"kume": kume, "x": x, "y": y, "x_dogru": float(ax.mean()),
                                        "y_dogru": float(ay.mean()), "yalniz_x": n01, "yalniz_y": n10, "p": p})
                print(f"  {kume:4s} {x:4s} -> {y:4s}: {ax.mean():.3f} -> {ay.mean():.3f}   yalnız {x} doğru {n01:3d}, "
                      f"yalnız {y} doğru {n10:3d}, p = {p:.4f}{'  *' if p < 0.05 else ''}")
    print("\nTopluluk karşılaştırmaları (McNemar kesin testi; klip başına topluluğun kararı):")
    for kume, dogru in (("test", top_test), ("cv", top_cv)):
        for x, y in TOPLULUK_CIFTLER:
            if x in dogru and y in dogru:
                p, n01, n10 = mcnemar(dogru[x], dogru[y])
                ozet["ciftler_topluluk"].append({"kume": kume, "x": x, "y": y, "x_dogru": float(dogru[x].mean()),
                                                 "y_dogru": float(dogru[y].mean()), "yalniz_x": n01, "yalniz_y": n10,
                                                 "p": p})
                print(f"  {kume:4s} {x:4s} -> {y:4s}: {dogru[x].mean():.3f} -> {dogru[y].mean():.3f}   yalnız {x} doğru "
                      f"{n01:3d}, yalnız {y} doğru {n10:3d}, p = {p:.4f}{'  *' if p < 0.05 else ''}")
    # ---- "işaret yok": 21 sınıflı modeller ve 20 sınıflı + güven eşiği
    yoklu = [d for d in deneyler if egit.DENEYLER[d]["yok"]]
    taban = a.taban if a.taban in deneyler else None
    if yoklu:
        print("\n'İşaret yok' (ayrılmış test; 3 tohumun ortalaması):")
        print(f"  {'model':22s} {'kelime doğr.':>12s} {'kaçırılan':>9s} {'y.alarm görülmüş':>16s} "
              f"{'y.alarm görülmemiş':>18s} {'durgun':>7s} {'boş':>5s}")
    for d in yoklu + ([taban] if taban and yoklu else []):
        test = [S[f"test_{d}_t{t}"] for t in range(3) if f"test_{d}_t{t}" in S]
        et = etiketler(a.klasor, test[0]["dosya"])
        esik = None
        if d == taban:
            # eşik: ÇD'de son modelle aynı kaçırma oranını veren güven eşiği (test hiç kullanılmadan)
            son = yoklu[-1]
            cv_son = [S[f"cv_{son}_t{t}"] for t in range(3) if f"cv_{son}_t{t}" in S]
            cv_tab = [S[f"cv_{d}_t{t}"] for t in range(3) if f"cv_{d}_t{t}" in S]
            if not cv_son or not cv_tab:
                continue
            ets = etiketler(a.klasor, cv_son[0]["dosya"])
            hs = np.array([e[0] != ISARET_YOK for e in ets])
            yok_i = KELIMELER.index(ISARET_YOK)
            kacirma = float(np.mean([(x["p"].argmax(1)[hs] == yok_i).mean() for x in cv_son]))
            guven = np.concatenate([x["p"].max(1) for x in cv_tab])
            esik = float(np.quantile(guven, kacirma))
        olc = [yok_olculeri(x["p"], [e[0] for e in et], [e[1] for e in et], x["durgun"], x["bos"], esik) for x in test]
        ort = {k: float(np.mean([o[k] for o in olc])) for k in olc[0]}
        ad = f"{d} (21 sınıf)" if esik is None else f"{d} + eşik {esik:.2f}"
        ozet["yok"][ad] = dict(ort, esik=esik)
        print(f"  {ad:22s} {ort['kelime_dogrulugu']:12.3f} {ort['kacirilan']:9.3f} {ort['yanlis_alarm_gorulmus']:16.3f} "
              f"{ort['yanlis_alarm_gorulmemis']:18.3f} {ort['yanlis_alarm_durgun']:7.3f} {ort['yanlis_alarm_bos']:5.3f}")
        if esik is None and len(test) > 1:
            # kartta çalışacak model: 3 tohumun topluluğu (logit ortalaması)
            def top(anahtar):
                q = np.exp(np.mean([np.log(np.clip(x[anahtar], 1e-9, 1)) for x in test], 0))
                return q / q.sum(1, keepdims=True)
            ort = yok_olculeri(top("p"), [e[0] for e in et], [e[1] for e in et], top("durgun"), top("bos"))
            ad = f"{d} topluluk"
            ozet["yok"][ad] = dict(ort, esik=None)
            print(f"  {ad:22s} {ort['kelime_dogrulugu']:12.3f} {ort['kacirilan']:9.3f} "
                  f"{ort['yanlis_alarm_gorulmus']:16.3f} {ort['yanlis_alarm_gorulmemis']:18.3f} "
                  f"{ort['yanlis_alarm_durgun']:7.3f} {ort['yanlis_alarm_bos']:5.3f}")
    # ---- dönem eğrisi
    donem = [S[k] for k in sorted(S) if k.startswith("donem_")]
    if donem:
        anahtarlar = donem[0]["gecmis"][0].keys()
        egri = {k: np.mean([[g[k] for g in d["gecmis"]] for d in donem], 0).tolist() for k in anahtarlar}
        ozet["donem"] = egri
        en_iyi = int(np.argmin(egri["val_kayip"])) + 1
        print(f"\nDönem eğrisi ({len(donem)} tohum, AUTSL val): en düşük val kaybı {min(egri['val_kayip']):.3f} "
              f"(dönem {en_iyi}); val doğruluğu dönem 30/60/100: "
              + " / ".join(f"{egri['val_dogruluk'][i - 1]:.3f}" for i in (30, 60, 100) if i <= len(egri["val_dogruluk"])))
    # ---- dönem sayısı seçimi (AUTSL val)
    secim = {}
    for k, d in S.items():
        if d["tur"] == "donem_sec":
            secim.setdefault(d["ek"]["donem"], []).append(d)
    if secim:
        print("\nDönem sayısı (AUTSL train'de eğitim, val'de ölçüm; 3 tohum): val doğruluğu (20 kelime + işaret yok)")
        ozet["donem_sec"] = {}
        for dn in sorted(secim):
            liste = secim[dn]
            et = etiketler(a.klasor, liste[0]["dosya"])
            g = np.array([KELIMELER.index(e[0]) for e in et])
            dg = [float((x["p"].argmax(1) == g).mean()) for x in liste]
            ozet["donem_sec"][str(dn)] = dg
            print(f"  {dn:3d} dönem: {np.mean(dg):.3f} (tohumlar {np.round(dg, 3).tolist()})")
        ort = {dn: np.mean(v) for dn, v in ozet["donem_sec"].items()}
        ozet["secilen_donem"] = int(max(ort, key=lambda dn: (round(ort[dn], 3), -int(dn))))   # eşitlikte kısası
        print(f"  val'de en iyi: {ozet['secilen_donem']} dönem")
    # ---- veri miktarı eğrisi
    sayilar = {}
    for k, d in S.items():
        if d["tur"] == "isaretci":
            sayilar.setdefault(d["ek"]["sayi"], []).append(d)
    if sayilar:
        print("\nVeri miktarı (ayrılmış test, 20 kelimenin doğruluğu):")
        son = a.son
        if f"test_{son}_t0" in S:
            sayilar[37] = [S[f"test_{son}_t{t}"] for t in range(3) if f"test_{son}_t{t}" in S]
        for sayi in sorted(sayilar):
            liste = sayilar[sayi]
            et = etiketler(a.klasor, liste[0]["dosya"])
            hedef = np.array([e[0] != ISARET_YOK for e in et])
            g = np.array([KELIMELER.index(e[0]) for e in et])
            dg = [float((x["p"].argmax(1)[hedef] == g[hedef]).mean()) for x in liste]
            klip = [x.get("klip") for x in liste if x.get("klip")]
            ozet["isaretci"][str(sayi)] = {"dogruluk": dg, "klip": klip}
            print(f"  {sayi:2d} işaretçi: {np.mean(dg):.3f} (tohumlar {np.round(dg, 3).tolist()})")
    with open(os.path.join(a.sonuc, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=1)
    print(f"\n{os.path.join(a.sonuc, 'ozet.json')} yazıldı")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--isler", default="merdiven")
    ap.add_argument("--deneyler", default="S1,S2,S3,S4,S0,S2g,S2k,S3y")
    ap.add_argument("--son", default="S4", help="dönem ve veri miktarı eğrilerinin deneyi")
    ap.add_argument("--taban", default="S3", help="'işaret yok' karşılaştırmasında güven eşikli 20 sınıflı model")
    ap.add_argument("--surec", type=int, default=4)
    ap.add_argument("--donem", type=int, default=60, help="merdiven ve veri miktarı işlerinde dönem sayısı")
    ap.add_argument("--donem-egrisi", type=int, default=DONEM_EGRISI)
    ap.add_argument("--rapor", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.sonuc, exist_ok=True)
    if not a.rapor:
        import egit
        for el, fps in {(egit.DENEYLER[d]["el"] or "q90", egit.DENEYLER[d]["fps"]) for d in a.deneyler.split(",") + [a.son]}:
            egit.veri_yukle(a.klasor, el, fps)          # önbellekler bir kez, sırayla
        isler = isler_kur(a)
        print(f"{len(isler)} iş", flush=True)
        with mp.get_context("spawn").Pool(a.surec) as havuz:
            for i, anahtar in enumerate(havuz.imap_unordered(_calistir, isler)):
                print(f"  {i + 1}/{len(isler)} {anahtar}", flush=True)
    rapor(a)


if __name__ == "__main__":
    main()
