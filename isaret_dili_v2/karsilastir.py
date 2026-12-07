# karsilastir.py — kararların etkisini ölçer: eski model (A0) ve deney merdiveni (A1-A5, B0-B2), aynı kliplerde.
# Kullanım:  python karsilastir.py <özellik klasörü> <eski zaman.onnx> [--haric kopyalar.json] [--hizli]
#            B deneyleri (iskelet + el, 15 FPS) için:  --klasor-v3 <ozellik_cikar.py'nin varsayılan çıktısı>
# Ölçümler:
#   1) Ayrılmış test seti (MS-ASL val+test; hiçbir modelin eğitiminde yok; işaretçileri farklı).
#      Eski model olduğu gibi; yeni deneyler 3 tohumla eğitilir, ortalaması alınır.
#   2) Eğitim havuzunda işaretçiye göre gruplu 5 katlı çapraz doğrulama (3 tohum): daha çok klip, daha güvenilir.
# İki kırpma ile ölçülür: "orta" (kartın yaptığı) ve "isaretci" (işaretçi ortada; kendi videolarına daha yakın).
# Çıktı: sonuclar.json ve ekrana tablo.

import argparse
import json
import math
import multiprocessing as mp

import numpy as np

AD = {"A0": "eski model (72 klip, eski ön işleme, yalnız görüntü)",
      "A1": "+ 4 kat veri (eski ön işleme)",
      "A2": "+ VPAC ölçekleme, model içi renk dönüşümü ve normalizasyon",
      "A3": "+ iskelet noktaları",
      "A3i": "yalnız iskelet noktaları (görüntü yok)",
      "A4c": "A2 + işaretçiyi ortalayan kırpma ve çeşitlemeler (iskeletsiz)",
      "A4": "A3 + işaretçiyi ortalayan kırpma ve çeşitlemeler",
      "A4i": "yalnız iskelet + ayna çeşitlemeleri",
      "A5": "A3 + kip bırakma (eğitimde örneklerin yarısında görüntü dalı kapalı)",
      "B0": "A3i, yeni (15 FPS) özellik dosyalarıyla, yalnız çift kareler",
      "B1": "B0 + el şekli (MediaPipe el noktaları, ikinci C7x) (son model)",
      "B2": "B1 + 15 FPS: çift ve tek kareler iki faz, tahmin ortalaması"}


def mcnemar(a, b):
    """Eşleştirilmiş iki doğru/yanlış dizisi için kesin McNemar testi (iki yönlü p)."""
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def bootstrap(d, tekrar=5000, tohum=0):
    rng = np.random.default_rng(tohum)
    ort = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(tekrar)]
    return float(np.percentile(ort, 2.5)), float(np.percentile(ort, 97.5))


def _calistir(is_):
    import torch
    torch.set_num_threads(1)
    import egit
    deney, klasor, haric, tur, hizli = is_
    klipler = egit.veri_yukle(klasor, haric)
    ayar = egit.DENEYLER[deney]
    havuz = [k for k in klipler if not egit.test_mi(k)]
    test = [k for k in klipler if egit.test_mi(k)]
    tohumlar = (0,) if hizli else (0, 1, 2)
    if tur == "cv":
        d = egit.capraz_dogrulama(havuz, ayar, tohumlar, cesitler=(0, 1))
        return deney, tur, {str(c): v.tolist() for c, v in d.items()}
    sonuc = {"orta": [], "isaretci": []}
    for t in tohumlar:
        model = egit.egit(havuz, ayar, t)
        g = np.array([k["etiket"] for k in test])
        for ad, c in (("orta", 0), ("isaretci", 1)):
            p = egit.tahmin(model, test, ayar, c).argmax(1)
            sonuc[ad].append((p == g).tolist())
    return deney, tur, sonuc


def eski_model_test(klasor, haric, eski_onnx):
    """A0: v1 modeli (zaman.onnx) eski ön işlemeli vektörlerle, test kliplerinin orta penceresinde."""
    import onnxruntime as ort
    import egit
    import ortak
    s = ort.InferenceSession(eski_onnx, providers=["CPUExecutionProvider"])
    test = [k for k in egit.veri_yukle(klasor, haric) if egit.test_mi(k)]
    g = np.array([k["etiket"] for k in test])
    sonuc = {}
    for ad, c in (("orta", 0), ("isaretci", 1)):
        p = []
        for k in test:
            v = k["eski"][c]
            x = ortak.pencere_al(v, ortak.orta_baslangic(len(v)))[None]
            p.append(int(np.argmax(s.run(None, {"girdi": x})[0])))
        sonuc[ad] = [(np.array(p) == g).tolist()]
    return sonuc, [k["dosya"] for k in test], g.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("eski_onnx")
    ap.add_argument("--haric", default="")
    ap.add_argument("--hizli", action="store_true", help="tek tohum (deneme için)")
    ap.add_argument("--deneyler", default="A1,A2,A3,A3i,A4c,A4")
    ap.add_argument("--rapor", action="store_true", help="yeniden çalıştırmadan sonuclar.json'dan tabloyu yaz")
    ap.add_argument("--ekle", action="store_true", help="yalnız --deneyler'i çalıştır, sonuclar.json'a ekle")
    ap.add_argument("--klasor-v3", default="", help="B deneylerinin özellik klasörü (15 FPS, iskelet + el)")
    a = ap.parse_args()
    if a.rapor:
        sonuc = json.load(open("sonuclar.json"))
        rapor(sonuc, [d for d in egit_deneyleri() if d in sonuc])
        return
    haric = tuple(json.load(open(a.haric))) if a.haric else ()
    deneyler = a.deneyler.split(",")

    a0, test_dosyalari, test_etiket = eski_model_test(a.klasor, haric, a.eski_onnx)
    klasor = {d: (a.klasor_v3 if egit_deneyleri_ayar(d)["ozellik"] == "v3" else a.klasor) for d in deneyler}
    if any(not k for k in klasor.values()):
        raise SystemExit("B deneyleri için --klasor-v3 gerekli")
    isler = [(d, klasor[d], haric, tur, a.hizli) for tur in ("cv", "test") for d in deneyler]   # uzun işler önce
    with mp.get_context("spawn").Pool(4) as havuz:
        cikti = havuz.map(_calistir, isler)
    sonuc = json.load(open("sonuclar.json")) if a.ekle else {}
    sonuc["A0"] = {"test": a0}
    for d, tur, s in cikti:
        sonuc.setdefault(d, {})[tur] = s
    sonuc["_test_dosyalari"] = test_dosyalari
    sonuc["_test_etiket"] = test_etiket
    json.dump(sonuc, open("sonuclar.json", "w"))

    rapor(sonuc, [d for d in egit_deneyleri() if d in sonuc])


def egit_deneyleri():
    import egit
    return list(egit.DENEYLER)


def egit_deneyleri_ayar(d):
    import egit
    return egit.DENEYLER[d]


def cogunluk(dizi):
    """[tohum, klip] doğru/yanlış -> klip başına çoğunluk (tohumların en az yarısında doğru)."""
    d = np.array(dizi, bool)
    return d.mean(0) >= 0.5


def rapor(sonuc, deneyler):
    n = len(sonuc["_test_etiket"])
    print(f"\nDoğruluk (tohum ortalaması). Ayrılmış test: {n} klip (MS-ASL val+test, işaretçileri eğitimde yok), "
          f"[%95 güven aralığı]. Çapraz doğrulama: eğitim havuzu, işaretçiye göre gruplu 5 kat.")
    print(f"{'deney':5s} {'test: orta kırpma':>22s} {'test: işaretçi ortada':>22s} {'çd: orta':>9s} {'çd: işaretçi':>12s}   açıklama")
    for d in ["A0"] + deneyler:
        satir = f"{d:5s}"
        for kirp in ("orta", "isaretci"):
            dizi = np.array(sonuc[d]["test"][kirp], bool)           # [tohum, klip]
            lo, hi = bootstrap(dizi.mean(0))
            satir += f" {dizi.mean():7.3f} [{lo:.2f}-{hi:.2f}]    "
        for c in ("0", "1"):
            satir += f" {np.array(sonuc[d]['cv'][c]).mean():9.3f}  " if "cv" in sonuc[d] else " " * 11
        print(satir + "   " + AD.get(d, ""))

    print("\nEşleştirilmiş karşılaştırmalar (McNemar kesin testi; klip başına 3 tohumun çoğunluğu):")
    ciftler = [("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A2", "A3i"), ("A4c", "A4"),
               ("A3i", "A4i"), ("A3i", "A5"), ("A3", "A5"), ("A1", "A3i"), ("A0", "A3i"),
               ("A3i", "B0"), ("B0", "B1"), ("B1", "B2"), ("A3i", "B2"), ("A0", "B2")]
    for kume, anahtar, kirpmalar in (("ayrılmış test", "test", ("orta", "isaretci")), ("çapraz doğrulama", "cv", ("0", "1"))):
        for kirp in kirpmalar:
            ad = {"orta": "orta kırpma", "isaretci": "işaretçi ortada", "0": "orta kırpma", "1": "işaretçi ortada"}[kirp]
            print(f"  {kume}, {ad}:")
            for x, y in ciftler:
                if x in sonuc and y in sonuc and anahtar in sonuc[x] and anahtar in sonuc[y]:
                    ax, ay = cogunluk(sonuc[x][anahtar][kirp]), cogunluk(sonuc[y][anahtar][kirp])
                    p, n01, n10 = mcnemar(ax, ay)
                    isaret = "  *" if p < 0.05 else ""
                    print(f"    {x:3s} -> {y:3s}: {ax.mean():.3f} -> {ay.mean():.3f}   yalnız {x} doğru {n01:3d}, "
                          f"yalnız {y} doğru {n10:3d}, p = {p:.3f}{isaret}")
    print("  * p < 0,05: fark şansla açıklanamaz")


if __name__ == "__main__":
    main()
