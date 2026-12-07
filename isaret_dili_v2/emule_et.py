# emule_et.py — derlenmiş modelleri kartsız, PC'de C7x'i taklit ederek dener (Ubuntu / WSL, TI ortamında).
# Kullanım:  python3 emule_et.py                              -> artifacts_16/
#            python3 emule_et.py artifacts_8                  -> başka bir derleme
#            python3 emule_et.py artifacts_16 --videolar benim_testim   -> videolarda float ve kart yan yana
# 1) Kalibrasyon örneklerinde her modelin kart (TIDL) çıktısı float (ONNX) çıktısıyla karşılaştırılır:
#    CNN ve zaman modeli için kosinüs benzerliği (1,00 = aynı); iskelet modeli için kişi kutusu ve 11 noktanın
#    piksel farkı.
# 2) --videolar: her video float zincirle ve kart zinciriyle tanınır; iki doğruluk ve aynı tahmin sayısı.

import argparse
import glob
import os

import numpy as np

import ortak
import tanima
from ortak import KELIMELER, NOKTA


def kosinus(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def girdiler(dosya, oturum=None):
    """Kalibrasyon örneği; oturum verilirse yalnız modelin girişleri (zaman modeli yalnız iskelet okuyabilir)."""
    d = np.load(dosya)
    adlar = [g.name for g in oturum.get_inputs()] if oturum is not None else d.files
    return {k: d[k] for k in adlar}


def poz_karsilastir(f, q, ornekler):
    """İskelet modeli: float ile kartın seçtiği kişi ve noktaları. Kartın nokta güveni float logit'ine
    logit(g) = eğim * logit + kayma ile bağlıdır; eğim ve kayma burada ölçülür (tanima.py'deki değerlerle
    karşılaştırılır)."""
    kutu_fark, nokta_fark, logitler, kart_g, kisi = [], [], [], [], [0, 0]
    for dosya in ornekler:
        g = girdiler(dosya)
        a = ortak.kisi_sec(f.run(None, g)[0])
        b = ortak.kisi_sec(q.run(None, g)[0])
        kisi[0] += a is not None
        kisi[1] += b is not None
        if a is None or b is None:
            continue
        kutu_fark.append(np.abs(a[:4] - b[:4]).max())
        ka, kb = a[6:].reshape(17, 3)[:NOKTA], b[6:].reshape(17, 3)[:NOKTA]
        gorunen = 1 / (1 + np.exp(-ka[:, 2])) > 0.5
        if gorunen.any():
            nokta_fark.append(np.linalg.norm(ka[gorunen, :2] - kb[gorunen, :2], axis=1).mean())
        logitler.append(ka[:, 2])
        kart_g.append(kb[:, 2])
    print(f"poz: kişi bulunan örnek float {kisi[0]}/{len(ornekler)}, kart {kisi[1]}/{len(ornekler)}")
    if not kutu_fark:
        return None
    print(f"poz: kutu farkı ortalama {np.mean(kutu_fark):.1f} px, noktalar (görünenler) ortalama "
          f"{np.mean(nokta_fark):.1f} px (640x640 girişte)")
    L, G = np.concatenate(logitler), np.clip(np.concatenate(kart_g).astype(np.float64), 1e-6, 1 - 1e-6)
    egim, kayma = np.polyfit(L, np.log(G / (1 - G)), 1)
    tahmin = (np.log(G / (1 - G)) - tanima.KART_GUVEN_KAYMA) / tanima.KART_GUVEN_EGIM
    p, pt = 1 / (1 + np.exp(-L)), 1 / (1 + np.exp(-tahmin))
    print(f"poz: kartın nokta güveni logit(g) = {egim:.5f} * logit + {kayma:.4f} "
          f"(tanima.py: {tanima.KART_GUVEN_EGIM} ve {tanima.KART_GUVEN_KAYMA}); çevrilmiş güvenle float arasında "
          f"olasılık farkı {np.abs(p - pt).mean():.3f}, 0,3 eşiğinde aynı karar %{100 * ((p >= .3) == (pt >= .3)).mean():.1f}")
    return egim, kayma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", nargs="?", default="artifacts_16")
    ap.add_argument("--videolar", default=None)
    a = ap.parse_args()
    if not os.environ.get("TIDL_TOOLS_PATH"):
        raise SystemExit("TI ortamı yok: önce source ~/ti_ortam.sh")

    # 1) Model çıktıları
    oran = None
    for ad in ("cnn", "zaman", "poz"):
        klasor = os.path.join(a.artifacts, ad)
        if not os.path.isdir(klasor):
            print(f"{ad}: {klasor} yok, atlandı")
            continue
        f = tanima.oturum(f"onnx/{ad}.onnx")
        q = tanima.oturum(f"onnx/{ad}.onnx", klasor)
        ornekler = sorted(glob.glob(f"kalibrasyon/{ad}/*.npz"))[:16]
        if ad == "poz":
            oran = poz_karsilastir(f, q, ornekler)
            continue
        b = [kosinus(f.run(None, girdiler(d, f))[0], q.run(None, girdiler(d, f))[0]) for d in ornekler]
        print(f"{ad}: kart ile float benzerliği (kosinüs) ortalama {np.mean(b):.4f}, en düşük {np.min(b):.4f}")
    if oran is not None and (abs(oran[0] / tanima.KART_GUVEN_EGIM - 1) > 0.2 or abs(oran[1] - tanima.KART_GUVEN_KAYMA) > 0.05):
        print("UYARI: kartın güven dönüşümü farklı çıktı; tanima.py'deki KART_GUVEN_EGIM ve KART_GUVEN_KAYMA güncellenmeli")

    # 2) Videolar: float ve kart zinciri yan yana
    if a.videolar:
        videolar = ortak.videolari_listele(a.videolar)
        fl = tanima.Tanici("onnx")
        kt = tanima.Tanici("onnx", a.artifacts)
        dogru = {"float": 0, "kart": 0}
        ayni = 0
        for kelime, yol in videolar:
            g = KELIMELER.index(kelime)
            p = tanima.video_tani(fl, yol)
            r = tanima.video_tani(kt, yol)
            if fl.goruntu:
                benzerlik = f"CNN benzerliği {np.mean([kosinus(x, y) for x, y in zip(fl.vektorler, kt.vektorler)]):.4f}"
            else:
                fark = np.abs(np.stack(fl.iskeletler) - np.stack(kt.iskeletler))[:, :3 * NOKTA]
                benzerlik = f"iskelet özelliği farkı ortalama {fark.mean():.3f}"
            dogru["float"] += p.argmax() == g
            dogru["kart"] += r.argmax() == g
            ayni += p.argmax() == r.argmax()
            print(f"{kelime}/{yol.name}: float {KELIMELER[p.argmax()]} ({p.max():.2f}), kart {KELIMELER[r.argmax()]} "
                  f"({r.max():.2f}), {benzerlik}", flush=True)
        n = len(videolar)
        print(f"\nDoğruluk  float {dogru['float']}/{n}   kart ({a.artifacts}) {dogru['kart']}/{n}   aynı tahmin {ayni}/{n}")


if __name__ == "__main__":
    main()
