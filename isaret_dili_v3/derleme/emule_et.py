# emule_et.py — derlenmiş modelleri kartsız, PC'de C7x'i taklit ederek dener (Ubuntu / WSL, TI ortamında).
# Kullanım:  python3 derleme/emule_et.py                              -> artifacts_16/
#            python3 derleme/emule_et.py artifacts_16 --videolar benim_testlerim   -> videolarda float ve kart yan yana
# 1) Kalibrasyon örneklerinde her modelin kart (TIDL) çıktısı float (ONNX) çıktısıyla karşılaştırılır:
#    zaman modeli: aynı karar ve olasılık farkı; el modeli (kırpma dahil): 21 noktanın piksel farkı
#    (224'lük kırpmada), düz ve devrik (90°/270°) kırpmalar ayrı; iskelet modeli: kişi kutusu ve 11 noktanın farkı.
# 2) --videolar: her video float zincirle ve kart zinciriyle tanınır; iki doğruluk ve aynı tahmin sayısı.
# TIDL'in derleme ve taklidi aynı süreçte çalışınca sorun çıkabiliyor: derle.py'den ayrı çalıştır.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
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


def zaman_karsilastir(f, q, ornekler):
    """Zaman modeli: kalibrasyon pencerelerinde (eğitim havuzundan, 50) aynı karar ve olasılık farkı."""
    def olasilik(x):
        e = np.exp(x - x.max())
        return e / e.sum()
    fz = [f.run(None, girdiler(d, f))[0][0] for d in ornekler]
    qz = [q.run(None, girdiler(d, f))[0][0] for d in ornekler]
    ayni = sum(a.argmax() == b.argmax() for a, b in zip(fz, qz))
    fark = [np.abs(olasilik(a) - olasilik(b)).max() for a, b in zip(fz, qz)]
    kos = [kosinus(a, b) for a, b in zip(fz, qz)]
    print(f"zaman: kart ile float aynı karar {ayni}/{len(fz)}; en yüksek olasılık farkı ortalama {np.mean(fark):.4f}, "
          f"en büyük {np.max(fark):.4f}; logit kosinüsü ortalama {np.mean(kos):.4f}")
    print(f"       float logit aralığı {np.min(fz):.2f} .. {np.max(fz):.2f}; en büyük logit farkı "
          f"{max(np.abs(a - b).max() for a, b in zip(fz, qz)):.3f}")


def girdiler(dosya, oturum):
    """Kalibrasyon örneğinden modelin girişleri."""
    d = np.load(dosya)
    return {g.name: d[g.name] for g in oturum.get_inputs()}


def el_ciktisi(s, g):
    n, v = sorted(s.run(None, g), key=lambda x: -x.size)
    return n.reshape(21, 3), float(np.ravel(v)[0])


def el_karsilastir(f, q, ornekler):
    """El modeli (kırpma + MediaPipe): float ile kartın noktaları. Devrik kırpmalar ayrı sayılır."""
    fark, vf_, vq_ = {0: [], 1: []}, [], []
    for dosya in ornekler:
        g = girdiler(dosya, f)
        devrik = int(g["sec"][0, 0, ortak.EL:].any())
        nf, vf = el_ciktisi(f, g)
        nq, vq = el_ciktisi(q, g)
        vf_.append(vf)
        vq_.append(vq)
        if vf >= ortak.EL_VAR_ESIK:
            fark[devrik].append(np.linalg.norm(nf[:, :2] - nq[:, :2], axis=1).mean())
    for dv, ad in ((0, "düz (0°/180°)"), (1, "devrik (90°/270°)")):
        if fark[dv]:
            print(f"el: {ad} kırpma, {len(fark[dv])} el: nokta farkı ortalama {np.mean(fark[dv]):.2f} px, "
                  f"en kötü örnekte {np.max(fark[dv]):.2f} px (224'lük kırpmada)")
    vf_, vq_ = np.array(vf_), np.array(vq_)
    esik = ortak.EL_VAR_ESIK
    # Kartta "el var" çıktısı 0,04-0,81 aralığında doyar (v2'nin el modelinde de böyle); yalnız eşikle kullanılır.
    print(f"el: 'el var' kararı ({esik} eşiği) float ile aynı {int(((vf_ >= esik) == (vq_ >= esik)).sum())}/{len(vf_)}; "
          f"kartın çıktı aralığı {vq_.min():.2f}-{vq_.max():.2f} (float {vf_.min():.2f}-{vf_.max():.2f})")


def poz_karsilastir(f, q, ornekler):
    """İskelet modeli: float ile kartın seçtiği kişi ve noktaları. Kartın nokta güveni float logit'ine
    logit(g) = eğim * logit + kayma ile bağlıdır; eğim ve kayma burada ölçülür (tanima.py'deki değerlerle
    karşılaştırılır)."""
    kutu_fark, nokta_fark, logitler, kart_g, kisi = [], [], [], [], [0, 0]
    for dosya in ornekler:
        g = girdiler(dosya, f)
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
    ap.add_argument("--modeller", default="zaman,el,poz", help="karşılaştırılacak modeller (virgülle)")
    ap.add_argument("--onbellek", default=None, help="--videolar: kart zincirinin model çıktılarını sakla/kullan")
    a = ap.parse_args()
    if not os.environ.get("TIDL_TOOLS_PATH"):
        raise SystemExit("TI ortamı yok: önce source ~/ti_ortam.sh")

    # 1) Model çıktıları
    oran = None
    for ad in a.modeller.split(","):
        klasor = os.path.join(a.artifacts, ad)
        if not os.path.isdir(klasor):
            print(f"{ad}: {klasor} yok, atlandı")
            continue
        f = tanima.oturum(f"onnx/{ad}.onnx")
        q = tanima.oturum(f"onnx/{ad}.onnx", klasor)
        ornekler = sorted(glob.glob(f"kalibrasyon/{ad}/*.npz"))
        if ad == "poz":
            oran = poz_karsilastir(f, q, ornekler[:16])
        elif ad == "el":
            el_karsilastir(f, q, ornekler)
        else:
            zaman_karsilastir(f, q, ornekler)
    if oran is not None and (abs(oran[0] / tanima.KART_GUVEN_EGIM - 1) > 0.2 or abs(oran[1] - tanima.KART_GUVEN_KAYMA) > 0.05):
        print("UYARI: kartın güven dönüşümü farklı çıktı; tanima.py'deki KART_GUVEN_EGIM ve KART_GUVEN_KAYMA güncellenmeli")

    # 2) Videolar: float ve kart zinciri yan yana
    if a.videolar:
        videolar = ortak.videolari_listele(a.videolar)
        fl = tanima.Tanici("onnx")
        kt = tanima.Tanici("onnx", a.artifacts, onbellek=a.onbellek)
        dogru = {"float": 0, "kart": 0}
        ayni = 0
        for kelime, yol in videolar:
            g = KELIMELER.index(kelime)
            p = tanima.video_tani(fl, yol)
            r = tanima.video_tani(kt, yol)
            kt.onbellek_kaydet()
            isk = np.abs(np.stack(fl.iskeletler) - np.stack(kt.iskeletler))[:, :3 * NOKTA].mean()
            el = np.abs(np.stack(fl.el_ozellikleri) - np.stack(kt.el_ozellikleri)).mean() if fl.eller else 0.0
            dogru["float"] += p.argmax() == g
            dogru["kart"] += r.argmax() == g
            ayni += p.argmax() == r.argmax()
            print(f"{kelime}/{yol.name}: float {KELIMELER[p.argmax()]} ({p.max():.2f}), kart {KELIMELER[r.argmax()]} "
                  f"({r.max():.2f}); özellik farkı iskelet {isk:.3f}, el {el:.3f}", flush=True)
        n = len(videolar)
        print(f"\nDoğruluk  float {dogru['float']}/{n}   kart ({a.artifacts}) {dogru['kart']}/{n}   aynı tahmin {ayni}/{n}")


if __name__ == "__main__":
    main()
