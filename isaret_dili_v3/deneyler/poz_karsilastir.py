# poz_karsilastir.py — canlı kareleri (canli_tani.py --kaydet K) float iskelet modeliyle yeniden işler ve karttaki (C7x, 8 bit)
# sonuçla karşılaştırır. Soru: bilek yanlış yerde çıkıyorsa suçlu model mi (float da yanlış) yoksa nicemleme mi
# (float doğru, kart yanlış)? Root gerekmez; float iskelet modeli A53'te kare başına ~8 s sürer.
#   python3 deneyler/poz_karsilastir.py [klasör] [--sinir 40]
# Çıktı: tablo + <klasör>/karsilastirma.jpg (her satırda: kart | float). Kareler yüz içerir, paylaşılmaz.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parents[1]   # proje kökü (canli_kayit/, onnx/)
import ortak  # noqa: E402

AD = {5: "sol omuz", 6: "sag omuz", 7: "sol dirsek", 8: "sag dirsek", 9: "sol bilek", 10: "sag bilek"}
KOL = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6))


def ciz(rgb, nk, renk, etiket):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if nk is not None:
        for a, b in KOL:
            if nk[a, 2] > 0.3 and nk[b, 2] > 0.3:
                cv2.line(bgr, tuple(int(v) for v in nk[a, :2]), tuple(int(v) for v in nk[b, :2]), renk, 2)
        for i, (x, y, g) in enumerate(nk):
            if g > 0.3:
                cv2.circle(bgr, (int(x), int(y)), 4 if i < 5 else 6, renk, -1)
    cv2.putText(bgr, etiket, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", nargs="?", default=str(KOK / "canli_kayit"))
    ap.add_argument("--sinir", type=int, default=40)
    a = ap.parse_args()
    dosyalar = sorted(Path(a.klasor).glob("k*.npz"))[: a.sinir]
    if not dosyalar:
        raise SystemExit(f"{a.klasor}: kayıt yok (canli_tani.py --kaydet 5 ile kaydet)")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    poz = ort.InferenceSession(str(KOK / "onnx" / "poz.onnx"), so, providers=["CPUExecutionProvider"])
    print(f"{len(dosyalar)} kare, float iskelet modeli A53'te (kare başına ~8 s)...", flush=True)
    farklar, gorunen = {i: [] for i in AD}, {i: [[], []] for i in AD}      # i: [kart, float] bilek görünürlüğü
    satirlar = []
    for n, d in enumerate(dosyalar, 1):
        z = np.load(d)
        Y, UV, tidl = z["Y"], z["UV"], z["tidl"]
        tidl = None if np.isnan(tidl).all() else tidl
        cikti = poz.run(None, {"y": Y[None, None], "uv": UV[None]})[0]
        kisi = ortak.kisi_sec(cikti)
        flt = None if kisi is None else ortak.ham_noktalar(kisi, 1.0)[0]
        for i in AD:
            gk = 0.0 if tidl is None else float(tidl[i, 2])
            gf = 0.0 if flt is None else float(flt[i, 2])
            gorunen[i][0].append(gk >= ortak.EL_ESIK)
            gorunen[i][1].append(gf >= ortak.EL_ESIK)
            if gk >= ortak.EL_ESIK and gf >= ortak.EL_ESIK:
                farklar[i].append(float(np.hypot(*(tidl[i, :2] - flt[i, :2]))))
        rgb = np.clip(ortak.nv12_rgb(Y, UV), 0, 255).astype(np.uint8)
        satirlar.append(np.hstack([ciz(rgb, tidl, (0, 200, 255), "kart (C7x, 8 bit)"),
                                   ciz(rgb, flt, (80, 255, 80), "float (A53)")]))
        print(f"  {n}/{len(dosyalar)} {d.name}", flush=True)
    print("\nBilek/dirsek/omuz: C7x ile float görünürlük (güven>=%.2f) ve ortak karelerde konum farkı (piksel, 640'lık girişte)" % ortak.EL_ESIK)
    print(f"{'nokta':<11}{'kart görür':>11}{'float görür':>12}{'ort. fark':>11}{'en büyük':>10}")
    for i, ad in AD.items():
        f = farklar[i]
        print(f"{ad:<11}{np.mean(gorunen[i][0]):>11.0%}{np.mean(gorunen[i][1]):>12.0%}"
              f"{(np.mean(f) if f else float('nan')):>11.1f}{(np.max(f) if f else float('nan')):>10.1f}")
    kucuk = [cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2)) for s in satirlar]
    for j in range(0, len(kucuk), 6):
        cv2.imwrite(str(Path(a.klasor) / f"karsilastirma_{j // 6}.jpg"), np.vstack(kucuk[j:j + 6]))
    print(f"\nGörseller: {a.klasor}/karsilastirma_*.jpg  (sol: kart, sağ: float)")


if __name__ == "__main__":
    main()
