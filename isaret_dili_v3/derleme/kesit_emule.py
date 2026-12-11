# kesit_emule.py — avuç bulucunun kesitlerini (avuc_kes.py, derle.py artifacts_16 16 avuc_kes/<ad>) PC'de TIDL
# taklidiyle float ONNX'e karşı dener; kartın deneyler/ara_karsilastir.py'si ile aynı ölçütler: göreli fark (en büyük
# fark / float'ın en büyük mutlak değeri) ve korelasyon. Taklitte bozulan kesit kartla ilgisiz bir sorundur.
# Kullanım (TI ortamında):  python3 derleme/kesit_emule.py [--kare 3] [--kesitler onnx/avuc_kes]
#                           [--artifacts artifacts_16/avuc_kes] [kesit adları ...]
#   y girişi 192x192 olan kesitlerde (avuc_kes_d) kalibrasyon kareleri el_bulucu.avuc_girisi_192 ile küçültülür.
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import yollar  # noqa: F401,E402
import argparse
import glob
import os

import numpy as np

import tanima
from el_bulucu import avuc_girisi_192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adlar", nargs="*", help="kesit adları (verilmezse hepsi)")
    ap.add_argument("--kare", type=int, default=3)
    ap.add_argument("--kesitler", default="onnx/avuc_kes")
    ap.add_argument("--artifacts", default="artifacts_16/avuc_kes")
    a = ap.parse_args()
    adlar = a.adlar or sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(a.kesitler, "*.onnx")))
    ornekler = sorted(glob.glob("kalibrasyon/avuc/*.npz"))
    secim = ornekler[::max(1, len(ornekler) // a.kare)][:a.kare]
    for ad in adlar:
        model = os.path.join(a.kesitler, ad + ".onnx")
        f = tanima.oturum(model)
        q = tanima.oturum(model, os.path.join(a.artifacts, ad))
        kucult = f.get_inputs()[0].shape[-1] == 192
        cikis = [o.name for o in f.get_outputs()]
        gor = {c: [] for c in cikis}
        kor = {c: [] for c in cikis}
        for yol in secim:
            d = np.load(yol)
            g = {"y": d["y"], "uv": d["uv"]}
            if kucult:
                g["y"], g["uv"] = avuc_girisi_192(d["y"], d["uv"])
            for c, x, y in zip(cikis, q.run(None, g), f.run(None, g)):
                x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
                gor[c].append(np.abs(x - y).max() / max(np.abs(y).max(), 1e-9))
                kor[c].append(np.corrcoef(x, y)[0, 1])
        for c in cikis:
            print(f"{ad:<16} {c[-40:]:<40} göreli fark {np.max(gor[c]):.4f}  korelasyon en az {np.min(kor[c]):.5f}",
                  flush=True)


if __name__ == "__main__":
    main()
