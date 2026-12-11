# avuc_emule.py — avuç bulucunun derlemelerini (artifacts_16/avuc*, derle.py) PC'de TIDL taklidiyle float ONNX'e
# karşı dener (TI ortamında: source ~/ti_ortam.sh). Taklit bu modelde yavaş: birkaç kare yeter.
# Kullanım:  python3 derleme/avuc_emule.py avuc_c [--kare 3]
#   ham çıktılarda en büyük fark, çözülmüş avuçlar (el_bulucu.coz): sayı, skor ve kutu farkı (640 px)
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import yollar  # noqa: F401,E402
import argparse
import glob
import time

import numpy as np

import el_bulucu
import tanima
from avuc_hazirla import avuc_ham

KAYNAK = {"avuc": "avuc", "avuc_a": "avuc", "avuc_c": "avuc_c", "avuc_c16": "avuc_c", "avuc_d": "avuc_d"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("derleme", help="artifacts_16 altındaki klasör: avuc, avuc_a, avuc_c, avuc_c16")
    ap.add_argument("--kare", type=int, default=3, help="0: bütün kalibrasyon kareleri")
    ap.add_argument("--kok", default="artifacts_16", help="derleme klasörünün kökü (8 bit avuc_d: artifacts)")
    a = ap.parse_args()
    model = f"onnx/{KAYNAK[a.derleme]}.onnx"
    f = tanima.oturum(model)
    q = tanima.oturum(model, f"{a.kok}/{a.derleme}")
    kucult = f.get_inputs()[0].shape[-1] == 192          # avuc_d: küçültme modelin dışında
    ornekler = sorted(glob.glob("kalibrasyon/avuc/*.npz"))
    secim = ornekler if a.kare <= 0 else ornekler[::max(1, len(ornekler) // a.kare)][:a.kare]
    bulunan = toplam = fazla = 0
    merkez, skor = [], []
    for yol in secim:
        d = np.load(yol)
        g = {"y": d["y"], "uv": d["uv"]}
        if kucult:
            g["y"], g["uv"] = el_bulucu.avuc_girisi_192(d["y"], d["uv"])
        t = time.time()
        cq = q.run(None, g)
        sure = time.time() - t
        cf = f.run(None, g)
        ham = max(float(np.abs(x - y).max()) for x, y in zip(cf, cq))
        tf, tq = el_bulucu.coz(*avuc_ham(cf)), el_bulucu.coz(*avuc_ham(cq))
        satir = f"{_Path(yol).name}: taklit {sure:.1f} s; ham çıktı farkı {ham:.3f}; avuç float {len(tf)}, kart {len(tq)}"
        kq = [np.asarray(el_bulucu.tespit_kutusu(y)) for y in tq]
        kullanildi = set()
        for x in tf:                       # float'ın her avucu için kartın en yakın avucu (kutu kenarının yarısı içinde)
            kf = np.asarray(el_bulucu.tespit_kutusu(x))
            toplam += 1
            d = [np.hypot(*(kf[:2] - k[:2])) if j not in kullanildi else np.inf for j, k in enumerate(kq)]
            if d and min(d) < 0.5 * kf[2]:
                j = int(np.argmin(d)); kullanildi.add(j); bulunan += 1
                merkez.append(d[j]); skor.append(x[0] - tq[j][0])
                satir += f"; skor {x[0]:.3f}/{tq[j][0]:.3f}, merkez farkı {d[j]:.1f} px"
            else:
                satir += f"; skor {x[0]:.3f}/kayıp"
        fazla += len(kq) - len(kullanildi)
        print(satir, flush=True)
    print(f"\n{a.derleme}: {len(secim)} kare; float'ın {toplam} avucunun {bulunan}'i bulundu, {fazla} fazla avuç; "
          f"merkez farkı ort {np.mean(merkez) if merkez else 0:.1f} px (en çok {max(merkez) if merkez else 0:.1f}), "
          f"skor düşüşü ort {np.mean(skor) if skor else 0:.3f}")


if __name__ == "__main__":
    main()
