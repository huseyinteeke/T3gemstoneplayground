# kayip_avuc_sure.py — iskelet_takip_avuc: kare başına süreleri, avuç bulucunun çalıştığı ve çalışmadığı karelere
# ayırarak yazar (kartta C7x; faulthandler 60 s'de yığınları yazar).
#   sudo python3 -u deneyler/kayip_avuc_sure.py VIDEO [VIDEO ...] [--el-bulucu iskelet_takip_avuc]
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402
except ImportError:
    pass
import argparse
import faulthandler
import time

import numpy as np

import ortak
import tanima


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="+")
    ap.add_argument("--el-bulucu", default="iskelet_takip_avuc", choices=tanima.EL_BULUCULAR)
    ap.add_argument("--artifacts", default="artifacts_16")
    a = ap.parse_args()
    faulthandler.dump_traceback_later(90, exit=False)
    t = tanima.Tanici("onnx", a.artifacts, el_bulucu=a.el_bulucu)
    for yol in a.video:
        kareler, _ = ortak.yuv_kareleri(yol)
        t.sifirla()
        t.sureler.clear()
        satir = []
        for k in kareler:
            Y, UV = ortak.poz_girisi(k)[:2]
            t0 = time.perf_counter()
            t.kare(Y, UV)
            satir.append((time.perf_counter() - t0) * 1000)
        s = np.array(t.sureler)                     # iskelet(+avuç), el, kare, el A53, avuç
        av = s[:, 4] > 0
        satir = np.array(satir)
        print(f"{_Path(yol).name}: {len(s)} kare, avuç {av.sum()} karede")
        print(f"   avuçsuz kareler: kare {satir[~av].mean():.0f} ms (iskelet {s[~av, 0].mean():.0f}, el {s[~av, 1].mean():.0f})")
        if av.any():
            print(f"   avuçlu kareler : kare {satir[av].mean():.0f} ms (iskelet+avuç {s[av, 0].mean():.0f}, "
                  f"avuç {s[av, 4].mean():.0f}, el {s[av, 1].mean():.0f}); en yavaş {satir[av].max():.0f} ms")
        print(f"   toplam {satir.sum() / 1000:.2f} s -> {len(s) / (satir.sum() / 1000):.1f} kare/s", flush=True)


if __name__ == "__main__":
    main()
