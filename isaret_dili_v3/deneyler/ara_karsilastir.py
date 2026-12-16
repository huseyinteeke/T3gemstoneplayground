# ara_karsilastir.py — bir ONNX modelinin TIDL derlemesini kartta float (A53, ONNX Runtime) ile aynı girişte
# karşılaştırır. Avuç bulucunun kartta yanlış sonuç veren katmanını bulmak için: WSL modeli ara noktalarda keser
# (onnx/avuc_kes/<ad>.onnx, artifacts_16/avuc_kes/<ad>/), bu betik her kesiti dener; float'tan ilk ayrılan kesit
# hatalı katmanı gösterir. Giriş avuç bulucunun girişi (y, uv), videodan ortak.poz_girisi ile; modelin y girişi
# 192x192 ise (avuc_d, avuc_kes_d: küçültme dışarıda) el_bulucu.avuc_girisi_192 ile küçültülür.
#
#   sudo python3 deneyler/ara_karsilastir.py VIDEO --kesitler onnx/avuc_kes --artifacts artifacts_16/avuc_kes [--kare 3]
#
# Her kesit ayrı bir alt süreçte çalışır: biri hata verirse diğerleri sürer. Takılırsa 60 s sonra uyarı yazar
# (kill -9 kullanma; kartı tüm kablolarını çıkarıp aç). debug_level hep 0: 3, kartta C7x'i kilitledi.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402
except ImportError:
    pass

import argparse
import glob
import os
import subprocess
import sys
import threading
import time

import numpy as np


def tek(a):
    import ortak
    from tanima import oturum
    kareler, _ = ortak.yuv_kareleri(a.video)
    sec = np.linspace(len(kareler) * 0.3, len(kareler) * 0.7, a.kare).round().astype(int)
    girdiler = [ortak.poz_girisi(kareler[i])[:2] for i in sec]
    ref = oturum(a.onnx, None)
    if ref.get_inputs()[0].shape[-1] == 192:          # avuc_d / avuc_kes_d: küçültme modelin dışında
        from el_bulucu import avuc_girisi_192
        girdiler = [avuc_girisi_192(Y, UV) for Y, UV in girdiler]
    s = oturum(a.onnx, a.tek, cekirdek=2)
    bekci = threading.Timer(60, lambda: print("UYARI: 60 s'dir dönmedi, TAKILIYOR", flush=True))
    bekci.daemon = True
    bekci.start()
    adlar = [o.name for o in ref.get_outputs()]
    sonuc = {n: [] for n in adlar}
    sure = []
    for Y, UV in girdiler:
        t = time.perf_counter()
        c = s.run(None, {"y": Y, "uv": UV})
        sure.append((time.perf_counter() - t) * 1000)
        bekci.cancel()
        r = ref.run(None, {"y": Y, "uv": UV})
        for n, x, y in zip(adlar, c, r):
            x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
            if x.shape != y.shape:
                sonuc[n].append((np.nan, np.nan, f"şekil farklı {x.shape} {y.shape}"))
                continue
            gor = np.abs(x - y).max() / max(np.abs(y).max(), 1e-9)          # en büyük fark / en büyük değer
            kor = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
            sonuc[n].append((gor, kor, ""))
    for n, v in sonuc.items():
        g = np.array([x[0] for x in v])
        k = np.array([x[1] for x in v])
        print(f"  {n}: göreli fark en çok {np.nanmax(g):.3f}, korelasyon en az {np.nanmin(k):.4f} {v[0][2]}")
    print(f"  süre ortalama {np.mean(sure[1:] or sure):.1f} ms")


def main():
    ap = argparse.ArgumentParser(description="TIDL derlemesini kartta float ile karşılaştırır (kesit kesit)")
    ap.add_argument("video")
    ap.add_argument("--kesitler", default="onnx/avuc_kes", help="kesit ONNX'lerinin klasörü")
    ap.add_argument("--artifacts", default="artifacts_16/avuc_kes", help="her kesitin derlemesi: <klasör>/<ad>/")
    ap.add_argument("--kare", type=int, default=3)
    ap.add_argument("--onnx", help=argparse.SUPPRESS)
    ap.add_argument("--tek", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.tek:
        return tek(a)
    for o in sorted(glob.glob(os.path.join(a.kesitler, "*.onnx"))):
        ad = os.path.splitext(os.path.basename(o))[0]
        art = os.path.join(a.artifacts, ad)
        print(f"=== {ad}", flush=True)
        if not os.path.isdir(art):
            print("  derleme yok")
            continue
        p = subprocess.run([sys.executable, __file__, a.video, "--onnx", o, "--tek", art, "--kare", str(a.kare)],
                           capture_output=True, text=True)
        satir = [x for x in (p.stdout + p.stderr).splitlines()
                 if x.startswith("  ") or "UYARI" in x or "Error" in x or "rror:" in x]
        print("\n".join(satir) or f"  çıkış {p.returncode}", flush=True)


if __name__ == "__main__":
    main()
