# poz_avuc_dene.py — iskelet modeli (poz) ve avuç bulucu (avuc_d) aynı süreçte art arda çalışınca kartta
# takılıyor mu, takılıyorsa hangi adımda: her adımı çağrıdan ÖNCE ve SONRA satır satır yazar (çıktı
# arabelleksiz). tanima.Tanici'nin "iskelet_takip_avuc" yolu 11 Aralık'ta kartta takıldı (iskelet_takip sorunsuz).
#
#   sudo python3 -u deneyler/poz_avuc_dene.py VIDEO --avuc-cekirdek 2 [--kare 10] [--is-parcacigi]
#
# --avuc-cekirdek 2: avuç iskeletle aynı çekirdekte (C7x_2, Tanici'deki gibi); 1: el modelinin çekirdeğinde (C7x_1).
# --is-parcacigi: çağrılar Tanici'deki gibi ayrı bir iş parçacığından (ThreadPoolExecutor) yapılır.
# Takılırsa 60 s sonra uyarı yazar. kill -9 kullanma; düzelmezse kartı tüm kablolarını çıkarıp aç.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402
except ImportError:
    pass

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def yaz(*m):
    print(time.strftime("%H:%M:%S"), *m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--kare", type=int, default=10)
    ap.add_argument("--avuc-cekirdek", type=int, default=2, choices=(1, 2))
    ap.add_argument("--is-parcacigi", action="store_true")
    ap.add_argument("--poz-art", default="artifacts_16/poz")
    ap.add_argument("--avuc-art", default="artifacts_16/avuc_d")
    a = ap.parse_args()

    import ortak
    import el_bulucu as eb
    from tanima import oturum

    kareler, _ = ortak.yuv_kareleri(a.video)
    sec = np.linspace(0, len(kareler) - 1, a.kare).round().astype(int)
    yaz("poz oturumu (C7x_2) açılıyor")
    poz = oturum("onnx/poz.onnx", a.poz_art, cekirdek=2)
    yaz(f"avuc_d oturumu (C7x_{a.avuc_cekirdek}) açılıyor")
    avuc = oturum("onnx/avuc_d.onnx", a.avuc_art, cekirdek=a.avuc_cekirdek)
    yaz("oturumlar açık")

    bekci = [None]

    def kur():
        if bekci[0]:
            bekci[0].cancel()
        bekci[0] = threading.Timer(60, lambda: yaz("UYARI: 60 s'dir dönmedi, TAKILIYOR"))
        bekci[0].daemon = True
        bekci[0].start()

    havuz = ThreadPoolExecutor(1) if a.is_parcacigi else None

    def cagir(s, girdi):
        if havuz:
            return havuz.submit(s.run, None, girdi).result()
        return s.run(None, girdi)

    for i in sec:
        Y, UV = ortak.poz_girisi(kareler[i])[:2]
        kur()
        yaz(f"kare {i}: poz başlıyor")
        t = time.perf_counter()
        cagir(poz, {"y": Y, "uv": UV})
        yaz(f"kare {i}: poz bitti {1000 * (time.perf_counter() - t):.1f} ms")
        y, uv = eb.avuc_girisi_192(Y, UV)
        yaz(f"kare {i}: avuç girişi hazır {y.shape} {uv.shape}; avuç başlıyor")
        t = time.perf_counter()
        cagir(avuc, {"y": y, "uv": uv})
        yaz(f"kare {i}: avuç bitti {1000 * (time.perf_counter() - t):.1f} ms")
    if bekci[0]:
        bekci[0].cancel()
    yaz("TAMAM: takılma yok")


if __name__ == "__main__":
    main()
