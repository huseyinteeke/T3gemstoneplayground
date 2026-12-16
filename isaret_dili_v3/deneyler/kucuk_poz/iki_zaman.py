"""İki zaman modelini aynı özelliklerle karşılaştırır (iskelet ve el bir kez çalışır).

Kullanım (isaret_dili_v3/ içinde):
    python3 deneyler/kucuk_poz/iki_zaman.py <yeni_zaman.onnx> <video klasörü> [kart_tani.py seçenekleri]
Video klasörü: <kelime>/<video>.mp4. Kartta iskelet ve el modeli C7x'te, yeni zaman modeli A53'te float çalışır.
"""
import collections
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KOK), str(KOK / "kart"), str(KOK / "cekirdek")]
import yollar  # noqa: F401,E402
import kart_tani  # noqa: E402
import tanima  # noqa: E402
from ortak import KELIMELER  # noqa: E402

yeni = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
sys.argv = ["kart_tani.py"] + sys.argv[2:]
asil = tanima.Tanici.olasiliklar
kayit = []


def iki(self, son=False):
    p = asil(self, son)
    z, self.zaman = self.zaman, yeni
    q = asil(self, son)
    self.zaman = z
    kayit.append((p, q))
    return p


tanima.Tanici.olasiliklar = iki
gercek = []
ileti = print


def yakala(*a, **k):
    s = " ".join(str(x) for x in a)
    if s[:2] in ("✓ ", "✗ ") and "/" in s and "okunamadı" not in s:
        gercek.append(s[2:].split("/")[0])
    ileti(*a, **k)


kart_tani.print = yakala
kart_tani.main()
assert len(gercek) == len(kayit), (len(gercek), len(kayit))
sonuc = collections.defaultdict(lambda: [0, 0])
for g, cift in zip(gercek, kayit):
    for ad, o in zip(("karttaki", "yeni"), cift):
        a = sonuc[(ad, "isaret_yok" if g == "isaret_yok" else "kelime")]
        a[0] += int(KELIMELER[int(np.argmax(o))] == g)
        a[1] += 1
if os.environ.get("IKI_KAYIT"):     # klip başına olasılıklar: sonradan kayma / topluluk denemek için
    np.savez(os.environ["IKI_KAYIT"], gercek=np.array(gercek), karttaki=np.stack([c[0] for c in kayit]),
             yeni=np.stack([c[1] for c in kayit]))
for k in sorted(sonuc):
    ileti("SONUC", *k, f"{sonuc[k][0]}/{sonuc[k][1]}")
