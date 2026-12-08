# vpac_kontrol.py — VPAC ölçekleyicisinin (tiovxmultiscaler) modele verdiği kareyi eğitimdeki taklitle karşılaştırır.
# Özellikle U ve V (renk) düzlemlerinin yer değiştirip değiştirmediğine bakar: ISP denemesinde (isp-renk-test.sh, e)
# ölçekleyici çıkışında kırmızı ile mavi yer değiştirmiş görünüyordu.
#   sudo python3 vpac_kontrol.py
import numpy as np

import tanima
from kart_tani import VpacOlcekleyici, fark

H, W = 752, 1008
yy, xx = np.mgrid[0:H, 0:W]
Y = (40 + 180 * xx / W).astype(np.uint8)
U = np.full((H // 2, W // 2), 70, np.uint8)        # U ve V bilerek çok farklı: yer değiştirirse hemen görünür
V = np.full((H // 2, W // 2), 190, np.uint8)
U[:, : W // 4] = 150
yuv = (Y, U, V)

beklenen = tanima.kartin_girdileri(yuv, False)      # eğitimdeki (numpy) taklit
vpac = VpacOlcekleyici(False)
try:
    g = vpac(yuv)
finally:
    vpac.kapat()
py, puv = g[2], g[3]
ey, euv = beklenen[2], beklenen[3]
print("iskelet y :", "ortalama fark %.2f, en büyük %d, aynı %%%.1f" % fark(py, ey))
print("iskelet uv:", "ortalama fark %.2f, en büyük %d, aynı %%%.1f" % fark(puv, euv))
print("uv ters   :", "ortalama fark %.2f, en büyük %d, aynı %%%.1f" % fark(puv[..., ::-1], euv))
print("VPAC U,V ortalaması:", puv[..., 0].mean().round(1), puv[..., 1].mean().round(1),
      "| beklenen:", euv[..., 0].mean().round(1), euv[..., 1].mean().round(1))
import os
kayit = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vpac_kontrol.npz")
np.savez_compressed(kayit, py=py, puv=puv, ey=ey, euv=euv)
os.chmod(kayit, 0o644)
print("diziler:", kayit)
iyi = fark(puv, euv)[0] < 2
ters = fark(puv[..., ::-1], euv)[0] < 2
print("SONUÇ:", "VPAC doğru (U, V yerinde)" if iyi else "U ve V YER DEĞİŞTİRMİŞ" if ters else "beklenmeyen fark, incelenmeli")
