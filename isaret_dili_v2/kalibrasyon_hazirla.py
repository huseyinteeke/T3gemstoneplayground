# kalibrasyon_hazirla.py — TIDL derleyicisinin nicemleme ölçeklerini bulması için gerçek örnekler hazırlar.
# Kullanım:  python kalibrasyon_hazirla.py <veri klasörü> <özellik klasörü>
# Çıktı (son model, ozellik_cikar.py'nin varsayılan özellikleriyle):
#            kalibrasyon/zaman/*.npz (iskelet, el: 16 karelik pencereler, 50 adet)
#            kalibrasyon/el/*.npz    (y, uv: el modelinin 224x224 NV12 girişi, bilekten kırpma, 50 adet)
#            kalibrasyon/poz/*.npz   (y, uv: iskelet modelinin 640x640 NV12 girişi, 16 adet)
#            Görüntü deneylerinin özellikleriyle (--cnn): kalibrasyon/zaman (cnn, iskelet) ve kalibrasyon/cnn.
# Örnekler eğitim havuzundan, farklı işaretçilerden seçilir; ayrılmış test klipleri kullanılmaz.

import json
import os
import shutil
import sys

import numpy as np

import egit
import ortak

veri, ozellik = sys.argv[1], sys.argv[2]
haric = set(json.load(open("haric.json"))) if os.path.exists("haric.json") else set()
klipler = [k for k in egit.veri_yukle(ozellik, haric) if not egit.test_mi(k)]
v3 = "fazlar" in klipler[0]                 # iskelet + el (son model)
rng = np.random.default_rng(0)

# İşaretçi başına en çok bir klip
secim, gorulen = [], set()
for i in rng.permutation(len(klipler)):
    k = klipler[i]
    if k["grup"] not in gorulen:
        secim.append(k)
        gorulen.add(k["grup"])
print(f"{len(secim)} farklı işaretçiden klip seçildi")

# İskelet modelinin örnekleri eğitime bağlı değildir: varsa korunur (derlenmiş iskelet modeli onlarla eşleşir)
poz_var = os.path.isdir("kalibrasyon/poz") and len(os.listdir("kalibrasyon/poz")) >= 12
for alt in ("zaman",) + (("el",) if v3 else ("cnn",)) + (() if poz_var else ("poz",)):
    shutil.rmtree(f"kalibrasyon/{alt}", ignore_errors=True)
    os.makedirs(f"kalibrasyon/{alt}")

# zaman: orta pencere (v3: çift kareler fazı; görüntü deneyleri: kartın orta kırpması, çeşit 0)
for j, k in enumerate(secim[:50]):
    if v3:
        isk, el = k["fazlar"][0]
        b = ortak.orta_baslangic(len(isk))
        np.savez(f"kalibrasyon/zaman/{j:03d}.npz", iskelet=ortak.pencere_al(isk, b)[None], el=ortak.pencere_al(el, b)[None])
    else:
        T = k["yeni"].shape[1]
        b = ortak.orta_baslangic(T)
        np.savez(f"kalibrasyon/zaman/{j:03d}.npz", cnn=ortak.pencere_al(k["yeni"][0], b)[None],
                 iskelet=ortak.pencere_al(k["iskelet"][:T], b)[None])

# el (v3): elin göründüğü bir kare, kartın kırpması; cnn (görüntü deneyleri) ve poz: videodan kare
j_el = 0
for j, k in enumerate(secim):
    if (j >= 50 and not v3) or (v3 and j_el >= 50 and (poz_var or j >= 16)):
        break
    kareler, _ = ortak.yuv_kareleri(os.path.join(veri, k["dosya"]), ortak.OZELLIK_FPS if v3 else ortak.ESKI_FPS)
    yuv = kareler[int(rng.integers(len(kareler)))]
    if j < 16 and not poz_var:
        Y, UV, _ = ortak.poz_girisi(yuv)
        np.savez(f"kalibrasyon/poz/{j:03d}.npz", y=Y, uv=UV)
    if not v3:
        gh, gw = yuv[0].shape
        y, uv = ortak.nv12_olcekle(yuv, ortak.orta_kare_kutu(gw, gh), ortak.GORUNTU, ortak.GORUNTU)
        np.savez(f"kalibrasyon/cnn/{j:03d}.npz", y=y[None, None], uv=uv[None])
        continue
    if j_el >= 50:
        continue
    d = np.load(os.path.join(ozellik, k["dosya"].replace("/", "__").replace(".mp4", "") + ".npz"))
    aday = np.argwhere(d["el_var"] >= ortak.EL_VAR_ESIK)
    if not len(aday):
        continue
    t, e = aday[int(rng.integers(len(aday)))]
    Y, UV, _ = ortak.poz_girisi(kareler[t])
    y, uv = ortak.el_kirp(Y[0, 0], UV[0], tuple(d["el_kutu"][t, e]))
    np.savez(f"kalibrasyon/el/{j_el:03d}.npz", y=y[None, None], uv=uv[None])
    j_el += 1
print("kalibrasyon/ hazır:", {a: len(os.listdir(f"kalibrasyon/{a}")) for a in os.listdir("kalibrasyon")})
