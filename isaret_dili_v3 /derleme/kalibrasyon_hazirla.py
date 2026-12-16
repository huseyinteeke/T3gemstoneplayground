# kalibrasyon_hazirla.py — TIDL derleyicisinin nicemleme ölçeklerini bulması için gerçek örnekler hazırlar.
# Kullanım:  python derleme/kalibrasyon_hazirla.py <video klasörü> [<özellik klasörü>] [--yalniz-zaman]
#   poz ve el örnekleri videolardan (eğitim işaretçileri) hazırlanır; zaman örnekleri özellik klasöründen
#   (eğitim havuzunun pencereleri; özellik klasörü verilmezse zaman atlanır). --yalniz-zaman: yalnız zaman
#   örnekleri (yeniden eğitilen zaman modeli için; poz ve el örnekleri değişmez).
# Çıktı:     kalibrasyon/poz/*.npz   (y, uv: iskelet modelinin 640x640 NV12 girişi, 16 adet, 16 işaretçi)
#            kalibrasyon/el/*.npz    (y, uv ve kırpma ağırlıkları: el modelinin girişi, 50 adet; yarısı devrik
#                                     kırpma (90° / 270°): iki dalın da aralığı ölçülsün)
#            kalibrasyon/el_kirpik/*.npz (aynı ellerin A53'te kırpılmışı: v2'nin el modeli girişi; yalnız kartta
#                                     iki kırpma yolunun hızını karşılaştırmak için, derle.py ... el_kirpik)
#            kalibrasyon/zaman/*.npz (iskelet, el: 32 karelik pencereler, 50 adet)
#            Avuç bulucu: python derleme/kalibrasyon_hazirla.py <video klasörü> --avuc -> kalibrasyon/avuc/*.npz (y, uv; 24 adet)
# Ayrılmış test işaretçileri (AUTSL test bölümü) kullanılmaz.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import csv
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort

import ortak

yalniz_zaman = "--yalniz-zaman" in sys.argv


def avuc_kalibrasyon(veri, adet=24):
    """Avuç bulucunun (onnx/avuc.onnx) örnekleri: iskelet modelinin 640x640 NV12 girişi; eğitim işaretçilerinin
    rastgele kareleri, yarısı kartın kamerası gibi kırpılmış (görüntünün üstteki %62'si: dirsekler kadraj dışında).
    veri: secim.csv'li AUTSL klasörü ya da <kelime>/<video> klasörü (test_ ile başlayan videolar atlanır)."""
    rng = np.random.default_rng(2)
    if os.path.exists(os.path.join(veri, "secim.csv")):
        videolar = [os.path.join(veri, s["bolum"], s["klip"] + "_color.mp4")
                    for s in csv.DictReader(open(os.path.join(veri, "secim.csv"), encoding="utf-8"))
                    if s["bolum"] != "test" and s["etiket"] != ortak.ISARET_YOK]
    else:
        videolar = [str(v) for _, v in ortak.videolari_listele(veri) if not v.name.startswith("test_")]
    shutil.rmtree("kalibrasyon/avuc", ignore_errors=True)
    os.makedirs("kalibrasyon/avuc")
    for j, i in enumerate(rng.permutation(len(videolar))[:adet]):
        kareler, _ = ortak.yuv_kareleri(videolar[i])
        y, u, v = kareler[int(rng.integers(len(kareler)))]
        if j % 2:
            h = int(y.shape[0] * 0.62) // 4 * 4
            y, u, v = y[:h], u[:h // 2], v[:h // 2]
        Y, UV, _ = ortak.poz_girisi((y, u, v))
        np.savez(f"kalibrasyon/avuc/{j:03d}.npz", y=Y, uv=UV)
    print(f"avuc {adet}")


if "--avuc" in sys.argv:
    avuc_kalibrasyon([x for x in sys.argv[1:] if not x.startswith("--")][0])
    sys.exit(0)
argumanlar = [x for x in sys.argv[1:] if x != "--yalniz-zaman"]
veri = argumanlar[0]
ozellik = argumanlar[1] if len(argumanlar) > 1 else None
if yalniz_zaman and not ozellik:
    raise SystemExit("--yalniz-zaman için özellik klasörü gerekli")
rng = np.random.default_rng(0)
satirlar = [s for s in csv.DictReader(open(os.path.join(veri, "secim.csv"), encoding="utf-8"))
            if s["bolum"] != "test" and s["etiket"] != ortak.ISARET_YOK]
isaretciler = {}
for i in rng.permutation(len(satirlar)):
    s = satirlar[i]
    isaretciler.setdefault(ortak.isaretci_adi(s["klip"]), []).append(s)
sira = sorted(isaretciler)
rng.shuffle(sira)
print(f"{len(sira)} eğitim işaretçisi")

for alt in () if yalniz_zaman else ("poz", "el", "el_kirpik"):
    shutil.rmtree(f"kalibrasyon/{alt}", ignore_errors=True)
    os.makedirs(f"kalibrasyon/{alt}")
poz = None if yalniz_zaman else ort.InferenceSession("onnx/poz.onnx", providers=["CPUExecutionProvider"])
gir = ortak.ElKirpmaGirdileri()
el_sayi = [0, 0]                                  # devrik 0 / 1
j = 0
for tur in range(0 if yalniz_zaman else 40):      # işaretçiler arasında dönerek
    for isaretci in sira:
        if j >= 16 and min(el_sayi) >= 25:
            break
        liste = isaretciler[isaretci]
        s = liste[tur % len(liste)]
        kareler, _ = ortak.yuv_kareleri(os.path.join(veri, s["bolum"], s["klip"] + "_color.mp4"))
        yuv = kareler[int(rng.integers(len(kareler)))]
        Y, UV, _ = ortak.poz_girisi(yuv)
        if j < 16:
            np.savez(f"kalibrasyon/poz/{j:03d}.npz", y=Y, uv=UV)
            j += 1
        kisi = ortak.kisi_sec(poz.run(None, {"y": Y, "uv": UV})[0])
        if kisi is None:
            continue
        for kutu in ortak.el_kutulari(ortak.ham_noktalar(kisi, 1.0)[0]):
            if kutu is None:
                continue
            m = ortak.el_kirpma(kutu)
            if el_sayi[m["devrik"]] >= 25:
                continue
            np.savez_compressed(f"kalibrasyon/el/{sum(el_sayi):03d}.npz", y=Y, uv=UV, **gir(m))
            y, uv = ortak.el_kirp_a53(Y[0, 0], UV[0], kutu)
            np.savez_compressed(f"kalibrasyon/el_kirpik/{sum(el_sayi):03d}.npz", y=y[None, None], uv=uv[None])
            el_sayi[m["devrik"]] += 1
            break                                  # kare başına bir el: çeşitlilik
    else:
        continue
    break
if not yalniz_zaman:
    print(f"poz {j}, el {sum(el_sayi)} (devrik olmayan {el_sayi[0]}, devrik {el_sayi[1]})")

if ozellik:
    import egit
    shutil.rmtree("kalibrasyon/zaman", ignore_errors=True)
    os.makedirs("kalibrasyon/zaman")
    # el kırpma türü ve "el var" eşiği eğitilmiş modelin ayarından (zaman_modeli.pt): kalibrasyon kartın göreceği
    # özelliklerle aynı olsun
    import torch
    ayar = torch.load("zaman_modeli.pt", weights_only=False)["ayar"] if os.path.exists("zaman_modeli.pt") else {}
    el_turu = ayar.get("el") or "q90"
    print(f"zaman örnekleri: el kırpması {el_turu}, el var eşiği {ayar.get('el_var_esik', ortak.EL_VAR_ESIK)}")
    klipler = [k for k in egit.veri_yukle(ozellik, el_turu, 15, ayar.get("el_var_esik"))
               if k["bolum"] != "test"]   # kelimeler ve "işaret yok" klipleri
    secim = [klipler[i] for i in np.random.default_rng(1).permutation(len(klipler))[:50]]   # poz/el'den bağımsız
    for i, k in enumerate(secim):
        b = ortak.orta_baslangic(len(k["iskelet"]))
        np.savez(f"kalibrasyon/zaman/{i:03d}.npz", iskelet=ortak.pencere_al(k["iskelet"], b)[None],
                 el=ortak.pencere_al(k["el"], b)[None])
    print(f"zaman {len(secim)}")
