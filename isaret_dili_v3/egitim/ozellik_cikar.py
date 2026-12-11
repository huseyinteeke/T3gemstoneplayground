# ozellik_cikar.py — her AUTSL klibi için iskelet ve el noktalarını çıkarır (eğitimden önce, bir kez; PC, float).
# Kullanım:  python egitim/ozellik_cikar.py <video klasörü> <çıktı klasörü> [--parca 0/4]
#            <video klasörü>: secim.csv ve train/, val/, test/ (AUTSL'in renkli videoları; autsl_indir.py üretir)
#            --parca i/n: kliplerin yalnız i. parçası (n süreç aynı anda çalıştırılabilir)
# Her klip için <çıktı>/<bölüm>__<klip>.npz yazılır; 15 FPS (OZELLIK_FPS), kart ile aynı kareler:
#   noktalar [T, 11, 3]  iskelet noktaları (orijinal piksel, güven 0..1); kutu [T, 4]; var [T]
#   k640     [T, 11, 3]  aynı noktalar iskelet modelinin 640'lık girişinde (el kırpmaları buradan)
#   el_kutu  [T, 2, 4]   sol ve sağ elin kırpması (merkez x, y, kenar, açı; el yoksa NaN)
#   el_<tür>_noktalar [T, 2, 21, 3], el_<tür>_var [T, 2], el_<tür>_fark [T, 2]   el modelinin çıktısı
#       (el modeli çalışmadıysa var = -1), fark: kırpmanın önkol yönünden kalan açısı (radyan)
#     tür: "q90" = model içi kırpma (90°'lik adımlarla döndürme; v3'ün kartı)
#          "a53" = v2'nin kırpması (tam açıyla döndürme, A53'te numpy; karşılaştırma için)
#          "yok" = döndürmesiz kırpma (karşılaştırma için)
#          "avuc" = iskeletten bağımsız el bulucu (el_bulucu.py, avuç modeli) + model içi kırpma
#          "avuct" = kartın yolu: önce takip (önceki karenin el noktalarından kırpma), el kaybolunca avuç bulucu, o da
#                    yoksa ve dirsek görünüyorsa iskeletten kutu (el_bulucu.el_kutulari_dedektor, el_bulucu_olc.py'de
#                    "takip+avuc+isk": dirsekler kadraj dışındayken de, içindeyken de en çok eli bulan birleşim)
#          "iskt" = avuç bulucusuz: önce takip, el kaybolunca iskelet kutusu (el_bulucu.el_kutulari_iskelet_takip);
#                   varsayılan türlerde yok, yalnız --turler ile
#       el_<tür>_kutu [T, 2, 4]: "avuc"/"avuct"/"iskt" türlerinin kırpması (el yoksa NaN); avuc_sayi [T]: avuç tespiti sayısı
#     "işaret yok" kliplerinde "a53" ve "yok" hesaplanmaz (karşılaştırmalar 20 kelimenin klipleriyle yapılır)
#   --turler q90,avuc,avuct: yalnız bu türler (varsayılan hepsi)
#   --kirp: kartın yakın kamerası gibi kesilmiş kadraj (kart_kadraji; klibe özgü yakınlık 0,60-0,85), kadraj [4] kaydedilir
#   --gpu: iskelet ve avuç modelleri CUDA'da (onnxruntime-gpu; TF32 kapalı: CPU ile fark < 0,001 px), ~6 kat hızlı
#   --el-gpu: (--gpu ile) el modeli de CUDA'da (varsayılan: el modeli CPU'da)
# Kartla aynı: iskelet girişi uzun kenarı 512'ye ölçeklenmiş görüntü (AUTSL'de ölçekleme yok), 640x640 tuvalde.
# El kırpması iskelet girişinden alınır; model içi kırpmanın numpy karşılığı (ortak.el_kirp_model_ici) kullanılır
# (C7x'teki kırpmayla aynı; kart taklidinde fark < 0,02 gri seviye).

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import csv
import os
import sys
import time

import numpy as np
import onnxruntime as ort

import el_bulucu
import ortak
from avuc_hazirla import avuc_ham
from ortak import NOKTA

ESIK = 0.3                  # kişi skoru eşiği
TURLER = ("q90", "a53", "yok", "avuc", "avuct")
AVUC_TURLER = ("avuc", "avuct")
EK_TURLER = ("iskt",)           # varsayılan türlerde yok; --turler ile seçilir


def el_noktalari(el, Y, UV, kutu, tur):
    """Bir elin kırpması + el modeli: (noktalar [21,3], var, fark)."""
    if tur == "a53":
        y, uv = ortak.el_kirp_a53(Y, UV, kutu)
        fark = 0.0
    else:
        m = ortak.el_kirpma(kutu, 90 if tur == "q90" else 0)
        y, uv = ortak.el_kirp_model_ici(Y, UV, m)
        fark = m["fark"]
    n, v = el.run(None, {"y": y[None, None], "uv": uv[None]})
    return n.reshape(21, 3), float(v.ravel()[0]), fark


def iskelet_ve_el(kareler, poz, el, turler=TURLER, avuc=None):
    T = len(kareler)
    d = dict(noktalar=np.zeros((T, NOKTA, 3), np.float32), kutu=np.zeros((T, 4), np.float32),
             var=np.zeros(T, bool), k640=np.zeros((T, NOKTA, 3), np.float32),
             el_kutu=np.full((T, 2, 4), np.nan, np.float32))
    for tur in turler:
        d[f"el_{tur}_noktalar"] = np.zeros((T, 2, 21, 3), np.float32)
        d[f"el_{tur}_var"] = np.full((T, 2), -1.0, np.float32)
        d[f"el_{tur}_fark"] = np.zeros((T, 2), np.float32)
        if tur in AVUC_TURLER:
            d[f"el_{tur}_kutu"] = np.full((T, 2, 4), np.nan, np.float32)
        if tur in EK_TURLER:
            d[f"el_{tur}_kutu"] = np.full((T, 2, 4), np.nan, np.float32)
    eski_turler = [t for t in turler if t not in AVUC_TURLER + EK_TURLER]
    avuc_turler = [t for t in turler if t in AVUC_TURLER]
    iskt = "iskt" in turler
    onceki_i = [None, None]                   # takip ("iskt")
    if avuc_turler:
        d["avuc_sayi"] = np.zeros(T, np.int16)
    onceki = [None, None]                     # takip ("avuct"): önceki karenin el noktaları (640 px)
    for t, yuv in enumerate(kareler):
        Y, UV, olcek = ortak.poz_girisi(yuv)
        tespit = ortak.kisi_sec(poz.run(None, {"y": Y, "uv": UV})[0], ESIK)
        nok = kkutu = None
        if tespit is not None:
            d["noktalar"][t], d["kutu"][t] = ortak.ham_noktalar(tespit, olcek)
            d["var"][t] = True
            d["k640"][t], kkutu = ortak.ham_noktalar(tespit, 1.0)
            nok = d["k640"][t]
        if avuc_turler:
            # kartta da aynı: el bulucu kişiden bağımsız çalışır; iskelet yalnız sol/sağ ve kişi kutusu için
            tespitler = el_bulucu.coz(*avuc_ham(avuc.run(None, {"y": Y, "uv": UV})))
            d["avuc_sayi"][t] = len(tespitler)
            for tur in avuc_turler:
                kutular = el_bulucu.el_kutulari_dedektor(tespitler, nok, kkutu, *(
                    (onceki, True, True) if tur == "avuct" else (None, False, False)))
                for e, kutu in enumerate(kutular):
                    if kutu is None:
                        if tur == "avuct":
                            onceki[e] = None
                        continue
                    d[f"el_{tur}_kutu"][t, e] = kutu
                    n, v, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, "q90")
                    d[f"el_{tur}_noktalar"][t, e], d[f"el_{tur}_var"][t, e], d[f"el_{tur}_fark"][t, e] = n, v, fark
                    if tur == "avuct":
                        onceki[e] = ortak.el_noktalari_giriste(kutu, n) if v >= el_bulucu.TAKIP_ESIK else None
        if iskt:
            for e, kutu in enumerate(el_bulucu.el_kutulari_iskelet_takip(nok, onceki_i)):
                if kutu is None:
                    onceki_i[e] = None
                    continue
                d["el_iskt_kutu"][t, e] = kutu
                n, v, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, "q90")
                d["el_iskt_noktalar"][t, e], d["el_iskt_var"][t, e], d["el_iskt_fark"][t, e] = n, v, fark
                onceki_i[e] = ortak.el_noktalari_giriste(kutu, n) if v >= el_bulucu.TAKIP_ESIK else None
        if tespit is None or not eski_turler:
            continue
        for e, kutu in enumerate(ortak.el_kutulari(d["k640"][t])):
            if kutu is None:
                continue
            d["el_kutu"][t, e] = kutu
            for tur in eski_turler:
                n, v, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, tur)
                d[f"el_{tur}_noktalar"][t, e], d[f"el_{tur}_var"][t, e], d[f"el_{tur}_fark"][t, e] = n, v, fark
    return d


def kart_kadraji(kareler, klip):
    """--kirp: kartın yakın kamerası gibi kadraj. Klibe özgü (adından tohumlu) yakınlık f ∈ [0,60, 0,85]: üstten
    başlayan f·H yükseklik ve ortadan (±%5 kayma) f·W genişlik; kişi büyür, dirsekler ve bazen eller kadraj dışında
    kalır. Bütün kareler aynı kadrajla. Dönüş: kesilmiş kareler, (x0, y0, w, h)."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(klip.encode()))
    f = rng.uniform(0.60, 0.85)
    gh, gw = kareler[0][0].shape
    h, w = int(gh * f) // 4 * 4, int(gw * f) // 4 * 4
    y0 = int(rng.uniform(0, 0.05) * gh) // 2 * 2
    x0 = int(np.clip((gw - w) / 2 + rng.uniform(-0.05, 0.05) * gw, 0, gw - w)) // 2 * 2
    return [(y[y0:y0 + h, x0:x0 + w], u[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2],
             v[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]) for y, u, v in kareler], (x0, y0, w, h)


def main():
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit("Kullanım: python egitim/ozellik_cikar.py <autsl> <çıkış: ozellik> "
                         "[--turler q90,avuc,avuct] [--parca i/n] [--kirp] [--gpu]")
    veri, cikti = sys.argv[1], sys.argv[2]
    kirp = "--kirp" in sys.argv
    parca, adet = 0, 1
    if "--parca" in sys.argv:
        parca, adet = map(int, sys.argv[sys.argv.index("--parca") + 1].split("/"))
    secilen = TURLER
    if "--turler" in sys.argv:
        secilen = tuple(sys.argv[sys.argv.index("--turler") + 1].split(","))
        assert set(secilen) <= set(TURLER + EK_TURLER), secilen
    os.makedirs(cikti, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # süreç başına tek iş parçacığı: n süreç birlikte en hızlısı
    so.inter_op_num_threads = 1
    saglayici = ["CPUExecutionProvider"]
    if "--gpu" in sys.argv:
        ort.preload_dlls()
        saglayici = [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
    poz = ort.InferenceSession("onnx/poz.onnx", so, providers=saglayici)
    el = ort.InferenceSession("onnx/el_kirpik.onnx", so,
                              providers=saglayici if "--el-gpu" in sys.argv else ["CPUExecutionProvider"])
    avuc = ort.InferenceSession("onnx/avuc.onnx", so, providers=saglayici) \
        if set(secilen) & set(AVUC_TURLER) else None
    satirlar = list(csv.DictReader(open(os.path.join(veri, "secim.csv"), encoding="utf-8")))
    # önce 20 kelimenin klipleri, sonra "işaret yok" klipleri (yarıda kesilirse ilk deneyler başlayabilsin)
    satirlar.sort(key=lambda s: (s["etiket"] == ortak.ISARET_YOK, s["bolum"] != "test", s["klip"]))
    satirlar = satirlar[parca::adet]
    bas = time.time()
    kare_say = 0
    for n, s in enumerate(satirlar):
        hedef = os.path.join(cikti, f"{s['bolum']}__{s['klip']}.npz")
        if os.path.exists(hedef):
            continue
        yol = os.path.join(veri, s["bolum"], s["klip"] + "_color.mp4")
        kareler, fps = ortak.yuv_kareleri(yol, ortak.OZELLIK_FPS)
        kadraj = None
        if kirp:
            kareler, kadraj = kart_kadraji(kareler, s["klip"])
        gh, gw = kareler[0][0].shape
        etiket = dict(fps=fps, boyut=np.array([gw, gh]), bolum=s["bolum"], klip=s["klip"], etiket=s["etiket"],
                      autsl_sinif=int(s["autsl_sinif"]), autsl_ad=s["autsl_ad"], olumsuz_grup=s["olumsuz_grup"],
                      isaretci=ortak.isaretci_adi(s["klip"]))
        if kadraj:
            etiket["kadraj"] = np.array(kadraj)
        turler = secilen if s["etiket"] != ortak.ISARET_YOK else \
            tuple(t for t in secilen if t not in ("a53", "yok"))        # karşılaştırmalar yalnız 20 kelimede
        np.savez_compressed(hedef + ".part.npz", **iskelet_ve_el(kareler, poz, el, turler, avuc), **etiket)
        os.replace(hedef + ".part.npz", hedef)
        kare_say += len(kareler)
        if (n + 1) % 20 == 0 or n + 1 == len(satirlar):
            gecen = time.time() - bas
            print(f"parça {parca}: {n + 1}/{len(satirlar)}  {gecen / 60:.1f} dk, {kare_say / gecen:.2f} kare/s", flush=True)


if __name__ == "__main__":
    main()
