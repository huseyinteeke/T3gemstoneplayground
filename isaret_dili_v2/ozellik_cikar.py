# ozellik_cikar.py — her klip için iskelet ve el noktalarını çıkarır (eğitimden önce, bir kez).
# Kullanım:  python ozellik_cikar.py <veri klasörü> <çıktı klasörü>            son model: iskelet + el
#            python ozellik_cikar.py <veri klasörü> <çıktı klasörü> --cnn      görüntü (CNN) deneyleri, 7,5 FPS
#            python ozellik_cikar.py <veri klasörü> <çıktı klasörü> --cnn --eski   (+ v1 ön işlemesi)
#            <veri klasörü>: etiketler.csv ve videolar (veri_indir.py üretir)
# Her klip için <çıktı>/<kaynak>__<kelime>__<id>.npz yazılır.
# Varsayılan (son model), OZELLIK_FPS = 15'te (7,5 FPS'in iki fazı; kart çift sıradaki kareleri görür):
#   noktalar [T, 11, 3]  iskelet noktaları (orijinal piksel, güven 0..1); kutu [T, 4]; var [T]
#   k640     [T, 11, 3]  aynı noktalar iskelet modelinin 640'lık girişinde (el kırpmaları buradan)
#   el_kutu  [T, 2, 4]   sol ve sağ elin kırpması (merkez x, y, kenar, açı; el yoksa NaN)
#   el_noktalar [T, 2, 21, 3], el_var [T, 2]   el modelinin çıktısı (el modeli çalışmadıysa var = -1)
# --cnn (7,5 FPS):
#   cnn      [A, T, 1280]  A çeşitleme: 0 = kartın orta kırpması, 1 = işaretçiyi ortalayan kırpma,
#                          2.. = ölçek, kaydırma, renk ve ayna çeşitlemeleri (eğitimde veri çoğaltma)
#   ayna     [A]           çeşitleme yatay çevrilmiş mi (iskelet özelliği de çevrilir)
#   noktalar, kutu, var    yukarıdaki gibi
#   eski     [2, T, 1280]  (--eski) v1 ön işlemesi: 0 = orta kırpma, 1 = işaretçiyi ortalayan kırpma
# Video kareleri RGB'ye çevrilmeden YUV olarak okunur ve kartın VPAC ölçeklemesi taklit edilir (ortak.py).
# Kartla aynı: el kırpması iskelet modelinin girişinden alınır (ortak.el_kutulari, ortak.el_kirp).

import csv
import os
import sys
import time
import zlib

import numpy as np
import onnxruntime as ort

import ortak
from ortak import GORUNTU, NOKTA

A = 6                       # çeşitleme sayısı
ESIK = 0.3                  # kişi skoru eşiği


def isaretci_kutusu(noktalar, kutular, var, gw, gh, olcek=1.0, kayma=(0.0, 0.0)):
    """İşaretçiyi ortalayan kare kırpma. Kenar = kısa kenar (kartın orta kırpmasıyla aynı ölçek); omuz ortası
    (klip boyunca medyan) yatayda ortada. olcek < 1: omuz ortasına doğru yakınlaştırır (çerçeve oranı korunur)."""
    sol, sag = noktalar[:, 5], noktalar[:, 6]
    iyi = var & (sol[:, 2] >= ESIK) & (sag[:, 2] >= ESIK)
    if iyi.any():
        cx = float(np.median((sol[iyi, 0] + sag[iyi, 0]) / 2))
        cy = float(np.median((sol[iyi, 1] + sag[iyi, 1]) / 2))
    elif var.any():
        cx = float(np.median((kutular[var, 0] + kutular[var, 2]) / 2))
        cy = float(np.median(kutular[var, 1] + 0.3 * (kutular[var, 3] - kutular[var, 1])))
    else:
        cx, cy = gw / 2, gh / 2
    K = min(gw, gh) // 2 * 2                                   # tam boy kırpma
    X0 = float(np.clip(cx - K / 2, 0, gw - K))
    Y0 = float(np.clip(cy - 0.55 * K, 0, gh - K))             # dikey video: omuzlar ortanın biraz altında
    k = int(K * olcek) // 2 * 2
    x0 = cx - (cx - X0) / K * k + kayma[0] * k                # omuz noktası kırpmada aynı yerde kalır
    y0 = cy - (cy - Y0) / K * k + kayma[1] * k
    x0 = int(np.clip(x0, 0, gw - k)) // 2 * 2
    y0 = int(np.clip(y0, 0, gh - k)) // 2 * 2
    return (x0, y0, k, k)


def renk_oynat(y, uv, rng):
    """Parlaklık, karşıtlık ve doygunluk çeşitlemesi (YUV'de): kamera ve aralık (sınırlı/tam) farklarını kapsar."""
    a, b, c = rng.uniform(0.8, 1.2), rng.uniform(-20, 20), rng.uniform(0.7, 1.3)
    y = np.clip((y.astype(np.float32) - 16) * a + 16 + b, 0, 255).astype(np.uint8)
    uv = np.clip((uv.astype(np.float32) - 128) * c + 128, 0, 255).astype(np.uint8)
    return y, uv


def iskelet_ve_el(kareler, poz, el):
    """Son modelin özellikleri: her karede iskelet modeli, sonra görünen her bilek için el modeli (kartla aynı)."""
    T = len(kareler)
    noktalar = np.zeros((T, NOKTA, 3), np.float32)
    kutular = np.zeros((T, 4), np.float32)
    var = np.zeros(T, bool)
    k640 = np.zeros((T, NOKTA, 3), np.float32)
    el_kutu = np.full((T, 2, 4), np.nan, np.float32)
    el_noktalar = np.zeros((T, 2, 21, 3), np.float32)
    el_var = np.full((T, 2), -1.0, np.float32)
    for t, yuv in enumerate(kareler):
        Y, UV, olcek = ortak.poz_girisi(yuv)
        tespit = ortak.kisi_sec(poz.run(None, {"y": Y, "uv": UV})[0], ESIK)
        if tespit is None:
            continue
        noktalar[t], kutular[t] = ortak.ham_noktalar(tespit, olcek)
        var[t] = True
        k640[t], _ = ortak.ham_noktalar(tespit, 1.0)
        for e, kutu in enumerate(ortak.el_kutulari(k640[t])):
            if kutu is None:
                continue
            y, uv = ortak.el_kirp(Y[0, 0], UV[0], kutu)
            n, v = el.run(None, {"y": y[None, None], "uv": uv[None]})
            el_kutu[t, e], el_noktalar[t, e], el_var[t, e] = kutu, n.reshape(21, 3), v[0, 0]
    return dict(noktalar=noktalar, kutu=kutular, var=var, k640=k640, el_kutu=el_kutu, el_noktalar=el_noktalar,
                el_var=el_var)


def main():
    veri, cikti = sys.argv[1], sys.argv[2]
    cnn_de, eski_de = "--cnn" in sys.argv, "--eski" in sys.argv
    os.makedirs(cikti, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    # GPU (onnxruntime-gpu + CUDA) varsa iskelet ve el modelleri orada çalışır; yoksa CPU. --cpu ile zorla CPU.
    saglayicilar = ["CPUExecutionProvider"]
    if "--cpu" not in sys.argv and "CUDAExecutionProvider" in ort.get_available_providers():
        saglayicilar = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    poz = ort.InferenceSession("onnx/poz.onnx", so, providers=saglayicilar)
    print("Modeller:", poz.get_providers()[0], flush=True)
    if not cnn_de:
        el = ort.InferenceSession("onnx/el.onnx", so, providers=saglayicilar)
    else:
        import torch
        torch.set_num_threads(4)
        cnn = ortak.CNNGovde().eval()
    if cnn_de and eski_de:
        import eski
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        ag = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2).eval()
        eski_cnn = torch.nn.Sequential(ag.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).eval()

    # --parca=K/N: satırların yalnızca n % N == K olanları (aynı anda N süreç çalıştırmak için; çıktılar çakışmaz)
    parca = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--parca=")), "0/1")
    parca_k, parca_n = (int(x) for x in parca.split("/"))
    satirlar = list(csv.DictReader(open(os.path.join(veri, "etiketler.csv"), encoding="utf-8")))
    bas = time.time()
    for n, s in enumerate(satirlar):
        if n % parca_n != parca_k:
            continue
        ad = s["dosya"].replace("/", "__").replace(".mp4", "")
        hedef = os.path.join(cikti, ad + ".npz")
        if os.path.exists(hedef):
            continue
        kareler, fps = ortak.yuv_kareleri(os.path.join(veri, s["dosya"]), ortak.ESKI_FPS if cnn_de else ortak.OZELLIK_FPS)
        T = len(kareler)
        gh, gw = kareler[0][0].shape
        etiket = dict(fps=fps, boyut=np.array([gw, gh]), kelime=s["kelime"], kaynak=s["kaynak"], imza=s["imza"],
                      bolum=s["bolum"], dosya=s["dosya"])
        if not cnn_de:
            np.savez_compressed(hedef + ".part.npz", **iskelet_ve_el(kareler, poz, el), **etiket)
            os.replace(hedef + ".part.npz", hedef)
            if (n + 1) % 10 == 0 or n + 1 == len(satirlar):
                print(f"{n + 1}/{len(satirlar)}  {(time.time() - bas) / 60:.1f} dk", flush=True)
            continue

        # 1) İskelet: tam kare -> 640x640 NV12 -> iskelet modeli
        noktalar = np.zeros((T, NOKTA, 3), np.float32)
        kutular = np.zeros((T, 4), np.float32)
        var = np.zeros(T, bool)
        for t, yuv in enumerate(kareler):
            Y, UV, olcek = ortak.poz_girisi(yuv)
            tespit = ortak.kisi_sec(poz.run(None, {"y": Y, "uv": UV})[0], ESIK)
            if tespit is not None:
                noktalar[t], kutular[t] = ortak.ham_noktalar(tespit, olcek)
                var[t] = True

        # 2) CNN: A çeşitleme
        rng = np.random.default_rng(zlib.crc32(ad.encode()))
        kutu_list, ayna = [], np.zeros(A, bool)
        for a in range(A):
            if a == 0:
                kutu_list.append(ortak.orta_kare_kutu(gw, gh))
            elif a == 1:
                kutu_list.append(isaretci_kutusu(noktalar, kutular, var, gw, gh))
            else:
                kutu_list.append(isaretci_kutusu(noktalar, kutular, var, gw, gh, olcek=rng.uniform(0.8, 1.0),
                                                 kayma=(rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06))))
                ayna[a] = rng.random() < 0.5
        Ys, UVs = [], []
        for a in range(A):
            for yuv in kareler:
                y, uv = ortak.nv12_olcekle(yuv, kutu_list[a], GORUNTU, GORUNTU)
                if a >= 2:
                    y, uv = renk_oynat(y, uv, rng)
                    if ayna[a]:
                        y, uv = y[:, ::-1], uv[:, ::-1]
                Ys.append(np.ascontiguousarray(y))
                UVs.append(np.ascontiguousarray(uv))
        with torch.no_grad():
            vek = []
            for i in range(0, len(Ys), 64):
                y = torch.from_numpy(np.stack(Ys[i:i + 64]))[:, None]
                uv = torch.from_numpy(np.stack(UVs[i:i + 64]))
                vek.append(cnn(y, uv).numpy())
        cnn_vek = np.concatenate(vek).reshape(A, T, -1).astype(np.float16)

        kayit = dict(cnn=cnn_vek, ayna=ayna, noktalar=noktalar, kutu=kutular, var=var,
                     kirpma=np.array(kutu_list, np.int32), **etiket)

        # 3) (isteğe bağlı) v1 ön işlemesi: orta kırpma ve işaretçiyi ortalayan kırpma
        if eski_de:
            bgr = eski.eski_kareler(os.path.join(veri, s["dosya"]))
            if len(bgr) != T:
                print(f"  uyarı: {s['dosya']} kare sayısı farklı (yeni {T}, eski {len(bgr)})")
            girisler = [eski.eski_on_isle(k) for k in bgr] + [eski.eski_on_isle(k, kutu_list[1]) for k in bgr]
            with torch.no_grad():
                ev = [eski_cnn(torch.from_numpy(np.stack(girisler[i:i + 64]))).numpy() for i in range(0, len(girisler), 64)]
            kayit["eski"] = np.concatenate(ev).reshape(2, len(bgr), -1).astype(np.float16)

        np.savez_compressed(hedef + ".part.npz", **kayit)
        os.replace(hedef + ".part.npz", hedef)
        if (n + 1) % 10 == 0 or n + 1 == len(satirlar):
            gecen = time.time() - bas
            print(f"{n + 1}/{len(satirlar)}  {gecen / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
