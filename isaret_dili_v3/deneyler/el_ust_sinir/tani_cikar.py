# tani_cikar.py — el üst sınır deneyi, fark nereden geliyor: referans (MediaPipe) ile bizim yol arasındaki farkı
# parçalarına ayırmak için ek el türleri yazar (kaynak: mp_cikar.py çıktısı; bütün anahtarlar korunur):
#   mpq  bizim el modeli (el_kirpik.onnx, kartınki) MediaPipe'ın kutusuyla, q90 kırpması (90°'lik adımlar)
#   mpa  bizim el modeli MediaPipe'ın kutusuyla, tam açılı kırpma (A53 kırpması, "a53" türü gibi)
#   mpm  MediaPipe'ın noktaları, yalnız avuct'un da eli bulduğu karelerde (kapsama farkını ayırır)
#   avm  avuct'un noktaları, yalnız MediaPipe'ın da eli bulduğu karelerde
# Kullanım: python deneyler/el_ust_sinir/tani_cikar.py <kaynak (ozellik_mp)> <çıktı> [--parca i/n]
import glob
import os
import sys
import time

import numpy as np
import onnxruntime as ort

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
os.chdir(KOK)
import ortak                              # noqa: E402
from ozellik_cikar import el_noktalari    # noqa: E402


def main():
    kaynak, cikti = sys.argv[1], sys.argv[2]
    i, n = map(int, sys.argv[sys.argv.index("--parca") + 1].split("/")) if "--parca" in sys.argv else (0, 1)
    os.makedirs(cikti, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    el = ort.InferenceSession("onnx/el_kirpik.onnx", so, providers=["CPUExecutionProvider"])
    dosyalar = sorted(f for f in glob.glob(os.path.join(kaynak, "*.npz")) if not f.endswith(".part.npz"))[i::n]
    bas = time.time()
    for j, f in enumerate(dosyalar):
        hedef = os.path.join(cikti, os.path.basename(f))
        if os.path.exists(hedef):
            continue
        d = dict(np.load(f))
        kareler, _ = ortak.yuv_kareleri(os.path.join(KOK, "autsl", str(d["bolum"]), str(d["klip"]) + "_color.mp4"),
                                        ortak.OZELLIK_FPS)
        T = len(kareler)
        assert T == len(d["var"])
        for tur in ("mpq", "mpa"):
            d[f"el_{tur}_noktalar"] = np.zeros((T, 2, 21, 3), np.float32)
            d[f"el_{tur}_var"] = np.zeros((T, 2), np.float32)
            d[f"el_{tur}_fark"] = np.zeros((T, 2), np.float32)
        for t, yuv in enumerate(kareler):
            if not (d["el_mp_var"][t] > 0).any():
                continue
            Y, UV, _ = ortak.poz_girisi(yuv)
            for e in range(2):
                if d["el_mp_var"][t, e] <= 0:
                    continue
                kutu = tuple(float(x) for x in d["el_mp_kutu"][t, e])
                for tur, kirp in (("mpq", "q90"), ("mpa", "a53")):
                    nk, v, fark = el_noktalari(el, Y[0, 0], UV[0], kutu, kirp)
                    d[f"el_{tur}_noktalar"][t, e], d[f"el_{tur}_var"][t, e], d[f"el_{tur}_fark"][t, e] = nk, v, fark
        av = d["el_avuct_var"] >= ortak.EL_VAR_ESIK
        mp = d["el_mp_var"] > 0
        for tur, src, maske in (("mpm", "mp", av), ("avm", "avuct", mp)):
            d[f"el_{tur}_noktalar"] = d[f"el_{src}_noktalar"] * maske[..., None, None]
            d[f"el_{tur}_var"] = np.where(maske, d[f"el_{src}_var"], 0).astype(np.float32)
            d[f"el_{tur}_fark"] = d[f"el_{src}_fark"] * maske
        np.savez_compressed(hedef + ".part.npz", **d)
        os.replace(hedef + ".part.npz", hedef)
        if (j + 1) % 50 == 0 or j + 1 == len(dosyalar):
            print(f"[{i}/{n}] {j + 1}/{len(dosyalar)}  {(time.time() - bas) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
