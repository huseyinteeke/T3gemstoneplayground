# onbellek_doldur.py — TIDL emülasyonu PC'de yavaştır (iskelet modeli ~18 s/kare, el modeli ~1 s/el): videoları
# birkaç süreçte paralel tanıyıp iskelet ve el modelinin kart çıktılarını tanima.Tanici'nin önbelleğine yazar.
# Sonra test_et.py aynı önbellekle modelleri yeniden çalıştırmadan, kartın (C7x) çıktılarıyla ölçer. Zaman modeli
# gerekmez: önbellek, zaman modeli eğitilmeden de doldurulabilir. (v2'deki poz_doldur.py'nin yerine.)
# Kullanım (Ubuntu/WSL, TI ortamı, bu klasörde):
#   python3 derleme/onbellek_doldur.py benim_testlerim artifacts_16 emu.pkl 4      (4 = süreç sayısı = çekirdek sayısı)
#   python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl
# Hızlı yol: --poz-float (iskelet modeli float, el modeli kart taklidi; kare başına ~2 s), sonra test_et.py'ye de
# --poz-float verilir.
# Yarıda kalırsa aynı komutla kaldığı yerden devam eder (<önbellek>.parcaN dosyaları).

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time



def is_(arg):
    videolar, artifacts, parca, poz_float = arg
    import tanima
    t = tanima.Tanici("onnx", artifacts, onbellek=parca, poz_float=poz_float, zaman=False)
    for yol in videolar:
        tanima.video_tani(t, yol)
        t.onbellek_kaydet()
        print(f"{parca}: {yol.name} bitti, {len(t.onbellek)} model çıktısı", flush=True)
    return parca


def main():
    import ortak
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", help="videolar: <klasör>/<kelime>/<video>")
    ap.add_argument("artifacts")
    ap.add_argument("cikti", help="önbellek dosyası (.pkl)")
    ap.add_argument("surec", nargs="?", type=int, default=4)
    ap.add_argument("--poz-float", action="store_true", help="iskelet modeli float (yalnız el modeli kart taklidi)")
    a = ap.parse_args()
    videolar = [y for _, y in ortak.videolari_listele(a.klasor)]
    gruplar = [videolar[i::a.surec] for i in range(a.surec)]
    t = time.time()
    with mp.get_context("spawn").Pool(a.surec) as havuz:
        parcalar = havuz.map(is_, [(g, a.artifacts, f"{a.cikti}.parca{i}", a.poz_float)
                                   for i, g in enumerate(gruplar) if g])
    hepsi = pickle.load(open(a.cikti, "rb")) if os.path.exists(a.cikti) else {}
    for p in parcalar:
        if os.path.exists(p):
            hepsi.update(pickle.load(open(p, "rb")))
    with open(a.cikti + ".tmp", "wb") as f:
        pickle.dump(hepsi, f)
    os.replace(a.cikti + ".tmp", a.cikti)
    print(f"{len(hepsi)} model çıktısı önbellekte, {(time.time() - t) / 60:.1f} dk")


if __name__ == "__main__":
    main()
