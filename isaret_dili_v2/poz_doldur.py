# poz_doldur.py — TIDL emülasyonunda iskelet modeli çok yavaştır (PC'de ~18 s/kare): videoların bütün karelerini
# birkaç süreçte paralel hesaplayıp tanima.Tanici'nin önbelleğine (aynı anahtarla) yazar. Sonra test_et.py
# aynı önbellekle iskelet modelini yeniden çalıştırmadan, kartın (C7x) çıktılarıyla ölçer.
# Kullanım (Ubuntu/WSL, TI ortamı, bu klasörde):
#   python3 poz_doldur.py benim_testim artifacts_16 poz_onbellek.pkl 4      (4 = süreç sayısı = çekirdek sayısı)
#   python3 test_et.py benim_testim --artifacts artifacts_16 --poz-onbellek poz_onbellek.pkl --eski ../pilot ...
# Yarıda kalırsa aynı komutla kaldığı yerden devam eder (<önbellek>.parcaN dosyaları).
import hashlib
import multiprocessing as mp
import os
import pickle
import sys
import time

sys.path.insert(0, os.getcwd())


def is_(arg):
    videolar, artifacts, parca = arg
    import tanima
    s = tanima.oturum("onnx/poz.onnx", os.path.join(artifacts, "poz"), 2)
    with open(os.path.join(artifacts, "poz", "subgraph_0_tidl_net.bin"), "rb") as f:
        tur = hashlib.md5(f.read()).hexdigest()
    sonuc = pickle.load(open(parca, "rb")) if os.path.exists(parca) else {}
    for yol in videolar:
        for y, uv, py, puv, olcek in tanima.video_kareleri(yol):
            anahtar = hashlib.md5(py.tobytes() + puv.tobytes() + tur.encode()).hexdigest()
            if anahtar in sonuc:
                continue
            sonuc[anahtar] = s.run(None, {"y": py.reshape(1, 1, 640, 640), "uv": puv.reshape(1, 320, 320, 2)})[0]
        with open(parca + ".tmp", "wb") as f:
            pickle.dump(sonuc, f)
        os.replace(parca + ".tmp", parca)
        print(f"{parca}: {yol.name} bitti, {len(sonuc)} kare", flush=True)
    return parca


def main():
    import ortak
    klasor, artifacts, cikti = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    videolar = [y for _, y in ortak.videolari_listele(klasor)]
    gruplar = [videolar[i::n] for i in range(n)]
    t = time.time()
    with mp.get_context("spawn").Pool(n) as havuz:
        parcalar = havuz.map(is_, [(g, artifacts, f"{cikti}.parca{i}") for i, g in enumerate(gruplar)])
    hepsi = pickle.load(open(cikti, "rb")) if os.path.exists(cikti) else {}
    for p in parcalar:
        hepsi.update(pickle.load(open(p, "rb")))
    with open(cikti, "wb") as f:
        pickle.dump(hepsi, f)
    print(f"{len(hepsi)} kare önbellekte, {(time.time() - t) / 60:.1f} dk")


if __name__ == "__main__":
    main()
