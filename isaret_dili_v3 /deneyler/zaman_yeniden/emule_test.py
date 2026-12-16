# emule_test.py — derlenmiş zaman modelinin (TIDL taklidi) float ONNX ile karşılaştırması, AUTSL test kliplerinin orta
# penceresinde (deney.py'nin test kümeleri: tam / kart kadrajı × iskt / avuct). Kalibrasyon pencereleri yerine
# kartın göreceği türden girişlerle: aynı karar oranı, iki tarafın doğruluğu, en yüksek olasılık farkı.
# Kullanım (TI ortamı, isaret_dili_v3/ içinde):
#   python3 deneyler/zaman_yeniden/emule_test.py [artifacts_16/zaman] [--onnx onnx/zaman.onnx] [--ek <özellik kökü>]
#   Önce (ozellik_env): python deneyler/zaman_yeniden/emule_test.py --hazirla <pencereler.npz> [--ek <kök>]
#   (test pencerelerini düz npz'ye yazar; TI ortamının numpy 1.x'i numpy 2 önbelleğini açamıyor), sonra TI ortamında
#   python3 deneyler/zaman_yeniden/emule_test.py <artifacts> --pencereler <pencereler.npz>
import argparse
import os
import pickle
import sys

import numpy as np

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402
import ortak   # noqa: E402
import tanima  # noqa: E402

TEST = os.path.expanduser("~/isaret_v3_calisma/el_ust_sinir")


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", nargs="?", default="artifacts_16/zaman")
    ap.add_argument("--onnx", default="onnx/zaman.onnx")
    ap.add_argument("--ek", nargs="*", default=[], help="ek kökler (39 kelime: yeni kelimelerin test klipleri)")
    ap.add_argument("--hazirla", default=None)
    ap.add_argument("--pencereler", default=None)
    a = ap.parse_args()
    if a.hazirla:
        hazirla(a)
        return
    veri = np.load(a.pencereler)
    f = tanima.oturum(a.onnx)
    q = tanima.oturum(a.onnx, a.artifacts)
    adlar = [i.name for i in f.get_inputs()]
    for km in sorted({k.rsplit("_", 1)[0] for k in veri.files}):
        isk, eller, g = veri[f"{km}_iskelet"], veri[f"{km}_el"], veri[f"{km}_g"]
        pf = np.array([softmax(f.run(None, dict(zip(adlar, (isk[i:i + 1], eller[i:i + 1]))))[0][0]) for i in range(len(g))])
        pq = np.array([softmax(q.run(None, dict(zip(adlar, (isk[i:i + 1], eller[i:i + 1]))))[0][0]) for i in range(len(g))])
        print(f"{km}: {len(g)} klip; aynı karar {np.mean(pf.argmax(1) == pq.argmax(1)):.4f}; doğruluk "
              f"float {np.mean(pf.argmax(1) == g):.4f}, kart taklidi {np.mean(pq.argmax(1) == g):.4f}; "
              f"olasılık farkı ort {np.abs(pf - pq).max(1).mean():.4f}, en çok {np.abs(pf - pq).max():.4f}",
              flush=True)


def hazirla(a):
    cikti = {}
    for kd, kl in (("tam", "yol_tam"), ("kart", "yol_kirpik")):
        for el in ("iskt", "avuct"):
            yollar_ = [f"{TEST}/{kl}/_onbellek_{el}_15.pkl"] + \
                [f"{r}/{'ozellik_iskt' if kd == 'tam' else 'kirpik_iskt'}/_onbellek_{el}_15.pkl" for r in a.ek]
            klipler = []
            for y in yollar_:
                with open(y, "rb") as fh:
                    klipler += [k for k in pickle.load(fh) if k["bolum"] == "test"]
            g = np.array([ortak.KELIMELER.index(k["kelime"]) for k in klipler])
            isk, eller = [], []
            for k in klipler:
                b = ortak.orta_baslangic(len(k["iskelet"]))
                isk.append(ortak.pencere_al(k["iskelet"], b)); eller.append(ortak.pencere_al(k["el"], b))
            km = f"test_{kd}_{el}"
            cikti[f"{km}_iskelet"] = np.array(isk, np.float32)
            cikti[f"{km}_el"] = np.array(eller, np.float32)
            cikti[f"{km}_g"] = g
    np.savez_compressed(a.hazirla, **cikti)
    print("yazıldı:", a.hazirla, {k: v.shape for k, v in cikti.items() if k.endswith("_el")})


if __name__ == "__main__":
    main()
