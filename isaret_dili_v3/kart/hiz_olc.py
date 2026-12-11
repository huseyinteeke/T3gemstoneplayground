# hiz_olc.py — kartta modellerin süresini parça parça ölçer (video gerekmez): her model tek başına, A53'teki
# hazırlık işleri ve iskelet + iki el birlikte (kart_tani.py'deki ardışık düzen). TIDL'in kendi ölçümü varsa
# her çalıştırma kopyalama (A53 -> C7x), C7x hesabı ve geri kopyalama olarak ayrılır.
# Kullanım (kartta): sudo python3 kart/hiz_olc.py            (PC'de float için: python kart/hiz_olc.py --cpu)

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import kart_tani
import ortak
import tanima
from ortak import POZ


def ti_dokum(s):
    """Son çalıştırmanın TIDL dökümü (ms): kopyalama girişi, C7x hesabı, kopyalama çıkışı, toplam. Yoksa None."""
    if not hasattr(s, "get_TI_benchmark_data"):
        return None
    try:
        d = s.get_TI_benchmark_data()
    except Exception:                                       # noqa: BLE001
        return None
    gir = hes = cik = 0.0
    for k in d:
        if k.endswith("_proc_start"):
            on = k[: -len("_proc_start")]
            hes += d[on + "_proc_end"] - d[on + "_proc_start"]
            gir += d[on + "_copy_in_end"] - d[on + "_copy_in_start"]
            cik += d[on + "_copy_out_end"] - d[on + "_copy_out_start"]
    toplam = d.get("ts:run_end", 0) - d.get("ts:run_start", 0)
    ddr = (d.get("ddr:read_end", 0) - d.get("ddr:read_start", 0)) + (d.get("ddr:write_end", 0) - d.get("ddr:write_start", 0))
    return np.array([gir / 1e6, hes / 1e6, cik / 1e6, toplam / 1e6, ddr / 1e6])   # ns -> ms; bayt -> MB


def olc(ad, s, girdi, n):
    for _ in range(3):
        s.run(None, girdi)
    sure, dokum = [], []
    for _ in range(n):
        t = time.perf_counter()
        s.run(None, girdi)
        sure.append((time.perf_counter() - t) * 1000)
        d = ti_dokum(s)
        if d is not None:
            dokum.append(d)
    satir = f"{ad:34s} {np.mean(sure):7.1f} ms (p95 {np.percentile(sure, 95):6.1f})"
    if dokum:
        g, h, c, _, ddr = np.mean(dokum, 0)
        satir += f"   kopyalama girişi {g:6.1f}  C7x hesabı {h:6.1f}  kopyalama çıkışı {c:5.1f}  DDR {ddr:6.1f} MB"
    print(satir, flush=True)
    return np.mean(sure)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="modeller A53'te float (karşılaştırma için)")
    ap.add_argument("-n", type=int, default=30, help="her ölçüm kaç çalıştırma")
    ap.add_argument("--el", action="append", default=[],
                    help="el modelinin başka derlemeleri (birden çok verilebilir); her biri ayrıca ölçülür")
    a = ap.parse_args()
    art = None if a.cpu else str(kart_tani.MODEL_ARTIFACTS)
    onnx = str(kart_tani.MODEL_ONNX)
    rng = np.random.default_rng(0)
    Y = rng.integers(16, 235, (1, 1, POZ, POZ), dtype=np.uint8)
    UV = rng.integers(16, 240, (1, POZ // 2, POZ // 2, 2), dtype=np.uint8)
    kutu = (300.0, 280.0, 120.0, 0.3)                       # tipik bir el kırpması (640'lık girişte)

    import os
    a_ = (lambda m: None) if art is None else (lambda m: os.path.join(art, m))
    poz = tanima.oturum(f"{onnx}/poz.onnx", a_("poz"), cekirdek=2)
    el = tanima.oturum(f"{onnx}/el.onnx", a_("el"), cekirdek=1)
    el_k = tanima.oturum(f"{onnx}/el_kirpik.onnx", a_("el_kirpik"), cekirdek=1)
    zaman = tanima.oturum(f"{onnx}/zaman.onnx", a_("zaman"), cekirdek=1)
    kirpma = ortak.ElKirpmaGirdileri()

    print(f"\nModeller: {'A53 (float)' if a.cpu else 'C7x (TIDL)'}; her satır {a.n} çalıştırmanın ortalaması\n")
    print("1) Her model tek başına")
    t_poz = olc("iskelet (C7x_2)", poz, {"y": Y, "uv": UV}, a.n)
    el_girdi = dict(kirpma(ortak.el_kirpma(kutu)), y=Y, uv=UV)
    t_el = olc("el, kırpma modelde (C7x_1, 1 el)", el, el_girdi, a.n)
    y224, uv112 = ortak.el_kirp_a53(Y[0, 0], UV[0], kutu)
    for yol in a.el:
        diger = tanima.oturum(f"{onnx}/el.onnx", yol, cekirdek=1)
        olc(f"el, {os.path.basename(os.path.normpath(yol))} (1 el)", diger, el_girdi, a.n)
        sure = []
        havuz_ = ThreadPoolExecutor(1)
        for i in range(a.n + 3):
            t = time.perf_counter()
            is_ = havuz_.submit(poz.run, None, {"y": Y, "uv": UV})
            for _ in range(2):
                diger.run(None, dict(kirpma(ortak.el_kirpma(kutu)), y=Y, uv=UV))
            is_.result()
            if i >= 3:
                sure.append((time.perf_counter() - t) * 1000)
        print(f"{'  -> iskelet + iki el aynı anda':34s} {np.mean(sure):7.1f} ms/kare -> en çok {1000 / np.mean(sure):.1f} FPS")
        del diger
    t_elk = olc("el, kırpılmış giriş (C7x_1, 1 el)", el_k, {"y": y224[None, None], "uv": uv112[None]}, a.n)
    olc("zaman modeli", zaman, {g.name: rng.standard_normal([d if isinstance(d, int) else 1 for d in g.shape])
                                .astype(np.float32) for g in zaman.get_inputs()}, a.n)

    print("\n2) A53'te hazırlık (1 el)")
    t = time.perf_counter()
    for _ in range(a.n):
        kirpma(ortak.el_kirpma(kutu))
    print(f"{'kırpma ağırlıkları (v3)':34s} {(time.perf_counter() - t) * 1000 / a.n:7.1f} ms")
    t = time.perf_counter()
    for _ in range(a.n):
        ortak.el_kirp_a53(Y[0, 0], UV[0], kutu)
    print(f"{'A53 kırpması (v2, numpy)':34s} {(time.perf_counter() - t) * 1000 / a.n:7.1f} ms")
    boyut = sum(v.nbytes for k, v in el_girdi.items())
    print(f"{'el modelinin girişi (1 el)':34s} {boyut / 1e6:7.2f} MB "
          f"(kırpılmış giriş: {(y224.nbytes + uv112.nbytes) / 1e6:.2f} MB)")

    print("\n3) Kare başına, iskelet + iki el aynı anda (kart_tani.py'deki gibi)")
    havuz = ThreadPoolExecutor(1)
    for ad, iki_el in (("kırpma modelde (şimdiki)", lambda: [el.run(None, dict(kirpma(ortak.el_kirpma(kutu)),
                                                                                y=Y, uv=UV)) for _ in range(2)]),
                       ("A53 kırpması + kırpılmış giriş", lambda: [
                           el_k.run(None, {"y": c[0][None, None], "uv": c[1][None]})
                           for c in [ortak.el_kirp_a53(Y[0, 0], UV[0], kutu) for _ in range(2)]])):
        sure = []
        for i in range(a.n + 3):
            t = time.perf_counter()
            is_ = havuz.submit(poz.run, None, {"y": Y, "uv": UV})
            iki_el()
            is_.result()
            if i >= 3:
                sure.append((time.perf_counter() - t) * 1000)
        print(f"{ad:34s} {np.mean(sure):7.1f} ms/kare -> en çok {1000 / np.mean(sure):.1f} FPS")
    print(f"\nÖzet: iskelet {t_poz:.1f} ms; el (1 el) kırpma modelde {t_el:.1f} ms, kırpılmış girişle {t_elk:.1f} ms")


if __name__ == "__main__":
    main()
