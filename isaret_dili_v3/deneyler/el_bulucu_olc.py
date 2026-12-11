# el_bulucu_olc.py — iskeletten kurulan el kırpmasını (ortak.el_kutulari) avuç bulucuyla (el_bulucu) karşılaştırır:
# aynı karelerde el modelinin eli bulma oranı ("el var" >= EL_VAR_ESIK), yüze yakın ellerde ayrıca; doğru eli mi
# buldu (el noktalarının bileği iskeletin bileğine yakın mı). PC, float modeller.
# Kullanım:
#   python deneyler/el_bulucu_olc.py <video klasörü> [--kirp 0.62] [--surec 12] [--sinir 0] [--json sonuc.json]
#   <video klasörü>: <kelime>/<video> (benim_testlerim gibi) ya da secim.csv'li AUTSL klasörü (yalnız test bölümü)
#   --kirp f: görüntünün yalnız üstteki f kesri kullanılır (kartın kamerası gibi: dirsekler kadraj dışında)
# Yöntemler: "iskelet" (eski yol), "avuc" (bulucu), "avuc+takip" (bulucu kaçırınca önceki karenin el noktaları).
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import csv
import json
import multiprocessing as mp
import os

import numpy as np

import ortak
import el_bulucu
from avuc_hazirla import avuc_ham

# avuc+takip: bulucu önce, kaçırdığı el takipten; takip+avuc: takip önce (MediaPipe); +isk: dirsek görünüyorsa
# iskelet kutusu yedek
YONTEMLER = ("iskelet", "avuc", "avuc+takip", "takip+avuc", "takip+avuc+isk")
TAKIPLI = {"avuc+takip": dict(), "takip+avuc": dict(takip_once=True),
           "takip+avuc+isk": dict(takip_once=True, iskelet_yedek=True)}
_S = {}


def _baslat():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    for ad in ("poz", "el_kirpik", "avuc"):
        _S[ad] = ort.InferenceSession(f"onnx/{ad}.onnx", so, providers=["CPUExecutionProvider"])


def kirp_yuv(yuv, f):
    if f >= 1.0:
        return yuv
    y, u, v = yuv
    h = int(y.shape[0] * f) // 4 * 4
    return y[:h], u[:h // 2], v[:h // 2]


def el_calistir(Y, UV, kutu):
    m = ortak.el_kirpma(kutu)
    y, uv = ortak.el_kirp_model_ici(Y, UV, m)
    n, v = _S["el_kirpik"].run(None, {"y": y[None, None], "uv": uv[None]})
    n = n.reshape(21, 3)
    return float(v.ravel()[0]), ortak.el_noktalari_giriste(kutu, n)


def klip(is_):
    yol, kirp, dirseksiz = is_
    kareler, _ = ortak.yuv_kareleri(yol, ortak.OZELLIK_FPS)
    kayit = []          # her kare: dict
    onceki = {ad: [None, None] for ad in TAKIPLI}
    for yuv in kareler:
        Y, UV, olcek = ortak.poz_girisi(kirp_yuv(yuv, kirp))
        tespit = ortak.kisi_sec(_S["poz"].run(None, {"y": Y, "uv": UV})[0], 0.3)
        nok, kkutu = ortak.ham_noktalar(tespit, 1.0) if tespit is not None else (None, None)
        if dirseksiz and nok is not None:       # kartın kamerası gibi: dirsekler kadraj dışında (güven ~0)
            nok = nok.copy()
            nok[7:9, 2] = 0.0
        avuc = el_bulucu.coz(*avuc_ham(_S["avuc"].run(None, {"y": Y, "uv": UV})))
        kutular = {"iskelet": ortak.el_kutulari(nok) if nok is not None else [None, None],
                   "avuc": el_bulucu.el_kutulari_dedektor(avuc, nok, kkutu)}
        for ad, ayar in TAKIPLI.items():
            kutular[ad] = el_bulucu.el_kutulari_dedektor(avuc, nok, kkutu, onceki[ad], **ayar)
        k = {"nok": None if nok is None else nok.tolist(), "avuc_sayi": len(avuc)}
        for ad, kk in kutular.items():
            sonuc = []
            for e, kutu in enumerate(kk):
                if kutu is None:
                    sonuc.append(None)
                    continue
                var, n640 = el_calistir(Y[0, 0], UV[0], kutu)
                sonuc.append((var, n640[0].tolist()))
                if ad in TAKIPLI:
                    onceki[ad][e] = n640 if var >= el_bulucu.TAKIP_ESIK else None
            if ad in TAKIPLI:
                for e in range(2):
                    if kk[e] is None:
                        onceki[ad][e] = None
            k[ad] = sonuc
        kayit.append(k)
    return str(yol), kayit


BOLGELER = ("tum", "yuze_yakin", "yuz_onu", "bas_ustu")


def bolgeler(nok, bilek):
    """Bir el-karenin bölgeleri (iskeletin noktalarından; omuz genişliği ölçü):
    yuze_yakin: bilek burna 0,9 omuzdan yakın ya da omuz çizgisinin üstünde;
    yuz_onu: bilek burna 0,5 omuzdan yakın (el yüzün önünde / yüzü örtüyor);
    bas_ustu: bilek burun hizasının üstünde (el alında, başın üstünde ya da yanında yukarıda)."""
    omuz_var = min(nok[5, 2], nok[6, 2]) >= 0.3
    omuz = np.hypot(*(nok[5, :2] - nok[6, :2])) if omuz_var else 100.0
    burun_var = nok[0, 2] >= 0.3
    d = np.hypot(*(nok[bilek, :2] - nok[0, :2]))
    sonuc = {"tum"}
    if (burun_var and d < 0.9 * omuz) or (omuz_var and nok[bilek, 1] < min(nok[5, 1], nok[6, 1])):
        sonuc.add("yuze_yakin")
    if burun_var and d < 0.5 * omuz:
        sonuc.add("yuz_onu")
    if burun_var and nok[bilek, 1] < nok[0, 1]:
        sonuc.add("bas_ustu")
    return sonuc, omuz


def ozetle(sonuclar):
    """Her yöntem ve bölge için: el-karelerde (iskelet bileği güveni >= 0,2) el bulunma oranı ve bulunan elin
    doğru el olma oranı (bileği >= 0,5 güvenli karelerde, el noktalarının bileği iskeletin bileğine yarım omuzdan
    yakın)."""
    say = {(ad, b): [0, 0, 0, 0] for ad in YONTEMLER for b in BOLGELER}   # toplam, bulunan, kontrol, doğru
    for _, kayit in sonuclar:
        for k in kayit:
            if k["nok"] is None:
                continue
            nok = np.array(k["nok"])
            for e, (bilek, _, _) in enumerate(ortak.EL_KOL):
                if nok[bilek, 2] < 0.2:
                    continue
                bl, omuz = bolgeler(nok, bilek)
                for ad in YONTEMLER:
                    r = k[ad][e]
                    bul = r is not None and r[0] >= ortak.EL_VAR_ESIK
                    kontrol = bul and nok[bilek, 2] >= 0.5
                    dogru = kontrol and np.hypot(*(np.array(r[1]) - nok[bilek, :2])) < 0.5 * omuz
                    for bb in bl:
                        t = say[(ad, bb)]
                        t[0] += 1; t[1] += int(bul); t[2] += int(kontrol); t[3] += int(dogru)
    return {ad: {bb: dict(el_kare=say[(ad, bb)][0], el_bulma=say[(ad, bb)][1] / max(1, say[(ad, bb)][0]),
                          dogru_el=say[(ad, bb)][3] / max(1, say[(ad, bb)][2])) for bb in BOLGELER}
            for ad in YONTEMLER}


def yazdir(tablo):
    ilk = tablo[YONTEMLER[0]]
    print("\nel bulma oranı (doğru el oranı); sütun başında el-kare sayısı")
    print(f"{'yöntem':12s}" + "".join(f"{bb + ' ' + str(ilk[bb]['el_kare']):>22s}" for bb in BOLGELER))
    for ad, t in tablo.items():
        print(f"{ad:12s}" + "".join(f"{t[bb]['el_bulma']:>14.3f} ({t[bb]['dogru_el']:.3f})" for bb in BOLGELER))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--kirp", type=float, default=1.0)
    ap.add_argument("--surec", type=int, default=12)
    ap.add_argument("--dirseksiz", action="store_true", help="dirsek güvenleri sıfırlanır (kartın yakın kamerası gibi)")
    ap.add_argument("--sinir", type=int, default=0, help="en çok bu kadar video (0: hepsi)")
    ap.add_argument("--json", help="özet ve ham sonuçlar (--yeniden ile yeniden özetlenir)")
    ap.add_argument("--yeniden", action="store_true", help="videoları işlemeden, klasör yerine verilen json'u özetler")
    a = ap.parse_args()
    if a.yeniden:
        yazdir(ozetle(json.load(open(a.klasor))["ham"]))
        return
    if os.path.exists(os.path.join(a.klasor, "secim.csv")):
        s = [r for r in csv.DictReader(open(os.path.join(a.klasor, "secim.csv"), encoding="utf-8"))
             if r["bolum"] == "test" and r["etiket"] != ortak.ISARET_YOK]
        videolar = [os.path.join(a.klasor, "test", r["klip"] + "_color.mp4") for r in s]
    else:
        videolar = [str(v) for _, v in ortak.videolari_listele(a.klasor)]
    if a.sinir:
        videolar = videolar[::max(1, len(videolar) // a.sinir)][:a.sinir]
    print(f"{len(videolar)} video, kırpma {a.kirp}", flush=True)
    with mp.Pool(a.surec, initializer=_baslat) as p:
        sonuclar = []
        for i, r in enumerate(p.imap_unordered(klip, [(v, a.kirp, a.dirseksiz) for v in videolar])):
            sonuclar.append(r)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(videolar)}", flush=True)
    tablo = ozetle(sonuclar)
    yazdir(tablo)
    if a.json:
        json.dump(dict(kirp=a.kirp, tablo=tablo, videolar=len(videolar), ham=sonuclar), open(a.json, "w"))

if __name__ == "__main__":
    main()
