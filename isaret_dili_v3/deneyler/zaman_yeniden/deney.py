# deney.py — zaman modelini kartın yoluyla yeniden eğitme deneyi (14 Aralık 2026). S6b düzeni (egit.DENEYLER["S6b"]),
# değişen yalnız eğitim havuzu: el türü, karma bozulmalı kopyalar, geniş "işaret yok" havuzu.
# Model seçimi AUTSL doğrulama bölümünde (6 işaretçi; seçim aşamasında eğitimden çıkarılır). AUTSL test bölümü
# eğitime hiçbir aşamada girmez; yalnız ölçülür.
#
# Kullanım (ozellik_env, isaret_dili_v3/ içinde):
#   python deneyler/zaman_yeniden/deney.py <hücre> --el iskt|avuct|karisik [--karma] [--olumsuz] [--tam-val]
#          --tohum 0 [--cihaz cuda] [--veri <kök>] [--ek-veri <kök> ...] [--cikti <klasör>]
#   --el karisik: her klip iki kez, hem iskt hem avuct el özellikleriyle (kartın iskelet_takip_avuc yolu ikisinin
#     karışımı)
#   --karma: eğitim kliplerinin üçte birinin karma bozulmalı kopyaları (tam ve kart kadrajı)
#   --olumsuz: AUTSL eğitim bölümünden 207 başka işaretin 2070 klibi "işaret yok" olarak (egitim/olumsuz_indir.py);
#     sınıf listesindeki (ortak.KELIMELER) bir kelimenin klibi olumsuz sayılmaz
#   --tam-val: son model: doğrulama bölümü de eğitime girer (doğrulama ölçümü bu durumda anlamsız)
#   --ek-veri: aynı alt klasör düzeninde ek kökler (39 kelime dalı: yeni 20 kelimenin klipleri; test klipleri
#     yalnız ölçüm kümelerine girer)
# Kök düzeni: ozellik_iskt/ (tam), kirpik_iskt/ (kart kadrajı), karma_iskt/, karma_kirpik_iskt/, olumsuz_iskt/,
#   olumsuz_kirpik_iskt/ (her biri ozellik_cikar.py --turler avuct,iskt çıktısı).
# Çıktı: <çıktı>/<hücre>__t<tohum>.npz (her ölçüm kümesinin olasılıkları) ve .pt (egit.py biçimi).
# Ölçüm kümeleri: {dog,test}_{tam,kart}_{iskt,avuct}; 19 kelimenin test kümeleri deneyler/el_ust_sinir/yol_olc.py'nin
# klasörlerinden (aynı 426 klip, aynı çıkarım).
# 15 Aralık (canlı kliplerle düzeltme):
#   --yok-oran r: her dönemde "işaret yok" örneklerinin oranı (egit.YOK_ORAN, varsayılan 0,25)
#   --yok-agirlik w: kayıpta "işaret yok" sınıfının ağırlığı (öbür sınıflar 1; verilmezse ağırlıksız)
#   --kelime-kat k: her dönemde kelime klipleri k kez örneklenir (1,5: hepsi bir kez + rastgele yarısı); "işaret yok"
#     örneklerinin sayısı ve havuzu değişmez
#   --canli <kök>: kendi kameramızla çekilmiş klipler (<kök>/ozellik_iskt, kırpmasız 512x384). "train" bölümü havuza
#     --canli-tekrar kez girer; "test" bölümü (sınıf başına ada göre son 2, işaret yok son 8) yalnız test_canli_*
#     kümelerinde ölçülür, eğitime ve seçime girmez.
#   ZAMAN_VERI / ZAMAN_TEST ortam değişkenleri yolları değiştirir (Colab: colab_s7_canli.ipynb).
import argparse
import os
import sys
import time

import numpy as np
import torch

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402
import egit    # noqa: E402
import ortak   # noqa: E402

VERI = os.environ.get("ZAMAN_VERI", os.path.expanduser("~/isaret_v3_calisma/yeniden_egitim"))
TEST = os.environ.get("ZAMAN_TEST", os.path.expanduser("~/isaret_v3_calisma/el_ust_sinir"))
ALT = dict(tam="ozellik_iskt", kart="kirpik_iskt", karma_tam="karma_iskt", karma_kart="karma_kirpik_iskt",
           olumsuz_tam="olumsuz_iskt", olumsuz_kart="olumsuz_kirpik_iskt")


def yukle(klasor, el, fps=15):
    if not os.path.isdir(klasor):
        return []
    k = egit.veri_yukle(klasor, el, fps)
    for x in k:     # önbellek başka sınıf listesiyle (39 kelime dalı) yazılmış olabilir: etiket kelimeden
        x["etiket"] = ortak.KELIMELER.index(x["kelime"]) if x["kelime"] in ortak.KELIMELER else -1
    eksik = sum(not x["el_var"] for x in k)
    assert eksik == 0, f"{klasor}: {eksik} klipte el_{el} yok"
    assert all(x["etiket"] >= 0 for x in k), f"{klasor}: sınıf listesinde olmayan etiket"
    return k


def olumsuz_suz(k):
    """Geniş olumsuz havuz: sınıf listesindeki bir kelimenin klibi 'işaret yok' sayılmaz."""
    return [x for x in k if x["autsl_ad"] not in ortak.KELIMELER]


def kumeler_kur(kokler, canli=None):
    kumeler = {}
    if canli:
        for el in ("iskt", "avuct"):
            kumeler[f"test_canli_{el}"] = [x for x in yukle(f"{canli}/ozellik_iskt", el) if egit.test_mi(x)]
    for kd in ("tam", "kart"):
        for el in ("iskt", "avuct"):
            kumeler[f"dog_{kd}_{el}"] = [x for r in kokler for x in yukle(f"{r}/{ALT[kd]}", el) if x["bolum"] == "val"]
            test = [x for x in yukle(f"{TEST}/{'yol_tam' if kd == 'tam' else 'yol_kirpik'}", el) if egit.test_mi(x)]
            test += [x for r in kokler[1:] for x in yukle(f"{r}/{ALT[kd]}", el) if egit.test_mi(x)]
            kumeler[f"test_{kd}_{el}"] = test
    return kumeler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hucre")
    ap.add_argument("--el", required=True, choices=["iskt", "avuct", "karisik"])
    ap.add_argument("--karma", action="store_true")
    ap.add_argument("--olumsuz", action="store_true")
    ap.add_argument("--tam-val", action="store_true")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--donem", type=int, default=egit.DONEM)
    ap.add_argument("--cihaz", default="cuda")
    ap.add_argument("--veri", default=VERI)
    ap.add_argument("--ek-veri", nargs="*", default=[])
    ap.add_argument("--cikti", default=None)
    ap.add_argument("--yok-oran", type=float, default=None)
    ap.add_argument("--yok-agirlik", type=float, default=None)
    ap.add_argument("--kelime-kat", type=float, default=None)
    ap.add_argument("--canli", default=None)
    ap.add_argument("--canli-tekrar", type=int, default=5)
    a = ap.parse_args()
    egit.CIHAZ = a.cihaz
    torch.set_num_threads(2)
    kokler = [a.veri] + a.ek_veri
    ayar = dict(egit.DENEYLER["S6b"])
    ayar["el"] = "iskt" if a.el == "karisik" else a.el
    if a.yok_oran is not None:
        ayar["yok_oran"] = a.yok_oran
    if a.yok_agirlik is not None:
        ayar["yok_agirlik"] = a.yok_agirlik
    if a.kelime_kat is not None:
        ayar["kelime_kat"] = a.kelime_kat
    turler = ["iskt", "avuct"] if a.el == "karisik" else [a.el]
    kaynak = ["tam", "kart"] + (["karma_tam", "karma_kart"] if a.karma else []) + \
        (["olumsuz_tam", "olumsuz_kart"] if a.olumsuz else [])
    havuz = []
    for r in kokler:
        for ad in kaynak:
            for el in turler:
                k = [x for x in yukle(f"{r}/{ALT[ad]}", el) if not egit.test_mi(x)]
                if ad.startswith("olumsuz"):
                    k = olumsuz_suz(k)
                assert all(x["bolum"] in ("train", "val") for x in k)
                if not a.tam_val:
                    k = [x for x in k if x["bolum"] != "val"]
                havuz += k
    if a.canli:
        for el in turler:
            havuz += [x for x in yukle(f"{a.canli}/ozellik_iskt", el) if x["bolum"] == "train"] * a.canli_tekrar
        kaynak = kaynak + [f"canli x{a.canli_tekrar}"]
    kumeler = kumeler_kur(kokler, a.canli)
    # güvenlik: test klipleri havuzda olamaz (aynı klibin bozulmalı/kesilmiş kopyası da)
    test_klip = {x["dosya"] for k, v in kumeler.items() if k.startswith("test") for x in v}
    assert not {x["dosya"] for x in havuz} & test_klip
    assert not any(x["dosya"].startswith("test") for x in havuz)
    yok = sum(x["kelime"] == ortak.ISARET_YOK for x in havuz)
    print(f"{a.hucre} tohum {a.tohum}: havuz {len(havuz)} (işaret yok {yok}), kaynak {kaynak}, el {turler}, "
          f"{len(ortak.KELIMELER)} sınıf; " + ", ".join(f"{k} {len(v)}" for k, v in kumeler.items()), flush=True)
    t = time.time()
    model = egit.egit(havuz, ayar, a.tohum, a.donem)
    print(f"eğitim {(time.time() - t) / 60:.1f} dk", flush=True)
    sonuc = {}
    for ad, liste in kumeler.items():
        p = egit.tahmin(model, liste, ayar)
        g = np.array([x["etiket"] for x in liste])
        sonuc[f"{ad}_p"], sonuc[f"{ad}_g"] = p, g
        sonuc[f"{ad}_klip"] = np.array([x["dosya"] for x in liste])
        print(f"  {ad}: {(p.argmax(1) == g).mean():.4f}", flush=True)
    cikti = a.cikti or f"{a.veri}/sonuc"
    os.makedirs(cikti, exist_ok=True)
    yol = f"{cikti}/{a.hucre}__t{a.tohum}"
    np.savez_compressed(yol + ".npz", **sonuc)
    torch.save({"durumlar": [model.state_dict()], "tohumlar": [a.tohum], "donem": a.donem, "ayar": ayar,
                "deney": f"S6b_{a.hucre}", "siniflar": ortak.KELIMELER, "havuz": kaynak, "el_turleri": turler,
                "tam_val": a.tam_val, "canli": a.canli and a.canli_tekrar}, yol + ".pt")
    print("kaydedildi:", yol)


if __name__ == "__main__":
    main()
