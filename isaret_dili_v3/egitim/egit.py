# egit.py — zaman modelini eğitir (iskelet + el noktaları), ölçer ve kaydeder (v3: Türk İşaret Dili, AUTSL).
# Kullanım:  python egitim/egit.py <özellik klasörü> [--deney S6b] [--ek ozellik_kirpik] [--cv] [--tohumlar 0,1,2]
#                           [--cihaz cuda] [--cikti zaman_modeli.pt]
#   Son model (10 Aralık 2026): python egitim/egit.py ozellik --deney S6b --ek ozellik_kirpik --cihaz cuda
#   --deney:    hangi ayarla eğitileceği (aşağıdaki DENEYLER; varsayılan S6b = son model)
#   --ek:       kart kadrajıyla kesilmiş kliplerin özellikleri (ozellik_cikar.py --kirp): havuza katılır
#   --cv:       eğitim havuzunda (AUTSL train + val, 37 işaretçi) işaretçiye göre gruplu 5 katlı çapraz doğrulama
#   --tohumlar: her tohumla bir model; son model üç modelin ortalamasıdır (topluluk: logit'lerin ortalaması,
#               disari_aktar.py tek ONNX'e koyar; çapraz doğrulamada tek modelden ~1 puan iyi, kartta ~0,2 ms)
# AUTSL'in test bölümü (6 işaretçi, eğitimde hiç kullanılmaz) ayrılmış test setidir; her zaman ayrıca ölçülür.
# Çıktı (--cv yoksa): zaman_modeli.pt ve ekrana doğruluk + karışıklık matrisi.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import glob
import os
import pickle

import numpy as np
import torch
import torch.nn as nn

import ortak
from ortak import ISARET_YOK, KELIMELER, P

KELIME20 = KELIMELER[:-1]
CIHAZ = "cpu"            # --cihaz cuda: eğitim ve tahmin GPU'da (çok deney aynı anda çalışırken boş çekirdekler için)

# Deney merdiveni: her basamak bir kararın etkisini ölçer (karsilastir.py).
#   fps:   zaman modelinin kare hızı (7,5 = v2; 15 = v3), n: pencere (kare); ikisi de ≈ 2,1 s
#   el:    el kırpması: "a53" = v2 (tam açıyla döndürme, A53'te), "q90" = v3 (model içinde, 90°'lik adımlar),
#          "yok" = döndürmesiz, None = el yok (yalnız iskelet); "avuc" / "avuct": kutu avuç bulucudan (takipsiz /
#          takipli), kırpma q90 gibi model içinde
#   yok:   "işaret yok" sınıfı var mı (21 sınıf); yoksa 20 kelime
#   genisleme, katman: zaman modelinin evrişimleri (ortak.ZamanModeli)
DENEYLER = {
    "S0": dict(fps=7.5, n=16, el=None, yok=False),                 # yalnız iskelet, v2 ayarı
    "S1": dict(fps=7.5, n=16, el="a53", yok=False),                # v2 hattı (eski model) AUTSL'de
    "S2": dict(fps=15, n=32, el="a53", yok=False),                 # + 15 FPS (aynı model yapısı)
    "S2g": dict(fps=15, n=32, el="a53", yok=False, genisleme=2),   # + 15 FPS, genişlemeli evrişim
    "S2k": dict(fps=15, n=32, el="a53", yok=False, katman=2),      # + 15 FPS, iki ortak katman
    # S2k çapraz doğrulamada S2'den iyi çıktı (0,919 -> 0,932, p < 0,0001): sonraki basamaklar iki ortak katmanla
    "S3": dict(fps=15, n=32, el="q90", yok=False, katman=2),       # S2k + model içi kırpma (90°'lik adımlar)
    "S3y": dict(fps=15, n=32, el="yok", yok=False, katman=2),      # S2k, döndürmesiz kırpma (karşılaştırma)
    "S4": dict(fps=15, n=32, el="q90", yok=True, katman=2),        # S3 + "işaret yok" sınıfı (v3'ün ilk modeli)
    # El kırpması iskeletten bağımsız avuç bulucudan (el_bulucu.py): kamera yakın/alçakken dirsekler kadraj dışında
    # kalınca iskeletten kurulan kutu eli kaçırıyordu (docs/SORUNLAR.md)
    "S5": dict(fps=15, n=32, el="avuct", yok=True, katman=2),      # S4, takip + avuç bulucu + iskelet yedeği (son model)
    "S5a": dict(fps=15, n=32, el="avuc", yok=True, katman=2),      # S4, avuç bulucu, takipsiz (karşılaştırma)
    # "el var" eşiği (ortak.EL_VAR_ESIK, 0,5): düşürülünce el modelinin emin olmadığı eller de özelliğe girer
    "S5e4": dict(fps=15, n=32, el="avuct", yok=True, katman=2, el_var_esik=0.4),
    "S5e3": dict(fps=15, n=32, el="avuct", yok=True, katman=2, el_var_esik=0.3),
    # S6: iyileştirme deneyleri (S5 üzerine; tek değişiklik ya da birleşimler). Gruplu CV (2 tohum, 60 dönem):
    # S5 0,855; S6h 0,861; S6y 0,886; S6f 0,870; S6d 0,850; S6x 0,851; S6u 0,857; S6c 0,902; S6cx 0,902; S6a 0,901;
    # S6m 0,862; S6mg 0,878; S6mc 0,899; S6gc 0,909; S6gcu 0,913; S6b 0,918 (son model, --ek ozellik_kirpik ile)
    "S6h": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="hiz"),
    "S6y": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="ayna"),
    "S6f": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="afin"),
    "S6d": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="eldus"),
    "S6c": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="hiz,ayna,afin,eldus"),
    "S6m": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4]),
    "S6mg": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4], gizli=192, dal_gizli=48),
    "S6mc": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4], cogalt="hiz,ayna,afin,eldus"),
    "S6x": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="maske"),
    "S6u": dict(fps=15, n=32, el="avuct", yok=True, katman=2, mixup=0.5),
    "S6cx": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="hiz,ayna,afin,eldus,maske", mixup=0.5),
    "S6gc": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4], gizli=192, dal_gizli=48,
                 cogalt="hiz,ayna,afin,eldus,maske"),
    "S6gcu": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4], gizli=192, dal_gizli=48,
                  cogalt="hiz,ayna,afin,eldus,maske", mixup=0.5),
    "S6b": dict(fps=15, n=32, el="avuct", yok=True, genislemeler=[1, 2, 4, 4], gizli=256, dal_gizli=64, birakma=0.4,
                cogalt="hiz,ayna,afin,eldus,maske", mixup=0.5),
    # S6bi: S6b, el kutuları kartın varsayılan yolundan (takip + iskelet kutusu, avuç bulucusuz)
    "S6bi": dict(fps=15, n=32, el="iskt", yok=True, genislemeler=[1, 2, 4, 4], gizli=256, dal_gizli=64, birakma=0.4,
                 cogalt="hiz,ayna,afin,eldus,maske", mixup=0.5),
    "S6a": dict(fps=15, n=32, el="avuct", yok=True, katman=2, cogalt="hiz,ayna,afin,eldus", eniyilestirici="adamw"),
}
DONEM = 200
KAYMA = 0.4              # eğitimde pencere ±0,4 s kaydırılır (v2: 7,5 FPS'te ±3 kare; kısa klipte baş da dolar)
YOK_ORAN = 0.25          # eğitimde her dönemde "işaret yok" örneklerinin oranı (geri kalanı 20 kelime)
DURGUN_ORAN = 0.3        # "işaret yok" örneklerinin bu kadarı durgun pencere (işaret öncesi/sonrası duruş)
BOS_ORAN = 0.05          # ... bu kadarı kişisiz pencere


def iskelet_dizisi(noktalar, kutu, var):
    """Klibin karelerini sırayla IskeletIzleyici'den geçirir (kartta da canlı olarak böyle): [T, P]."""
    iz = ortak.IskeletIzleyici()
    return np.stack([iz.adim(noktalar[t] if var[t] else None, kutu[t]) for t in range(len(var))])


def el_dizisi(noktalar, var, fark):
    """[T, 2, 21, 3], [T, 2], [T, 2] -> [T, E]: sol ve sağ elin özellikleri (ortak.el_ozelligi; kartta da aynı)."""
    return np.stack([np.concatenate([ortak.el_ozelligi(noktalar[t, e], var[t, e], float(fark[t, e]))
                                     for e in range(2)]) for t in range(len(var))])


def kare_sirasi(T, fps):
    """15 FPS özelliklerden fps'e göre kareler: 15 -> hepsi; 7,5 -> çift kareler (kart int(süre * 7,5) seçer)."""
    if fps == 15:
        return np.arange(T)
    return np.arange(0, T, 2)[:max(1, T // 2)]


def veri_yukle(klasor, el="q90", fps=15, el_var_esik=None):
    """Özellik dosyaları -> klipler (önbellekli). El türü bu klipte yoksa el = None sayılır.
    el_var_esik: el özelliğinin "el var" eşiği (verilmezse ortak.EL_VAR_ESIK); kartta da aynısı kullanılmalı."""
    if el_var_esik is not None and el_var_esik != ortak.EL_VAR_ESIK:
        eski = ortak.EL_VAR_ESIK
        ortak.EL_VAR_ESIK = el_var_esik
        try:
            return veri_yukle(klasor, el, fps)
        finally:
            ortak.EL_VAR_ESIK = eski
    ek = "" if ortak.EL_VAR_ESIK == 0.5 else f"_v{ortak.EL_VAR_ESIK:g}"
    onbellek = os.path.join(klasor, f"_onbellek_{el}_{fps}{ek}.pkl")
    dosyalar = sorted(f for f in glob.glob(os.path.join(klasor, "*.npz")) if not f.endswith(".part.npz"))
    if os.path.exists(onbellek):
        with open(onbellek, "rb") as f:
            klipler = pickle.load(f)
        if len(klipler) == len(dosyalar):
            return klipler
    klipler = []
    for yol in dosyalar:
        d = np.load(yol)
        sira = kare_sirasi(len(d["var"]), fps)
        isk = iskelet_dizisi(d["noktalar"][sira], d["kutu"][sira], d["var"][sira])
        if el is not None and f"el_{el}_noktalar" in d.files:
            fark = d[f"el_{el}_fark"][sira]
            e = el_dizisi(d[f"el_{el}_noktalar"][sira], d[f"el_{el}_var"][sira], fark)
        else:
            e = np.zeros((len(sira), ortak.E), np.float32)
        etiket = str(d["etiket"])
        klipler.append(dict(dosya=os.path.basename(yol), bolum=str(d["bolum"]), isaretci=ortak.isaretci_adi(str(d["klip"])),
                            kelime=etiket, etiket=KELIMELER.index(etiket), autsl_ad=str(d["autsl_ad"]),
                            olumsuz_grup=str(d["olumsuz_grup"]), iskelet=isk.astype(np.float32),
                            el=e.astype(np.float32), el_var=el is not None and f"el_{el}_noktalar" in d.files,
                            k640=d["k640"][sira], var=d["var"][sira]))
    with open(onbellek, "wb") as f:
        pickle.dump(klipler, f)
    return klipler


def test_mi(k):
    return k["bolum"] == "test"


# ---- "işaret yok" için durgun ve kişisiz pencereler ----

def durgun_kareler(k):
    """Klibin işaret öncesi ve sonrası duruş kareleri: iki bilek de dirseklerin altında (ya da görünmüyor) ve
    kişi görünüyor. AUTSL kliplerinin başı ve sonu çoğunlukla böyledir. Dönüş: kare sıraları."""
    sec = []
    for t in range(len(k["var"])):
        if not k["var"][t]:
            continue
        n = k["k640"][t]
        asagi = True
        for bilek, dirsek, _ in ortak.EL_KOL:
            if n[bilek, 2] >= ortak.EL_ESIK and n[dirsek, 2] >= ortak.EL_ESIK and n[bilek, 1] < n[dirsek, 1] + 5:
                asagi = False
        if asagi:
            sec.append(t)
    return sec


def durgun_pencere(k, rng, n):
    """Durgun bir pencere: klibin baştaki ya da sondaki duruş karelerinden (yalnız kesintisiz baş/son dizisi),
    gerekirse tekrarlanarak n kare. Bulunamazsa None."""
    sec = set(durgun_kareler(k))
    T = len(k["var"])
    bas = [t for t in range(T) if all(u in sec for u in range(t + 1))]
    son = [t for t in range(T) if all(u in sec for u in range(t, T))]
    adaylar = [s for s in (bas, son) if len(s) >= 2]
    if not adaylar:
        return None
    s = adaylar[int(rng.integers(len(adaylar)))]
    sira = np.array([s[i % len(s)] for i in range(n)]) if rng.random() < 0.5 else \
        np.array(sorted(rng.choice(s, n, replace=True)))
    return k["iskelet"][sira], k["el"][sira]


def pencere(k, baslangic, n):
    return ortak.pencere_al(k["iskelet"], baslangic, n), ortak.pencere_al(k["el"], baslangic, n)


# ---- Veri çoğaltma (ayar["cogalt"]: virgülle "hiz,ayna,afin,eldus"; Kaggle GISLR çözümlerindeki türden) ----
EL_X = np.arange(0, 2 * 20, 2)            # tek elin özelliğinde x'lerin yeri (y'ler +1, son eleman "el var")


def hizli_pencere(k, b, n, rng, aralik=(0.75, 1.33)):
    """Hız çoğaltması: pencere merkezinin çevresinden s hızıyla n kare (s>1: işaret daha hızlı)."""
    T = len(k["iskelet"])
    s = float(np.exp(rng.uniform(np.log(aralik[0]), np.log(aralik[1]))))
    orta = b + (n - 1) / 2
    sira = np.clip(np.round(orta + (np.arange(n) - (n - 1) / 2) * s), 0, T - 1).astype(int)
    return k["iskelet"][sira].T[:, :, None].copy(), k["el"][sira].T[:, :, None].copy()


def ayna(xi, xe):
    """Yatay çevirme (solak işaretçi): iskelette x işaret değiştirir, sol/sağ yer değiştirir; ellerde iki el yer
    değiştirir ve x'ler işaret değiştirir (özellik önkol yönünde: yansımada açılar da ters döner)."""
    xi = ortak.iskelet_ayna(xi[:, :, 0].T).T[:, :, None].copy()
    sol, sag = xe[:ortak.EL_OZ].copy(), xe[ortak.EL_OZ:].copy()
    for el in (sol, sag):
        el[EL_X] *= -1
    return xi, np.concatenate([sag, sol])


def afin(xi, xe, rng):
    """İskelete ölçek (±%15), dönme (±10°) ve kayma (±0,1 omuz genişliği); ellere ölçek (±%10) ve dönme (±10°).
    Görünmeyen noktalar (sıfır) sıfır kalır."""
    xi, xe = xi.copy(), xe.copy()
    s = rng.uniform(0.85, 1.15); a = np.deg2rad(rng.uniform(-10, 10)); t = rng.uniform(-0.1, 0.1, 2)
    x, y = xi[0:3 * ortak.NOKTA:3], xi[1:3 * ortak.NOKTA:3]
    m = xi[2:3 * ortak.NOKTA:3] >= 0.2
    c, si = np.cos(a), np.sin(a)
    xi[0:3 * ortak.NOKTA:3] = np.where(m, s * (c * x - si * y) + t[0], 0)
    xi[1:3 * ortak.NOKTA:3] = np.where(m, s * (si * x + c * y) + t[1], 0)
    for o in (0, ortak.EL_OZ):
        if not xe[o + ortak.EL_OZ - 1].any():
            continue
        s = rng.uniform(0.9, 1.1); a = np.deg2rad(rng.uniform(-10, 10)); c, si = np.cos(a), np.sin(a)
        x, y = xe[o + EL_X].copy(), xe[o + EL_X + 1].copy()
        var = xe[o + ortak.EL_OZ - 1] > 0
        xe[o + EL_X] = np.where(var, s * (c * x - si * y), 0)
        xe[o + EL_X + 1] = np.where(var, s * (si * x + c * y), 0)
    return xi, xe


def zaman_maskesi(xi, xe, rng):
    """Zaman maskesi: rastgele 2-6 karelik bir aralık sıfırlanır (kişi kısa süre bulunamamış gibi)."""
    xi, xe = xi.copy(), xe.copy()
    n = xi.shape[1]
    u = int(rng.integers(2, 7)); b = int(rng.integers(0, n - u))
    xi[:, b:b + u] = 0
    xe[:, b:b + u] = 0
    return xi, xe


def el_dusur(xe, rng):
    """Kartta el bazı karelerde bulunamaz: bir elin rastgele bir kare aralığı (2-12 kare) sıfırlanır."""
    xe = xe.copy()
    n = xe.shape[1]
    o = int(rng.integers(2)) * ortak.EL_OZ
    u = int(rng.integers(2, 13)); b = int(rng.integers(0, max(1, n - u)))
    xe[o:o + ortak.EL_OZ, b:b + u] = 0
    return xe


# ---- Eğitim ----

def model_kur(ayar):
    return ortak.ZamanModeli(len(KELIMELER) if ayar["yok"] else len(KELIME20),
                             giris="iskelet" if ayar["el"] is None else "iskelet+el", **ortak.model_ayari(ayar))


def girdi(model, xi, xe):
    return model(xi) if model.giris == "iskelet" else model(xi, xe)


def egit(klipler, ayar, tohum=0, donem=DONEM, gurultu=0.02, izle=None):
    """klipler: eğitim havuzu (20 kelime ve ayar["yok"] ise "işaret yok" klipleri).
    izle: (klipler, ad) listesi; verilirse her dönemde kayıp ve doğruluk kaydedilir (öğrenme eğrisi)."""
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    n, fps = ayar["n"], ayar["fps"]
    kayma = int(round(KAYMA * fps))
    model = model_kur(ayar).to(CIHAZ)
    hedef = [k for k in klipler if k["kelime"] != ISARET_YOK]
    olumsuz = [k for k in klipler if k["kelime"] == ISARET_YOK] if ayar["yok"] else []
    durgun_kaynak = hedef + olumsuz
    yok_oran = ayar.get("yok_oran", YOK_ORAN)
    yok_say = int(round(len(hedef) * yok_oran / (1 - yok_oran))) if ayar["yok"] else 0
    if ayar.get("eniyilestirici") == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=ayar.get("lr", 2e-3), weight_decay=ayar.get("wd", 0.05))
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, donem)
    yok_etiket = KELIMELER.index(ISARET_YOK)
    agirlik = None
    if ayar.get("yok_agirlik") is not None:     # "işaret yok" sınıfının kayıp ağırlığı (öbürleri 1)
        agirlik = torch.ones(len(KELIMELER))
        agirlik[yok_etiket] = float(ayar["yok_agirlik"])
        agirlik = agirlik.to(CIHAZ)
    kayip_f = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=0.1)
    cogalt = set(filter(None, ayar.get("cogalt", "").split(",")))
    gecmis = []
    for d in range(donem):
        model.train()
        ornekler = []                       # (iskelet [P,n,1], el [E,n,1], etiket)
        kat = ayar.get("kelime_kat", 1)     # kelime klipleri kat kez (kesirli kısım rastgele klipler); işaret yok sayısı aynı
        tekrar = hedef * int(kat) + [hedef[i] for i in rng.permutation(len(hedef))[:int(round(len(hedef) * (kat % 1)))]]
        for k in tekrar if kat != 1 else hedef:
            T = len(k["iskelet"])
            b = ortak.orta_baslangic(T, n) + int(rng.integers(-kayma, kayma + 1))
            pw = hizli_pencere(k, b, n, rng) if "hiz" in cogalt and rng.random() < 0.5 else pencere(k, b, n)
            ornekler.append(pw + (k["etiket"],))
        for _ in range(yok_say):
            r = rng.random()
            if r < BOS_ORAN:
                ornekler.append((np.zeros((P, n, 1), np.float32), np.zeros((ortak.E, n, 1), np.float32), yok_etiket))
                continue
            if r < BOS_ORAN + DURGUN_ORAN:
                pw = None
                while pw is None:
                    pw = durgun_pencere(durgun_kaynak[int(rng.integers(len(durgun_kaynak)))], rng, n)
                ornekler.append((pw[0].T[:, :, None].copy(), pw[1].T[:, :, None].copy(), yok_etiket))
                continue
            k = olumsuz[int(rng.integers(len(olumsuz)))]
            T = len(k["iskelet"])
            b = ortak.orta_baslangic(T, n) + int(rng.integers(-kayma, kayma + 1))
            pw = hizli_pencere(k, b, n, rng) if "hiz" in cogalt and rng.random() < 0.5 else pencere(k, b, n)
            ornekler.append(pw + (yok_etiket,))
        if cogalt - {"hiz"}:
            for i, (xi, xe, y) in enumerate(ornekler):
                if "ayna" in cogalt and rng.random() < 0.5:
                    xi, xe = ayna(xi, xe)
                if "afin" in cogalt and rng.random() < 0.7:
                    xi, xe = afin(xi, xe, rng)
                if "eldus" in cogalt and rng.random() < 0.3:
                    xe = el_dusur(xe, rng)
                if "maske" in cogalt and rng.random() < 0.3:
                    xi, xe = zaman_maskesi(xi, xe, rng)
                ornekler[i] = (xi, xe, y)
        sira = rng.permutation(len(ornekler))
        toplam_kayip = 0.0
        for i in range(0, len(sira), 16):
            grup = [ornekler[j] for j in sira[i:i + 16]]
            xi = np.stack([g[0] for g in grup])
            xe = np.stack([g[1] for g in grup])
            xi = xi + rng.normal(0, gurultu, xi.shape).astype(np.float32) * (xi != 0)
            xe = xe + rng.normal(0, gurultu, xe.shape).astype(np.float32) * (xe != 0)
            y = torch.tensor([g[2] for g in grup])
            if ayar.get("mixup") and rng.random() < ayar["mixup"]:
                # mixup: grup kendi karışık sırasıyla harmanlanır, etiketler de aynı oranda (yumuşak hedef)
                lam = float(rng.beta(0.4, 0.4)); j = rng.permutation(len(grup))
                xi = lam * xi + (1 - lam) * xi[j]; xe = lam * xe + (1 - lam) * xe[j]
                yy = torch.nn.functional.one_hot(y, model.ortak[-1].out_features).float()
                y = lam * yy + (1 - lam) * yy[j]
            kayip = kayip_f(girdi(model, torch.from_numpy(xi.astype(np.float32)).to(CIHAZ),
                                  torch.from_numpy(xe.astype(np.float32)).to(CIHAZ)), y.to(CIHAZ))
            opt.zero_grad()
            kayip.backward()
            opt.step()
            toplam_kayip += kayip.item() * len(grup)
        plan.step()
        if izle:
            kayit = {"donem": d + 1, "egitim_kaybi": toplam_kayip / len(ornekler)}
            for liste, ad in izle:
                p = tahmin(model, liste, ayar)
                g = np.array([k["etiket"] for k in liste])
                kayit[f"{ad}_kayip"] = float(-np.log(np.clip(p[np.arange(len(g)), g], 1e-9, 1)).mean())
                kayit[f"{ad}_dogruluk"] = float((p.argmax(1) == g).mean())
            gecmis.append(kayit)
    model.eval()
    model = model.cpu()
    model.gecmis = gecmis
    return model


@torch.no_grad()
def tahmin(model, klipler, ayar, toplu=256):
    """Her klibin orta penceresi (kartta da böyle) -> olasılıklar [n, K]."""
    was = model.training
    model.eval()
    n = ayar["n"]
    cikti = []
    for i in range(0, len(klipler), toplu):
        grup = klipler[i:i + toplu]
        pw = [pencere(k, ortak.orta_baslangic(len(k["iskelet"]), n), n) for k in grup]
        xi = torch.from_numpy(np.stack([p[0] for p in pw]))
        xe = torch.from_numpy(np.stack([p[1] for p in pw]))
        cikti.append(torch.softmax(girdi(model, xi, xe), 1).numpy())
    model.train(was)
    return np.concatenate(cikti) if cikti else np.zeros((0, model.ortak[-1].out_features), np.float32)


@torch.no_grad()
def tahmin_pencereler(model, pencereler, toplu=256):
    """Hazır pencereler [(iskelet [P,n,1], el [E,n,1]), ...] -> olasılıklar [n, K]."""
    model.eval()
    cikti = []
    for i in range(0, len(pencereler), toplu):
        grup = pencereler[i:i + toplu]
        xi = torch.from_numpy(np.stack([p[0] for p in grup]))
        xe = torch.from_numpy(np.stack([p[1] for p in grup]))
        cikti.append(torch.softmax(girdi(model, xi, xe), 1).numpy())
    return np.concatenate(cikti) if cikti else np.zeros((0, model.ortak[-1].out_features), np.float32)


def durgun_test_pencereleri(klipler, n, tohum=123):
    """Değerlendirme için "işaret yok" pencereleri: her klipten (varsa) bir durgun pencere. Dönüş: liste."""
    rng = np.random.default_rng(tohum)
    sonuc = []
    for k in klipler:
        pw = durgun_pencere(k, rng, n)
        if pw is not None:
            sonuc.append((pw[0].T[:, :, None].copy(), pw[1].T[:, :, None].copy()))
    return sonuc


def gruplu_katlar(klipler, kat=5, tohum=0):
    """İşaretçiye göre gruplu katlar: bir işaretçinin bütün klipleri aynı katta; katlar 20 kelimenin klip sayısınca
    dengeli ("işaret yok" klipleri sayılmaz: 20 ve 21 sınıflı deneyler aynı katlarla karşılaştırılır)."""
    rng = np.random.default_rng(tohum)
    adlar = sorted({k["isaretci"] for k in klipler})
    rng.shuffle(adlar)
    boyut = {g: sum(k["isaretci"] == g and k["kelime"] != ISARET_YOK for k in klipler) for g in adlar}
    toplam = np.zeros(kat)
    atama = {}
    for g in sorted(adlar, key=lambda x: -boyut[x]):      # kararlı sıralama: eşitlerde karıştırılmış sıra
        f = int(np.argmin(toplam))
        atama[g] = f
        toplam[f] += boyut[g]
    return np.array([atama[k["isaretci"]] for k in klipler])


def capraz_dogrulama(havuz, ayar, tohumlar=(0, 1, 2), kat=5, donem=DONEM):
    """Gruplu çapraz doğrulama: her klip, kendi işaretçisini hiç görmemiş bir modelle tahmin edilir.
    Dönüş: olasılıklar [tohum, klip, K]."""
    sonuc = []
    for tohum in tohumlar:
        katlar = gruplu_katlar(havuz, kat, tohum)
        p = np.zeros((len(havuz), len(KELIMELER) if ayar["yok"] else len(KELIME20)), np.float32)
        for f in range(kat):
            egitim = [k for k, a in zip(havuz, katlar) if a != f]
            deneme = [k for k, a in zip(havuz, katlar) if a == f]
            p[katlar == f] = tahmin(egit(egitim, ayar, tohum, donem), deneme, ayar)
        sonuc.append(p)
    return np.array(sonuc)


def havuz_ve_test(klasor, ayar):
    klipler = veri_yukle(klasor, ayar["el"] or "q90", ayar["fps"], ayar.get("el_var_esik"))
    if not ayar["yok"]:
        klipler = [k for k in klipler if k["kelime"] != ISARET_YOK]
    return [k for k in klipler if not test_mi(k)], [k for k in klipler if test_mi(k)]


def karisiklik(gercek, tahmin_, K):
    m = np.zeros((K, K), int)
    for g, t in zip(gercek, tahmin_):
        m[g, t] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--deney", default="S6b", choices=sorted(DENEYLER))
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--tohumlar", default="0,1,2", help="virgülle; tek model için 0")
    ap.add_argument("--donem", type=int, default=DONEM)
    ap.add_argument("--cikti", default="zaman_modeli.pt")
    ap.add_argument("--cihaz", default="cpu", help="cpu ya da cuda")
    ap.add_argument("--ek", default=None, help="ek özellik klasörü (ör. ozellik_kirpik: kart kadrajı): eğitim havuzuna "
                    "katılır, ayrılmış testi ayrıca ölçülür")
    a = ap.parse_args()
    global CIHAZ
    CIHAZ = a.cihaz
    torch.set_num_threads(1)        # küçük model: tek iş parçacığı en hızlısı
    ayar = DENEYLER[a.deney]
    havuz, test = havuz_ve_test(a.klasor, ayar)
    ek_test = []
    if a.ek:
        ek_havuz, ek_test = havuz_ve_test(a.ek, ayar)
        for k in ek_havuz + ek_test:
            k["ek"] = True
        havuz = havuz + ek_havuz
    print(f"{a.deney} {ayar}: eğitim havuzu {len(havuz)} klip ({len({k['isaretci'] for k in havuz})} işaretçi), "
          f"ayrılmış test {len(test)} klip ({len({k['isaretci'] for k in test})} işaretçi)")
    if a.cv:
        p = capraz_dogrulama(havuz, ayar, tohumlar=[int(t) for t in a.tohumlar.split(",")], donem=a.donem)
        g = np.array([k["etiket"] for k in havuz])
        d = (p.argmax(2) == g[None])
        print(f"çapraz doğrulama doğruluğu: {d.mean():.3f} (tohumlara göre {d.mean(1).round(3).tolist()})")
        if a.ek:
            e = np.array([bool(k.get("ek")) for k in havuz])
            print(f"  normal kadraj {d[:, ~e].mean():.3f}, ek ({a.ek}) {d[:, e].mean():.3f}")
        return
    tohumlar = [int(t) for t in a.tohumlar.split(",")]
    modeller, logp = [], []
    g = np.array([k["etiket"] for k in test])
    for t in tohumlar:
        modeller.append(egit(havuz, ayar, t, a.donem))
        logp.append(np.log(np.clip(tahmin(modeller[-1], test, ayar), 1e-9, 1)))
        if len(tohumlar) > 1:
            q = logp[-1].argmax(1)
            print(f"  tohum {t}: ayrılmış test doğruluğu (bütün klipler) {(q == g).mean():.3f}")
    if ek_test:
        ge = np.array([k["etiket"] for k in ek_test])
        pe = np.mean([np.log(np.clip(tahmin(m, ek_test, ayar), 1e-9, 1)) for m in modeller], 0).argmax(1)
        he = ge != KELIMELER.index(ISARET_YOK)
        print(f"ek ayrılmış test ({a.ek}, {len(ek_test)} klip): kelime {(pe[he] == ge[he]).mean():.3f}, işaret olmayana "
              f"'işaret yok' {(pe[~he] == ge[~he]).mean():.3f}, genel {(pe == ge).mean():.3f}")
    p = np.mean(logp, 0).argmax(1)              # topluluk: logit'lerin ortalaması (ONNX'teki gibi)
    yok = KELIMELER.index(ISARET_YOK)
    h = g != yok
    print(f"ayrılmış test, {len(KELIME20)} kelime: doğruluk {(p[h] == g[h]).mean():.3f} ({(p[h] == g[h]).sum()}/{h.sum()})"
          + (f", 'işaret yok' dediği {(p[h] == yok).mean():.3f}" if ayar["yok"] else ""))
    if ayar["yok"] and (~h).any():
        print(f"ayrılmış test, işaret olmayan {(~h).sum()} klip: 'işaret yok' dediği {(p[~h] == yok).mean():.3f}")
    K = len(KELIMELER) if ayar["yok"] else len(KELIME20)
    m = karisiklik(g[g < K], p[g < K], K)
    print("karışıklık (satır: gerçek, sütun: tahmin):")
    for i in range(K):
        print(f"  {KELIMELER[i][:8]:>8s} " + " ".join(f"{x:3d}" if x else "  ." for x in m[i]))
    torch.save({"durumlar": [m.state_dict() for m in modeller], "tohumlar": tohumlar, "donem": a.donem,
                "ayar": ayar, "deney": a.deney, "siniflar": KELIMELER if ayar["yok"] else KELIME20}, a.cikti)
    print("kaydedildi:", a.cikti)


if __name__ == "__main__":
    main()
