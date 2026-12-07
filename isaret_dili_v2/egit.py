# egit.py — zaman modelini eğitir (iskelet + el noktaları; deneylerde CNN vektörleri), ölçer ve kaydeder.
# Kullanım:  python egit.py <özellik klasörü> [--deney A3i] [--cv] [--tohum 0]
#   --deney: hangi ayarla eğitileceği (aşağıdaki DENEYLER; varsayılan B1 = son model: iskelet + el, 7,5 FPS;
#            karsilastir.py'nin ölçümünde çapraz doğrulamada en iyisi. B2 (15 FPS, iki faz) anlamlı fark getirmedi)
#   --cv:    eğitim havuzunda işaretçiye göre gruplu 5 katlı çapraz doğrulama (ölçüm; model kaydetmez)
# Ayrılmış test seti (MS-ASL val+test, eğitimde hiç kullanılmaz) her zaman ayrıca ölçülür.
# Çıktı (--cv yoksa): zaman_modeli.pt  ve ekrana doğruluk + karışıklık matrisi.

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

import ortak
from ortak import KELIMELER, N, P

# Deney merdiveni: her basamak bir kararın etkisini ölçer.
#   ozellik: "eski" = v1 ön işlemesi (OpenCV + INTER_AREA + A53'te normalizasyon)
#            "yeni" = kartın VPAC ölçeklemesi taklidi + model içi renk dönüşümü ve normalizasyon
#   giris:   "cnn" yalnız görüntü, "ikisi" görüntü + iskelet, "iskelet" yalnız iskelet
#   cesit:   eğitimde kullanılan kırpmalar (0 = orta kırpma, 1 = işaretçiyi ortalayan, 2-5 = çeşitlemeler)
# B deneyleri ozellik_cikar.py'nin varsayılan (15 FPS, iskelet + el) özellikleriyle çalışır:
#   ozellik "v3"; fazlar: eğitimde ve tahminde kullanılan fazlar (0 = çift kareler, 1 = tek kareler; 7,5 FPS'lik
#   iki dizi). Tahmin, fazların olasılıklarının ortalaması (kartta da böyle).
DENEYLER = {
    "A1": dict(ozellik="eski", giris="cnn", cesit=[0]),
    "A2": dict(ozellik="yeni", giris="cnn", cesit=[0]),
    "A3": dict(ozellik="yeni", giris="ikisi", cesit=[0]),
    "A3i": dict(ozellik="yeni", giris="iskelet", cesit=[0]),
    "A4": dict(ozellik="yeni", giris="ikisi", cesit=[1, 2, 3, 4, 5]),
    "A4c": dict(ozellik="yeni", giris="cnn", cesit=[1, 2, 3, 4, 5]),
    "A4i": dict(ozellik="yeni", giris="iskelet", cesit=[0, 1, 2, 3, 4, 5]),
    "A5": dict(ozellik="yeni", giris="ikisi", cesit=[0], kip_birakma=0.5),
    "B0": dict(ozellik="v3", giris="iskelet", fazlar=[0]),             # A3i'nin aynısı (yeni özellik dosyalarıyla)
    "B1": dict(ozellik="v3", giris="iskelet+el", fazlar=[0]),          # + el şekli, 7,5 FPS (son model)
    "B2": dict(ozellik="v3", giris="iskelet+el", fazlar=[0, 1]),       # + 15 FPS: iki faz (kartta FAZ = 2 gerekir)
}
DONEM = 80
KAYMA = 3            # eğitimde pencere başlangıcı ±3 kare kaydırılır


def test_mi(k):
    """Ayrılmış test seti: MS-ASL'in val ve test bölümleri (işaretçileri eğitim bölümünden farklı)."""
    return k["kaynak"] == "msasl" and k["bolum"] in ("val", "test")


def iskelet_dizisi(noktalar, kutu, var):
    """Klibin karelerini sırayla IskeletIzleyici'den geçirir (kartta da canlı olarak böyle): [T, P]."""
    iz = ortak.IskeletIzleyici()
    return np.stack([iz.adim(noktalar[t] if var[t] else None, kutu[t]) for t in range(len(var))])


def gruplar(klipler, kopya_dosyasi="kopyalar.json"):
    """Çapraz doğrulama grubu: aynı işaretçi ya da aynı videonun kopyası olan klipler aynı grupta kalır
    (kopya_bul.py; WLASL ve MS-ASL aynı videoları farklı kesim ve çözünürlükle içerebilir)."""
    ana = {}

    def kok(x):
        while ana.get(x, x) != x:
            x = ana[x]
        return x

    def birlestir(a, b):
        ra, rb = kok(a), kok(b)
        if ra != rb:
            ana[max(ra, rb)] = min(ra, rb)

    for k in klipler:
        birlestir("d:" + k["dosya"], "i:" + k["imza"])
    if os.path.exists(kopya_dosyasi):
        for a, _, b, _, _ in json.load(open(kopya_dosyasi)):
            birlestir("d:" + a, "d:" + b)
    for k in klipler:
        k["grup"] = kok("d:" + k["dosya"])


def el_dizisi(el_noktalar, el_var):
    """[T, 2, 21, 3], [T, 2] -> [T, E]: sol ve sağ elin özellikleri (ortak.el_ozelligi; kartta da aynı)."""
    return np.stack([np.concatenate([ortak.el_ozelligi(el_noktalar[t, e], el_var[t, e]) for e in range(2)])
                     for t in range(len(el_var))]) if len(el_var) else np.zeros((0, ortak.E), np.float32)


def v3_klip(d):
    """15 FPS (OZELLIK_FPS) özellik dosyası -> klip. 7,5 FPS'lik iki faz (çift ve tek kareler) ayrı dizi:
    faz 0, kartın 7,5 FPS'te göreceği karelerdir. Her fazın iskelet izleyicisi ayrıdır (kartta da)."""
    el = el_dizisi(d["el_noktalar"], d["el_var"])
    adim = int(round(ortak.OZELLIK_FPS / ortak.ZAMAN_FPS))
    T = len(d["var"])
    fazlar = []
    for f in range(adim):
        sira = np.arange(f, T, adim)
        if ortak.FAZ == 1 and f == 0:
            # Kart 7,5 FPS'te int(süre * 7,5) = T // 2 kare seçer; 15 FPS'in çift kareleri T tekse bir fazladır
            sira = sira[:max(1, T // adim)]
        fazlar.append((iskelet_dizisi(d["noktalar"][sira], d["kutu"][sira], d["var"][sira]), el[sira]))
    return dict(dosya=str(d["dosya"]), kelime=str(d["kelime"]), kaynak=str(d["kaynak"]), imza=str(d["imza"]),
                bolum=str(d["bolum"]), etiket=KELIMELER.index(str(d["kelime"])), fazlar=fazlar)


def veri_yukle(klasor, haric=()):
    klipler = []
    for yol in sorted(glob.glob(os.path.join(klasor, "*.npz"))):
        if yol.endswith(".part.npz"):           # ozellik_cikar.py'nin yazmakta olduğu dosya
            continue
        d = np.load(yol)
        dosya = str(d["dosya"])
        if dosya in haric:
            continue
        if "el_noktalar" in d.files:            # 15 FPS, iskelet + el (son model)
            klipler.append(v3_klip(d))
            continue
        isk = iskelet_dizisi(d["noktalar"], d["kutu"], d["var"])
        k = dict(dosya=dosya, kelime=str(d["kelime"]), kaynak=str(d["kaynak"]), imza=str(d["imza"]),
                 bolum=str(d["bolum"]), etiket=KELIMELER.index(str(d["kelime"])),
                 yeni=d["cnn"].astype(np.float32), ayna=d["ayna"], iskelet=isk, iskelet_ayna=ortak.iskelet_ayna(isk))
        if "eski" in d.files:
            k["eski"] = d["eski"].astype(np.float32)
        klipler.append(k)
    gruplar(klipler)
    return klipler


def ornek(k, ayar, cesit, baslangic):
    """Bir klipten bir pencere: (cnn [C,N,1], iskelet [P,N,1])."""
    vek = k[ayar["ozellik"]][cesit]
    T = vek.shape[0]
    isk = k["iskelet_ayna"] if (ayar["ozellik"] == "yeni" and k["ayna"][cesit]) else k["iskelet"]
    isk = isk[:T]
    return ortak.pencere_al(vek, baslangic), ortak.pencere_al(isk, baslangic)


def girdiler(model_giris, x_cnn, x_isk, x_el=None):
    if model_giris == "ikisi":
        return (x_cnn, x_isk)
    if model_giris == "iskelet+el":
        return (x_isk, x_el)
    return (x_cnn,) if model_giris == "cnn" else (x_isk,)


def v3_ornek(k, faz, baslangic):
    """v3 klibinin bir fazından pencere: (iskelet [P,N,1], el [E,N,1])."""
    isk, el = k["fazlar"][faz]
    return ortak.pencere_al(isk, baslangic), ortak.pencere_al(el, baslangic)


def kullanilir_fazlar(k, fazlar):
    return [f for f in fazlar if len(k["fazlar"][f][0])] or [0]


def egit(klipler, ayar, tohum=0, donem=DONEM, gurultu=0.02):
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    model = ortak.ZamanModeli(len(KELIMELER), giris=ayar["giris"], kip_birakma=ayar.get("kip_birakma", 0.0))
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, donem)
    kayip_f = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(donem):
        model.train()
        sira = rng.permutation(len(klipler))
        for i in range(0, len(sira), 16):
            xc, xi, xe, y = [], [], [], []
            for j in sira[i:i + 16]:
                k = klipler[j]
                if ayar["ozellik"] == "v3":
                    fz = kullanilir_fazlar(k, ayar["fazlar"])
                    faz = fz[int(rng.integers(len(fz)))]
                    T = len(k["fazlar"][faz][0])
                    bas = int(np.clip(ortak.orta_baslangic(T) + rng.integers(-KAYMA, KAYMA + 1), 0, max(0, T - N)))
                    b, e = v3_ornek(k, faz, bas)
                    xe.append(e + rng.normal(0, gurultu, e.shape).astype(np.float32) * (e != 0))
                    xc.append(np.zeros(0, np.float32))
                else:
                    cesit = int(rng.choice(ayar["cesit"]))
                    T = k[ayar["ozellik"]].shape[1]
                    bas = int(np.clip(ortak.orta_baslangic(T) + rng.integers(-KAYMA, KAYMA + 1), 0, max(0, T - N)))
                    a, b = ornek(k, ayar, cesit, bas)
                    xc.append(a)
                xi.append(b + rng.normal(0, gurultu, b.shape).astype(np.float32) * (b != 0))
                y.append(k["etiket"])
            xc, xi, y = torch.from_numpy(np.stack(xc)), torch.from_numpy(np.stack(xi)), torch.tensor(y)
            xe = torch.from_numpy(np.stack(xe)) if xe else None
            kayip = kayip_f(model(*girdiler(ayar["giris"], xc, xi, xe)), y)
            opt.zero_grad()
            kayip.backward()
            opt.step()
        plan.step()
    return model.eval()


@torch.no_grad()
def tahmin(model, klipler, ayar, cesit=0):
    """Her klibin orta penceresi (kartta da böyle) -> olasılıklar [n, K]. v3: fazların ortalaması."""
    olasilik = []
    for k in klipler:
        if ayar["ozellik"] == "v3":
            p = 0
            fz = kullanilir_fazlar(k, ayar["fazlar"])
            for faz in fz:
                b, e = v3_ornek(k, faz, ortak.orta_baslangic(len(k["fazlar"][faz][0])))
                cikti = model(*girdiler(ayar["giris"], None, torch.from_numpy(b[None]), torch.from_numpy(e[None])))
                p = p + torch.softmax(cikti, 1)[0].numpy()
            olasilik.append(p / len(fz))
            continue
        T = k[ayar["ozellik"]].shape[1]
        a, b = ornek(k, ayar, cesit, ortak.orta_baslangic(T))
        cikti = model(*girdiler(ayar["giris"], torch.from_numpy(a[None]), torch.from_numpy(b[None])))
        olasilik.append(torch.softmax(cikti, 1)[0].numpy())
    return np.array(olasilik)


def karisiklik(gercek, tahmin_):
    m = np.zeros((len(KELIMELER), len(KELIMELER)), int)
    for g, t in zip(gercek, tahmin_):
        m[g, t] += 1
    return m


def yazdir_karisiklik(m):
    print("            " + " ".join(f"{k[:8]:>8s}" for k in KELIMELER))
    for i, k in enumerate(KELIMELER):
        print(f"  {k:>9s} " + " ".join(f"{v:8d}" for v in m[i]) + f"   ({m[i, i]}/{m[i].sum()})")


def gruplu_katlar(klipler, kat=5, tohum=0):
    """Gruba (işaretçi + kopyalar) göre gruplu, sınıf dengeli katlar: bir grubun bütün klipleri aynı katta."""
    rng = np.random.default_rng(tohum)
    adlar = sorted({k["grup"] for k in klipler})
    rng.shuffle(adlar)
    boyut = {g: sum(k["grup"] == g for k in klipler) for g in adlar}
    sayac = np.zeros((kat, len(KELIMELER)))
    atama = {}
    for g in sorted(adlar, key=lambda x: -boyut[x]):       # kararlı sıralama: eşitlerde karıştırılmış sıra
        dagilim = np.bincount([k["etiket"] for k in klipler if k["grup"] == g], minlength=len(KELIMELER))
        hedef = int(np.argmin([(sayac[f] + dagilim).max() + 0.01 * sayac[f].sum() for f in range(kat)]))
        atama[g] = hedef
        sayac[hedef] += dagilim
    return list(range(kat)), [atama[k["grup"]] for k in klipler]


def capraz_dogrulama(havuz, ayar, tohumlar=(0, 1, 2), kat=5, cesitler=(0,)):
    """Gruplu çapraz doğrulama: her klip, kendi işaretçisini hiç görmemiş bir modelle tahmin edilir.
    Aynı modeller her kırpmada (cesitler) ayrı ölçülür. Dönüş: {kırpma: [tohum, klip] doğru mu}."""
    gercek = np.array([k["etiket"] for k in havuz])
    dogru = {c: [] for c in cesitler}
    for tohum in tohumlar:
        _, katlar = gruplu_katlar(havuz, kat, tohum)
        katlar = np.array(katlar)
        tahminler = {c: np.zeros(len(havuz), int) for c in cesitler}
        for f in range(kat):
            egitim = [k for k, a in zip(havuz, katlar) if a != f]
            deneme = [k for k, a in zip(havuz, katlar) if a == f]
            model = egit(egitim, ayar, tohum)
            for c in cesitler:
                tahminler[c][katlar == f] = tahmin(model, deneme, ayar, c).argmax(1)
        for c in cesitler:
            dogru[c].append(tahminler[c] == gercek)
    return {c: np.array(d) for c, d in dogru.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--deney", default="B1", choices=sorted(DENEYLER))
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--haric", default="", help="eğitimden çıkarılacak klipler (kopyalar), json listesi")
    ap.add_argument("--cikti", default="zaman_modeli.pt")
    a = ap.parse_args()
    torch.set_num_threads(1)        # küçük model: tek iş parçacığı en hızlısı (çok iş parçacığı birbirini bekler)
    haric = set(json.load(open(a.haric))) if a.haric else set()
    klipler = veri_yukle(a.klasor, haric)
    ayar = DENEYLER[a.deney]
    havuz = [k for k in klipler if not test_mi(k)]
    test = [k for k in klipler if test_mi(k)]
    print(f"{a.deney} {ayar}: eğitim havuzu {len(havuz)} klip ({len({k['imza'] for k in havuz})} işaretçi), "
          f"ayrılmış test {len(test)} klip")
    if a.cv:
        d = capraz_dogrulama(havuz, ayar)[0]
        print(f"çapraz doğrulama doğruluğu: {d.mean():.3f} (tohumlara göre {d.mean(1).round(3).tolist()})")
        return
    model = egit(havuz, ayar, a.tohum)
    p = tahmin(model, test, ayar).argmax(1)
    g = np.array([k["etiket"] for k in test])
    print(f"ayrılmış test doğruluğu: {(p == g).mean():.3f} ({(p == g).sum()}/{len(g)})")
    yazdir_karisiklik(karisiklik(g, p))
    torch.save({"durum": model.state_dict(), "ayar": ayar, "deney": a.deney, "siniflar": KELIMELER}, a.cikti)
    print("kaydedildi:", a.cikti)


if __name__ == "__main__":
    main()
