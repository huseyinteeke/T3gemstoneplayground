# cogaltma.py — zaman modelinin eğitiminde uzaklık, hız ve çerçeve çoğaltması (yalnız eğitimde; kartta kullanılmaz).
#
# Özellikler kare karedir: iskelet noktaları (11 x (x, y, güven), iskelet girişinin pikselinde), kişi kutusu ve
# iki elin özelliği (ortak.el_ozelligi). Çoğaltma bunları videoyu yeniden işlemeden değiştirir:
#   çerçeve: rastgele bir kamera penceresi (yakın çekimden tam boya); dışında kalan noktalar görünmez olur (iskelet
#            modelinin kenarda yaptığı gibi güveni düşük, kenara yapışık ya da hiç), bileği ya da eli dışarıda kalan
#            el bulunamaz. Dirsek görünmezse el kırpmasının açısı ve kenarı kartta da değişir (ortak.el_kutulari):
#            el özelliği aynı dönüşle çevrilir.
#   hız:     pencere 0,55-1,8 kat hızda örneklenir (hızlı işaretçi: kare atlanır, yavaş: kare tekrarlanır).
#   uzaklık: uzaktaki kişide el modeli eli daha sık kaçırır, noktalar titrer: rastgele el düşürme ve gürültü.
# Kartta olduğu gibi iskelet özelliği ortak.IskeletIzleyici ile aynı hesaptır (burada vektörleştirilmiş hâli).

import numpy as np

import ortak
from ortak import EL_ESIK, EL_OZ, NOKTA, P

# Olasılıklar ve aralıklar (egit.py'deki S5 bunları kullanır)
CERCEVE_OLASILIK = 0.4
CERCEVE_YUKSEKLIK = (2.6, 7.0)     # pencere yüksekliği / (omuz y - burun y); AUTSL'nin kendi çerçevesi ~8
KENAR_PAYI = 0.0                   # kenara bu kadar (pencere yüksekliğine göre) yakın nokta da görünmez sayılır
DIRSEKSIZ_BILEK = 0.7              # dirseği dışarıda kalan bilek bu olasılıkla kaybolur (kol görünmeyince iskelet
                                   # modeli bileği de çoğunlukla bulamaz; gerçek yakın çekim videolarıyla ayarlandı)
HIZ_OLASILIK = 0.5
HIZ_ARALIK = (0.55, 1.8)           # >1: hızlı işaret (kare atlanır), <1: yavaş
UZAK_OLASILIK = 0.25
UZAK_EL_DUSME = (0.1, 0.4)         # karelerin bu kadarında el bulunamaz
UZAK_TITREME = (0.0, 0.04)         # nokta gürültüsü (omuz genişliğine göre)


def iskelet_dizisi(noktalar, kutu, var, esik=0.3):
    """ortak.IskeletIzleyici'nin bütün klip için vektörleştirilmiş hâli: [T, 11, 3], [T, 4], [T] -> [T, P]."""
    T = len(var)
    oz = np.zeros((T, P), np.float32)
    var = np.asarray(var, bool)
    if T == 0 or not var.any():
        return oz
    sol, sag = noktalar[:, 5], noktalar[:, 6]
    ok = var & (sol[:, 2] >= esik) & (sag[:, 2] >= esik) & (np.abs(sol[:, 0] - sag[:, 0]) > 1)
    merkez = (sol[:, :2] + sag[:, :2]) / 2
    olcu = np.hypot(*(sol[:, :2] - sag[:, :2]).T)
    son = np.maximum.accumulate(np.where(ok, np.arange(T), -1))      # her karede son omuzlu kare
    ilk = int(np.argmax(var))                                         # omuz yoksa kişi kutusu: ilk kişili kare
    gen = kutu[ilk, 2] - kutu[ilk, 0]
    k_merkez = np.array([(kutu[ilk, 0] + kutu[ilk, 2]) / 2, kutu[ilk, 1] + 0.3 * (kutu[ilk, 3] - kutu[ilk, 1])],
                        np.float32)
    k_olcu = max(1.0, 0.45 * gen)
    m = np.where((son >= 0)[:, None], merkez[np.maximum(son, 0)], k_merkez)
    o = np.where(son >= 0, olcu[np.maximum(son, 0)], k_olcu)
    xy = (noktalar[:, :, :2] - m[:, None]) / o[:, None, None]
    g = noktalar[:, :, 2]
    xy = np.where((g < 0.2)[..., None], 0.0, xy)
    oz[:, 0:3 * NOKTA:3] = xy[..., 0]
    oz[:, 1:3 * NOKTA:3] = xy[..., 1]
    oz[:, 2:3 * NOKTA:3] = g
    oz[:, -1] = 1.0
    oz[~var] = 0.0
    return oz


def el_kutulari(noktalar):
    """ortak.el_kutulari'nın vektörleştirilmiş hâli: [T, 11, 3] -> (merkez [T,2,2], kenar [T,2], açı [T,2], var [T,2])."""
    xy, g = noktalar[..., :2].astype(np.float64), noktalar[..., 2]
    T = len(noktalar)
    omuz = np.where((g[:, 5] >= EL_ESIK) & (g[:, 6] >= EL_ESIK), np.hypot(*(xy[:, 5] - xy[:, 6]).T), 0.0)
    merkez, kenar, aci, gecerli = np.zeros((T, 2, 2)), np.zeros((T, 2)), np.zeros((T, 2)), np.zeros((T, 2), bool)
    for e, (bilek, dirsek, omz) in enumerate(ortak.EL_KOL):
        d = np.where((g[:, dirsek] >= EL_ESIK)[:, None], xy[:, bilek] - xy[:, dirsek],
                     np.where((g[:, omz] >= EL_ESIK)[:, None], 0.5 * (xy[:, bilek] - xy[:, omz]), [[0.0, -1.0]]))
        L = np.hypot(*d.T)
        kenar[:, e] = np.maximum(np.maximum(1.3 * L, 0.9 * omuz), 32.0)
        merkez[:, e] = xy[:, bilek] + 0.35 * d
        aci[:, e] = np.where(L > 1e-6, np.arctan2(d[:, 0], -d[:, 1]), 0.0)
        gecerli[:, e] = g[:, bilek] >= EL_ESIK
    return merkez, kenar, aci, gecerli


def _el_cevir(oz, olcek, donus):
    """Tek elin özelliği [.., EL_OZ]: 20 noktanın (x, y)'si olcek kadar büyür ve donus (radyan) kadar döner
    (aynı elin başka açı/kenarla kırpılmış hâli). Varlık değişmez."""
    v = oz[..., :-1].reshape(oz.shape[:-1] + (20, 2))
    c, s = np.cos(donus)[..., None], np.sin(donus)[..., None]
    x, y = v[..., 0], v[..., 1]
    yeni = np.stack([c * x - s * y, s * x + c * y], -1) * olcek[..., None, None]
    cikti = oz.copy()
    cikti[..., :-1] = yeni.reshape(oz.shape[:-1] + (40,))
    return cikti


def cerceve(k640, kutu, var, el, rng, yukseklik=None, burun_y=None, kenar_payi=None):
    """Rastgele kamera penceresi. k640 [T,11,3], kutu [T,4], var [T], el [T,E] -> (iskelet [T,P], el [T,E]) ya da
    klipte yüz/omuz yoksa None."""
    tamam = var & (k640[:, 0, 2] >= 0.3) & (k640[:, 5, 2] >= 0.3) & (k640[:, 6, 2] >= 0.3)
    if tamam.sum() < 2:
        return None
    burun = np.median(k640[tamam, 0, :2], 0)
    d = float(np.median(k640[tamam, 5:7, 1]) - burun[1])
    if d < 5:
        return None
    h = (yukseklik or rng.uniform(*CERCEVE_YUKSEKLIK)) * d
    w = h * (16 / 9 if rng.random() < 0.6 else 4 / 3)
    y0 = burun[1] - (burun_y if burun_y is not None else rng.uniform(0.2, 0.4)) * h
    x0 = burun[0] - w / 2 + rng.uniform(-0.12, 0.12) * w
    x1, y1 = x0 + w, y0 + h
    n = k640.copy()
    # kenara çok yakın nokta da çoğunlukla kaybolur (kolun devamı görünmeyince iskelet modeli emin olamaz)
    pay = (kenar_payi if kenar_payi is not None else KENAR_PAYI) * h
    disari = (n[..., 0] < x0 + pay) | (n[..., 0] > x1 - pay) | (n[..., 1] < y0) | (n[..., 1] > y1 - pay)
    for bilek, dirsek, _ in ortak.EL_KOL:
        disari[:, bilek] |= disari[:, dirsek] & (rng.random(len(n)) < DIRSEKSIZ_BILEK)
    if rng.random() < 0.5:          # iskelet modeli dışarıdaki noktayı kenara yapıştırır, güveni düşük
        n[..., 0] = np.where(disari, np.clip(n[..., 0], x0, x1), n[..., 0])
        n[..., 1] = np.where(disari, np.clip(n[..., 1], y0, y1), n[..., 1])
        n[..., 2] = np.where(disari, np.minimum(n[..., 2], rng.uniform(0.0, 0.35, n[..., 2].shape)), n[..., 2])
    else:                           # ... ya da hiç göstermez
        n[..., 2] = np.where(disari, 0.0, n[..., 2])
    k = kutu.copy()
    k[:, [0, 2]] = np.clip(k[:, [0, 2]], x0, x1)
    k[:, [1, 3]] = np.clip(k[:, [1, 3]], y0, y1)
    isk = iskelet_dizisi(n, k, var)
    # eller: kart yeni noktalardan kutu kurar; bilek görünmez, el dışarıda ya da kırpma çok küçükse el yok
    m0, k0, a0, g0 = el_kutulari(k640)
    m1, k1, a1, g1 = el_kutulari(n)
    yeni_el = el.copy()
    for e in range(2):
        s = slice(e * EL_OZ, (e + 1) * EL_OZ)
        icerde = (m1[:, e, 0] >= x0) & (m1[:, e, 0] <= x1) & (m1[:, e, 1] >= y0) & (m1[:, e, 1] <= y1)
        kalir = g1[:, e] & icerde & (k1[:, e] >= 0.6 * k0[:, e]) & var
        oz = _el_cevir(el[:, s], k0[:, e] / np.maximum(k1[:, e], 1e-6), a0[:, e] - a1[:, e])
        yeni_el[:, s] = np.where((kalir & (el[:, s][:, -1] > 0))[:, None], oz, 0.0)
    return isk, yeni_el


def uzak(isk, el, rng):
    """Uzaktaki kişi: karelerin bir kısmında el bulunamaz, noktalar titrer."""
    el = el.copy()
    q = rng.uniform(*UZAK_EL_DUSME)
    for e in range(2):
        dus = rng.random(len(el)) < q
        el[dus, e * EL_OZ:(e + 1) * EL_OZ] = 0.0
    isk = isk.copy()
    sigma = rng.uniform(*UZAK_TITREME)
    xy = np.ones(P, bool)
    xy[2:3 * NOKTA:3] = False
    xy[-1] = False
    gurultu = rng.normal(0, sigma, isk.shape).astype(np.float32) * xy * (isk != 0)
    return isk + gurultu, el


def yeniden_ornekle(isk, el, oran):
    """Klibi oran hızında yeniden örnekler: oran > 1 hızlı işaret (kare atlanır), < 1 yavaş (kare tekrarlanır)."""
    T = len(isk)
    sira = np.clip(np.round(np.arange(max(1, int(round(T / oran)))) * oran).astype(int), 0, T - 1)
    return isk[sira], el[sira]


def ornek(k, rng, n, kayma, cogalt=True):
    """Eğitim penceresi: klibin orta penceresi ± kayma (kare; kartla aynı yerleşim, ortak.orta_baslangic),
    çoğaltmalarla. k: egit.veri_yukle klibi; çerçeve için "kutu640" de gerekir."""
    isk, el = k["iskelet"], k["el"]
    if cogalt:
        if rng.random() < CERCEVE_OLASILIK and "kutu640" in k:
            c = cerceve(k["k640"], k["kutu640"], k["var"], el, rng)
            if c is not None:
                isk, el = c
        if rng.random() < UZAK_OLASILIK:
            isk, el = uzak(isk, el, rng)
        if rng.random() < HIZ_OLASILIK:
            isk, el = yeniden_ornekle(isk, el, float(np.exp(rng.uniform(*np.log(HIZ_ARALIK)))))
    b = ortak.orta_baslangic(len(isk), n) + int(rng.integers(-kayma, kayma + 1))
    return ortak.pencere_al(isk, b, n), ortak.pencere_al(el, b, n)
