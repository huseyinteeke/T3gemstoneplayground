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
VARSAYILAN_MODEL = dict(iskelet_gizli=32, el_gizli=32, gizli=128, birakma=0.3)   # ortak.ZamanModeli varsayılanları
KAYMA = 3            # eğitimde pencere başlangıcı ±3 kare kaydırılır


def test_mi(k):
    """Ayrılmış test seti: MS-ASL'in val ve test bölümleri (işaretçileri eğitim bölümünden farklı);
    AUTSL'in test bölümü (işaretçiye göre ayrılmış: test işaretçileri eğitimde ve doğrulamada yok)."""
    if k["kaynak"] == "autsl":
        return k["bolum"] == "test"
    return k["kaynak"] == "msasl" and k["bolum"] in ("val", "test")


def dogrulama_mi(k):
    """AUTSL'in doğrulama (val) bölümü: ayar seçimi için ayrı ölçülür; --val-egitime verilirse eğitime katılır."""
    return k["kaynak"] == "autsl" and k["bolum"] == "val"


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


def yerlesim_baslangici(T, rng):
    """Kısa klip (T < N) pencerenin herhangi bir yerine konabilir: negatif başlangıç = başta ilk kare tekrarlanır
    (canlıda işaret, pencerenin başında da sonunda da olabilir). T >= N ise sıradan kaydırma."""
    if T >= N:
        return int(np.clip(ortak.orta_baslangic(T) + rng.integers(-KAYMA, KAYMA + 1), 0, T - N))
    return -int(rng.integers(0, N - T + 1))


def egit(klipler, ayar, tohum=0, donem=DONEM, gurultu=0.02, yerlesim=False):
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
                    if yerlesim:
                        bas = yerlesim_baslangici(T, rng)
                    else:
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


def ayna_sirasi():
    """Yatay çevirme için özellik sıraları ve x işaretleri: iskelet [P] (ortak.iskelet_ayna ile aynı) ve el [E]
    (sol ve sağ el yer değiştirir; elin 20 noktasının x'i işaret değiştirir: kırpma önkola göre döndürüldüğü için
    aynalı görüntüde el noktaları kırpmanın içinde yatay çevrilir)."""
    isk_sira, isk_isaret = np.arange(P), np.ones(P, np.float32)
    for n, kaynak in enumerate(ortak.AYNA):
        isk_sira[3 * n:3 * n + 3] = np.arange(3 * kaynak, 3 * kaynak + 3)
        isk_isaret[3 * n] = -1
    EO = ortak.EL_OZ
    el_sira = np.concatenate([np.arange(EO, 2 * EO), np.arange(0, EO)])
    el_isaret = np.ones(2 * EO, np.float32)
    for h in range(2):
        el_isaret[h * EO:h * EO + 40:2] = -1
    return isk_sira, isk_isaret, el_sira, el_isaret


def ayna_ozellik(isk, el):
    """[..., P], [..., E] özelliklerinin yatay çevrilmiş hali (numpy)."""
    a, b, c, d = ayna_sirasi()
    return isk[..., a] * b, el[..., c] * d


def isaretsiz_pencereler(klipler, adet, rng):
    """"İşaret yok" pencereleri [(iskelet [P,N,1], el [E,N,1]), ...]: yarısı duruk (klibin ilk ya da son karesi N kez;
    kişi kıpırdamadan duruyor), yarısı geçiş (bir klibin son 3-8 karesi + başka bir klibin başı; işaret bitmiş ya da
    henüz başlamamış). Canlıda pencerelerin çoğu böyledir; AUTSL kliplerinin hepsinde ise bir işaret vardır."""
    cikti = []
    for n in range(adet):
        if n % 2 == 0:
            i, e = klipler[int(rng.integers(len(klipler)))]["fazlar"][0]
            f = 0 if rng.random() < 0.5 else len(i) - 1
            cikti.append((np.repeat(i[f:f + 1], N, 0).T[:, :, None], np.repeat(e[f:f + 1], N, 0).T[:, :, None]))
        else:
            a, b = rng.choice(len(klipler), 2, replace=False)
            ia, ea = klipler[a]["fazlar"][0]
            ib, eb = klipler[b]["fazlar"][0]
            m = int(min(rng.integers(3, 9), len(ia)))
            sb = np.minimum(np.arange(N - m), len(ib) - 1)
            I = np.concatenate([ia[len(ia) - m:], ib[sb]])
            E_ = np.concatenate([ea[len(ea) - m:], eb[sb]])
            cikti.append((I.T[:, :, None].copy(), E_.T[:, :, None].copy()))
    return cikti


@torch.no_grad()
def yanlis_alarm(model, klipler, adet=600, esik=0.6, tohum=0):
    """İşaret yok pencerelerinde canlıda kelime yazılma oranı: en olası sınıf "diger" değil ve olasılık >= esik."""
    pen = isaretsiz_pencereler(klipler, adet, np.random.default_rng(tohum))
    xi = torch.from_numpy(np.stack([p[0] for p in pen])).float()
    xe = torch.from_numpy(np.stack([p[1] for p in pen])).float()
    p = torch.softmax(model(xi, xe), 1).numpy()
    d = KELIMELER.index("diger") if "diger" in KELIMELER else -1
    return float(((p.argmax(1) != d) & (p.max(1) >= esik)).mean())


@torch.no_grad()
def ayna_dogruluk(model, klipler):
    """Yatay çevrilmiş kliplerde doğruluk (orta pencere): ayna kameraya ve solak işaretçiye dayanıklılık."""
    dogru = 0
    for k in klipler:
        i, e = k["fazlar"][0]
        i, e = ayna_ozellik(i, e)
        b = ortak.orta_baslangic(len(i))
        p = model(torch.from_numpy(ortak.pencere_al(i, b)[None]).float(), torch.from_numpy(ortak.pencere_al(e, b)[None]).float())
        dogru += int(p.argmax(1)[0]) == k["etiket"]
    return dogru / max(1, len(klipler))


def egit_gpu(klipler, ayar, tohum=0, donem=DONEM, gurultu=0.02, yerlesim=False, paket=16, cihaz="cuda",
             model_ayar=None, isaretsiz=0.0, ayna=False, el_dusurme=0.0):
    """egit()'in GPU sürümü (B1: iskelet + el, faz 0): bütün kliplerin kareleri bir kez GPU'ya konur, pencereler
    toplu kesilir (ortak.pencere_al ile aynı kural: sınırların dışı ilk/son karenin tekrarı). Çoğaltmalar egit() ile
    aynı: başlangıç ±KAYMA (ya da --yerlesim), sıfır olmayan özelliklere gürültü. Model aynı, ONNX'e aynı çıkar."""
    assert ayar["ozellik"] == "v3" and ayar["fazlar"] == [0] and ayar["giris"] == "iskelet+el"
    torch.manual_seed(tohum)
    g = torch.Generator(device=cihaz).manual_seed(tohum)
    isk = [k["fazlar"][0][0] for k in klipler]
    el = [k["fazlar"][0][1] for k in klipler]
    T = torch.tensor([len(x) for x in isk], device=cihaz)
    ofs = torch.cumsum(torch.cat([torch.zeros(1, device=cihaz, dtype=torch.long), T[:-1]]), 0)
    ISK = torch.from_numpy(np.concatenate(isk)).float().to(cihaz)
    EL = torch.from_numpy(np.concatenate(el)).float().to(cihaz)
    Y = torch.tensor([k["etiket"] for k in klipler], device=cihaz)
    orta = torch.clamp((T - N) // 2, min=0)
    ar = torch.arange(N, device=cihaz)
    DIGER = KELIMELER.index("diger") if "diger" in KELIMELER else None
    if isaretsiz > 0 and DIGER is None:
        raise SystemExit('--isaretsiz için KELIMELER\'de "diger" sınıfı gerekir')
    a_isk, a_iskx, a_el, a_elx = (torch.from_numpy(x).to(cihaz) for x in ayna_sirasi())

    model = ortak.ZamanModeli(len(KELIMELER), giris=ayar["giris"], **(model_ayar or {})).to(cihaz)
    opt = torch.optim.SGD(model.parameters(), lr=0.01 * paket / 16, momentum=0.9, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, donem)
    kayip_f = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(donem):
        model.train()
        sira = torch.randperm(len(klipler), device=cihaz, generator=g)
        for i in range(0, len(sira), paket):
            j = sira[i:i + paket]
            t = T[j]
            if yerlesim:      # kısa klip: başlangıç -(N-T)..0; uzun klip: orta ±KAYMA
                kisa = -(torch.rand(len(j), device=cihaz, generator=g) * (N - t + 1).clamp(min=1)).long()
                uzun = (orta[j] + torch.randint(-KAYMA, KAYMA + 1, (len(j),), device=cihaz, generator=g))
                bas = torch.where(t >= N, torch.minimum(uzun.clamp(min=0), t - N), kisa)
            else:
                bas = orta[j] + torch.randint(-KAYMA, KAYMA + 1, (len(j),), device=cihaz, generator=g)
                bas = torch.minimum(bas.clamp(min=0), (t - N).clamp(min=0))
            idx = ofs[j, None] + torch.minimum((bas[:, None] + ar).clamp(min=0), (t - 1)[:, None])   # [B, N]
            yb = Y[j]
            k_neg = int(round(isaretsiz * len(j)))
            if k_neg:     # "işaret yok" pencereleri (diger): duruk ya da geçiş; bkz. isaretsiz_pencereler
                ca = torch.randint(0, len(klipler), (k_neg,), device=cihaz, generator=g)
                cb = torch.randint(0, len(klipler), (k_neg,), device=cihaz, generator=g)
                ta, tb = T[ca], T[cb]
                duruk = torch.rand(k_neg, device=cihaz, generator=g) < 0.5
                kare = torch.where(torch.rand(k_neg, device=cihaz, generator=g) < 0.5, torch.zeros_like(ta), ta - 1)
                m = torch.minimum(torch.randint(3, 9, (k_neg,), device=cihaz, generator=g), ta)
                gecis = torch.where(ar[None] < m[:, None], ofs[ca, None] + ta[:, None] - m[:, None] + ar[None],
                                    ofs[cb, None] + torch.minimum(ar[None] - m[:, None], (tb - 1)[:, None]))
                neg = torch.where(duruk[:, None], (ofs[ca] + kare)[:, None].expand(-1, N), gecis)
                idx = torch.cat([idx, neg])
                yb = torch.cat([yb, torch.full((k_neg,), DIGER, device=cihaz)])
            xi, xe = ISK[idx], EL[idx]                                                              # [B, N, D]
            if ayna:      # pencerelerin yarısı yatay çevrilir (ayna kamera, solak işaretçi)
                c = torch.rand(len(idx), device=cihaz, generator=g) < 0.5
                xi = torch.where(c[:, None, None], xi[..., a_isk] * a_iskx, xi)
                xe = torch.where(c[:, None, None], xe[..., a_el] * a_elx, xe)
            if el_dusurme > 0:   # el modeli eli kaçırır (yüz önü, eller birleşik): bir aralıkta bir ya da iki el sıfır
                B = len(idx)
                c = torch.rand(B, device=cihaz, generator=g) < el_dusurme
                uz = torch.randint(2, N + 1, (B,), device=cihaz, generator=g)
                b0 = (torch.rand(B, device=cihaz, generator=g) * (N - uz + 1)).long()
                aralik = (ar[None] >= b0[:, None]) & (ar[None] < (b0 + uz)[:, None])            # [B, N]
                hangi = torch.randint(0, 3, (B,), device=cihaz, generator=g)                    # 0 sol, 1 sağ, 2 ikisi
                el_m = torch.stack([hangi != 1, hangi != 0], 1)                                   # [B, 2]
                el_m = el_m[:, :, None].expand(-1, -1, ortak.EL_OZ).reshape(B, 1, 2 * ortak.EL_OZ)
                sil = c[:, None, None] & aralik[..., None] & el_m
                xe = xe.masked_fill(sil, 0.0)
            xi = xi + torch.randn(xi.shape, device=cihaz, generator=g) * gurultu * (xi != 0)
            xe = xe + torch.randn(xe.shape, device=cihaz, generator=g) * gurultu * (xe != 0)
            cikti = model(xi.permute(0, 2, 1)[..., None], xe.permute(0, 2, 1)[..., None])            # [B, D, N, 1]
            kayip = kayip_f(cikti, yb)
            opt.zero_grad()
            kayip.backward()
            opt.step()
        plan.step()
    return model.cpu().eval()


@torch.no_grad()
def tahmin(model, klipler, ayar, cesit=0, kip="orta"):
    """Her klibin orta penceresi (kartta da böyle) -> olasılıklar [n, K]. v3: fazların ortalaması.
    kip="son": kısa klip pencerenin sonuna yaslanır, baş ilk karenin tekrarı (canlıda işaret yeni bitmişken
    pencerenin görünüşüne yakın); yerleşime duyarlılığı ölçmek için."""
    olasilik = []
    for k in klipler:
        if ayar["ozellik"] == "v3":
            p = 0
            fz = kullanilir_fazlar(k, ayar["fazlar"])
            for faz in fz:
                T = len(k["fazlar"][faz][0])
                b, e = v3_ornek(k, faz, T - N if kip == "son" else ortak.orta_baslangic(T))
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
    ap.add_argument("--val-egitime", action="store_true",
                    help="AUTSL val bölümünü de eğitime kat (son model; ayarlar önce val'de seçilir)")
    ap.add_argument("--yerlesim", action="store_true",
                    help="kısa klipleri eğitimde pencerenin rastgele yerine koy (canlı kullanım için)")
    ap.add_argument("--donem", type=int, default=DONEM)
    ap.add_argument("--rapor", default="", help="sonuçları (doğruluklar, karışıklık matrisi) bu json'a yaz")
    ap.add_argument("--cpu", action="store_true", help="GPU varsa bile CPU'da eğit (eski yol, örnek örnek)")
    ap.add_argument("--paket", type=int, default=16, help="GPU'da paket boyu (öğrenme hızı orantılı ölçeklenir)")
    ap.add_argument("--iskelet-gizli", type=int, default=32)
    ap.add_argument("--el-gizli", type=int, default=32)
    ap.add_argument("--gizli", type=int, default=128)
    ap.add_argument("--birakma", type=float, default=0.3)
    ap.add_argument("--isaretsiz", type=float, default=0.0,
                    help='paket başına eklenen "işaret yok" penceresi oranı (diger etiketli; ör. 0.25)')
    ap.add_argument("--ayna", action="store_true", help="eğitimde pencerelerin yarısını yatay çevir")
    ap.add_argument("--el-dusurme", type=float, default=0.0,
                    help="eğitim pencerelerinin bu oranında bir aralıkta bir/iki eli sil (el modelinin kaçırması)")
    a = ap.parse_args()
    torch.set_num_threads(1)        # küçük model: tek iş parçacığı en hızlısı (çok iş parçacığı birbirini bekler)
    haric = set(json.load(open(a.haric))) if a.haric else set()
    klipler = veri_yukle(a.klasor, haric)
    ayar = DENEYLER[a.deney]
    dogrulama = [k for k in klipler if dogrulama_mi(k)]
    havuz = [k for k in klipler if not test_mi(k) and (a.val_egitime or not dogrulama_mi(k))]
    test = [k for k in klipler if test_mi(k)]
    print(f"{a.deney} {ayar}: eğitim havuzu {len(havuz)} klip ({len({k['imza'] for k in havuz})} işaretçi), "
          f"doğrulama {len(dogrulama)}{' (eğitimde)' if a.val_egitime else ''}, ayrılmış test {len(test)} klip "
          f"({len({k['imza'] for k in test})} işaretçi)")
    if a.cv:
        d = capraz_dogrulama(havuz, ayar)[0]
        print(f"çapraz doğrulama doğruluğu: {d.mean():.3f} (tohumlara göre {d.mean(1).round(3).tolist()})")
        return
    model_ayar = dict(iskelet_gizli=a.iskelet_gizli, el_gizli=a.el_gizli, gizli=a.gizli, birakma=a.birakma)
    gpu = not a.cpu and torch.cuda.is_available() and ayar["ozellik"] == "v3" and ayar["fazlar"] == [0]
    print("eğitim:", f"GPU ({torch.cuda.get_device_name(0)}), paket {a.paket}" if gpu else "CPU", flush=True)
    if gpu:
        model = egit_gpu(havuz, ayar, a.tohum, donem=a.donem, yerlesim=a.yerlesim, paket=a.paket,
                         model_ayar=model_ayar, isaretsiz=a.isaretsiz, ayna=a.ayna,
                         el_dusurme=a.el_dusurme)
    else:
        if model_ayar != VARSAYILAN_MODEL or a.isaretsiz or a.ayna or a.el_dusurme:
            raise SystemExit("model boyutu, --isaretsiz, --ayna ve --el-dusurme yalnız GPU yolunda")
        model = egit(havuz, ayar, a.tohum, donem=a.donem, yerlesim=a.yerlesim)
    rapor = {"deney": a.deney, "val_egitime": a.val_egitime, "yerlesim": a.yerlesim, "donem": a.donem,
             "tohum": a.tohum, "model_ayar": model_ayar, "isaretsiz": a.isaretsiz, "ayna": a.ayna, "el_dusurme": a.el_dusurme, "paket": a.paket if gpu else 16, "cihaz": "gpu" if gpu else "cpu",
             "siniflar": KELIMELER, "egitim_klip": len(havuz)}
    if dogrulama and not a.val_egitime:
        gv = np.array([k["etiket"] for k in dogrulama])
        for kip in ("orta", "son"):
            pv = tahmin(model, dogrulama, ayar, kip=kip).argmax(1)
            rapor[f"dogrulama_{kip}"] = float((pv == gv).mean())
            print(f"doğrulama (val) doğruluğu [{kip} pencere]: {(pv == gv).mean():.3f} ({(pv == gv).sum()}/{len(gv)})")
    g = np.array([k["etiket"] for k in test])
    if test:
        rapor["test_yanlis_alarm"] = yanlis_alarm(model, test)
        rapor["test_ayna"] = ayna_dogruluk(model, test)
        print(f"ayrılmış test, işaret yok pencerelerinde yanlış alarm (olasılık >= 0,6, diger değil): "
              f"{rapor['test_yanlis_alarm']:.3f}; ayna görüntüde doğruluk: {rapor['test_ayna']:.3f}")
    for kip in ("son", "orta"):                           # "orta" (kartın dosya kipi) en son: matris onun
        p = tahmin(model, test, ayar, kip=kip).argmax(1)
        rapor[f"test_{kip}"] = float((p == g).mean())
        print(f"ayrılmış test doğruluğu [{kip} pencere]: {(p == g).mean():.3f} ({(p == g).sum()}/{len(g)})")
    m = karisiklik(g, p)
    yazdir_karisiklik(m)
    print("kelime başına doğruluk (test, orta pencere):")
    kelime_dogruluk = {KELIMELER[i]: (float(m[i, i] / m[i].sum()) if m[i].sum() else None) for i in range(len(KELIMELER))}
    for kel, d in sorted(kelime_dogruluk.items(), key=lambda x: (x[1] is None, x[1])):
        print(f"  {kel:>14s} {'-' if d is None else f'{d:.2f}'}")
    ciftler = sorted(((m[i, j] + m[j, i], KELIMELER[i], KELIMELER[j], m[i, j], m[j, i])
                      for i in range(len(KELIMELER)) for j in range(i + 1, len(KELIMELER)) if m[i, j] + m[j, i]),
                     reverse=True)
    print("en çok karışan çiftler (toplam, a->b, b->a):")
    for top, ka, kb, ab, ba in ciftler[:10]:
        print(f"  {ka} <-> {kb}: {top} ({ab}, {ba})")
    rapor.update(karisiklik=m.tolist(), kelime_dogruluk=kelime_dogruluk,
                 karisan_ciftler=[dict(a=ka, b=kb, a_b=int(ab), b_a=int(ba)) for _, ka, kb, ab, ba in ciftler[:10]])
    if a.rapor:
        with open(a.rapor, "w", encoding="utf-8") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=1)
    torch.save({"durum": model.state_dict(), "ayar": ayar, "deney": a.deney, "siniflar": KELIMELER,
                "yerlesim": a.yerlesim, "val_egitime": a.val_egitime, "model_ayar": model_ayar}, a.cikti)
    print("kaydedildi:", a.cikti)


if __name__ == "__main__":
    main()
