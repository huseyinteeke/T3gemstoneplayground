# ortak.py — v3 (Türk İşaret Dili, 19 kelime + "işaret yok"): betiklerin ortak ayarları, ön işleme, iskelet ve el
# özellikleri, modeller. Eğitimde (PC), TIDL emülasyonunda ve kartta aynı kod kullanılır.
#
# v2'den (ASL, 5 kelime) farkı:
#   1) Kelimeler: AUTSL'in 20 Türkçe işareti + "isaret_yok" (başka bir işaret, işaretsiz duruş ya da kişi yok).
#   2) Zaman modeli 15 FPS'te çalışır: pencere 32 kare (≈ 2,1 s, v2'deki 16 kare / 7,5 FPS ile aynı süre).
#   3) El kırpması modelin içinde (C7x): A53 yalnızca kırpmanın satır/sütun ağırlık matrislerini kurar; kırpma
#      iki matris çarpımıdır (Y_k = A · Y · Bᵀ). Döndürme 90°'lik adımlarla yapılır (kalan açı, el noktaları
#      özelliğe çevrilirken geri döndürülür). v2'de kırpma A53'te numpy ile yapılıyordu (PC'de 4,7 ms/el; kartın
#      A53'ünde bunun birkaç katı).
#   4) İskelet modelinin girişi yine 640x640'tır, ama görüntü uzun kenarı 512 olacak şekilde ölçeklenir
#      (AUTSL videoları 512x512: kartta hiç ölçekleme gerekmez; VPAC büyütemediği için 640'a büyütme A53'te
#      yapılmak zorunda kalıyordu). Daha büyük videolar VPAC'ta (MSC) 512'ye küçültülür.
#
# Video, eğitimde de RGB'ye çevrilmeden ham YUV olarak okunur (PyAV): kartta çözücü de YUV verir.

from fractions import Fraction

import numpy as np

try:
    import av
except ImportError:  # kartta GStreamer da kullanılabilir
    av = None

try:  # TI derleme ortamında PyTorch yoktur; orada yalnızca ön işleme kullanılır
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None

# ---- Ayarlar ----
ISARET_YOK = "isaret_yok"
KELIMELER19 = ["selam", "tesekkur", "evet", "hayir", "tamam", "yardim", "ozur_dilemek", "hoscakal", "anne", "baba",
               "arkadas", "ev", "okul", "doktor", "telefon", "icmek", "yemek", "nasil", "nerede"]
# Dal zaman-39-kelime (deneme, 14 Aralık 2026): 19 kelimeye eklenen 20 AUTSL kelimesi (olumsuz havuzda kullanılmamış,
# hastane/yardım bağlamına uygun; "hastane" takım kararıyla dışarıda). egitim/kelime_ekle_indir.py indirir.
EK_KELIMELER = ["hasta", "ilac", "eczane", "igne", "tuvalet", "yorgun", "acikmak", "beklemek", "ben", "sen", "neden",
                "kim", "yarin", "kotu", "polis", "tehlike", "para", "aile", "uzgun", "saat"]
KELIMELER = KELIMELER19 + EK_KELIMELER + [ISARET_YOK]
# Çıkarılan kelimeler: klipleri hiç kullanılmaz (ne kelime ne "işaret yok" olarak). "hastane": takım kararı, 9 Aralık 2026
CIKARILAN = ["hastane"]
K = len(KELIMELER)  # 40 sınıf: 39 kelime + işaret yok (ana dalda 20)
N = 32            # pencere: zaman modelinin gördüğü kare sayısı (32 / 15 ≈ 2,1 s)
ZAMAN_FPS = 15.0  # zaman modelinin gördüğü kare hızı
HEDEF_FPS = ZAMAN_FPS   # kartta saniyede işlenen kare (30 FPS videoda her 2. kare)
OZELLIK_FPS = 15.0  # eğitim özelliklerinin kare hızı (ozellik_cikar.py)
POZ = 640         # iskelet modelinin girişi: 640x640, görüntü sol üste yaslı, kalan yer gri
ICERIK = 512      # iskelet girişinde görüntünün uzun kenarı (AUTSL 512x512: ölçeklenmez)
POZ_DOLGU_Y, POZ_DOLGU_UV = 114, 128   # gri dolgu (RGB 114,114,114) YUV karşılığı
NOKTA = 11        # COCO 0-10: burun, 2 göz, 2 kulak, 2 omuz, 2 dirsek, 2 bilek
P = 3 * NOKTA + 1  # iskelet özellik vektörü: 11 x (x, y, güven) + kişi var mı = 34
EL = 224          # el noktaları modelinin (MediaPipe Hands) girişi: 224x224
EL_DONUS = 90     # kırpmanın döndürme adımı (derece): 90 = 0/90/180/270 (model içi kırpma), 0 = döndürme yok
EL_ESIK = 0.3     # bileğin güveni bunun altındaysa o el için el modeli çalışmaz
EL_VAR_ESIK = 0.5  # el modelinin "el var" çıktısı bunun altındaysa el yok sayılır
EL_KOL = ((9, 7, 5), (10, 8, 6))   # (bilek, dirsek, omuz): sol, sağ
EL_OZ = 2 * 20 + 1   # tek elin özelliği: 20 noktanın bileğe göre (x, y)'si (önkol yönünde, kırpma kenarına bölünmüş)
                     # + el var mı
E = 2 * EL_OZ        # iki el: 82
NOKTA_ADLARI = ["burun", "sol_goz", "sag_goz", "sol_kulak", "sag_kulak", "sol_omuz", "sag_omuz",
                "sol_dirsek", "sag_dirsek", "sol_bilek", "sag_bilek"]
AYNA = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9]   # yatay çevirmede sol <-> sağ

# BT.601 sınırlı aralık YUV -> RGB (0..255). TI'ın RGB_YUV_model_converter aracıyla aynı katsayılar.
YUV_RGB = np.array([[1.164, 0.0, 1.596],
                    [1.164, -0.391, -0.813],
                    [1.164, 2.018, 0.0]], dtype=np.float32)
YUV_RGB_EK = np.array([-222.912, 135.488, -276.928], dtype=np.float32)   # = -YUV_RGB @ [16, 128, 128]


# =====================================================================================
# 1) Video okuma: çözücünün verdiği YUV 4:2:0 düzlemleri
# =====================================================================================

def _duzlemler(kare):
    """PyAV karesinden (Y, U, V) uint8 düzlemlerini kopyalar; satır dolgusunu atar."""
    if kare.format.name not in ("yuv420p", "yuvj420p"):
        kare = kare.reformat(format="yuv420p")
    w, h = kare.width, kare.height
    cikti = []
    for i, (gw, gh) in enumerate([(w, h), ((w + 1) // 2, (h + 1) // 2), ((w + 1) // 2, (h + 1) // 2)]):
        d = kare.planes[i]
        a = np.frombuffer(d, np.uint8).reshape(d.height, d.line_size)[:gh, :gw]
        cikti.append(a.copy())
    donus = getattr(kare, "rotation", 0) or 0      # telefon videolarındaki döndürme bilgisi
    if donus % 360:
        k = (donus // 90) % 4
        cikti = [np.ascontiguousarray(np.rot90(a, k)) for a in cikti]
    return tuple(cikti)


def secilecek_kareler(toplam, fps, hedef_fps=None):
    """Videonun hangi karelerinin işleneceği: hedef_fps (varsayılan HEDEF_FPS) hızında, baştan.
    30 FPS videoda 15 FPS: 0, 2, 4, ... kareler."""
    h = hedef_fps or HEDEF_FPS
    adet = max(1, int(toplam / fps * h))
    return [min(round(k / h * fps), toplam - 1) for k in range(adet)]


def yuv_kareleri(yol, hedef_fps=None):
    """Videoyu çözer ve hedef_fps'e (varsayılan HEDEF_FPS) göre seçilen kareleri döndürür: ([(Y, U, V), ...], fps).
    Kareler RGB'ye çevrilmez: kartta da çözücü YUV (NV12) verir, renk dönüşümü modelin içindedir."""
    bilgi = {}
    kareler = list(yuv_akisi(yol, hedef_fps, bilgi))
    return kareler, bilgi.get("fps", 30.0)


def yuv_akisi(yol, hedef_fps=None, bilgi=None):
    """yuv_kareleri'nin akış hâli (kartta çözme ile işleme aynı anda yürüsün diye): seçilen kareleri sırayla verir.
    Seçim secilecek_kareler ile birebir aynıdır: k. kare, round(k / h * fps) sıradaki karedir ve toplam
    int(toplam_kare / fps * h) kare verilir. Toplam ancak sonda bilindiği için bir aday, onu geçerli kılacak kadar
    kare çözülünce verilir; video sonunda eksik kalırsa son kare tekrarlanır. bilgi (dict) verilirse "fps" yazılır."""
    h = hedef_fps or HEDEF_FPS
    if av is None:
        raise RuntimeError("PyAV yok: pip install av")
    with av.open(str(yol)) as kap:
        akis = kap.streams.video[0]
        akis.thread_type = "AUTO"
        fps = float(akis.average_rate or akis.guessed_rate or Fraction(30))
        if bilgi is not None:
            bilgi["fps"] = fps
        bekleyen = []                      # (k, düzlemler): seçildi, geçerliliği henüz kesin değil
        k = verilen = toplam = 0
        hedef, son = 0, None
        for i, kare in enumerate(kap.decode(akis)):
            d = None
            while hedef == i:
                d = d if d is not None else _duzlemler(kare)
                bekleyen.append((k, d))
                k += 1
                hedef = round(k / h * fps)
            son, toplam = kare, i + 1
            kesin = int(toplam / fps * h)  # en az bu kadar kare verilecek
            while bekleyen and bekleyen[0][0] < kesin:
                yield bekleyen.pop(0)[1]
                verilen += 1
        if toplam == 0:
            return
        adet = max(1, int(toplam / fps * h))
        for kk, d in bekleyen:
            if kk < adet:
                yield d
                verilen += 1
        son_d = None
        while verilen < adet:              # video sonu: son kare tekrarlanır
            son_d = son_d if son_d is not None else _duzlemler(son)
            yield son_d
            verilen += 1


# =====================================================================================
# 2) VPAC MSC (tiovxmultiscaler) taklidi
# =====================================================================================
# Kaynak: TI imaging (vx_vpac_msc_multi_scale_output_target.c, tivxVpacMscScaleUpdateStartPhases) ve
# edgeai-tiovx-modules (tiovx_multi_scaler_module_set_coeff). Varsayılanlar: çok fazlı filtre,
# 64 faz, katsayı kaydırma 8 (256 = 1), çift doğrusal: iki komşu piksel, ağırlıklar (256 - 4f, 4f).
# Başlangıç fazı = (giriş/çıkış * 0,5 - 0,5) piksel: piksel merkezleri hizalı (OpenCV INTER_LINEAR gibi).
# Ön süzgeç yoktur: büyük küçültmede INTER_AREA gibi ortalama almaz, örnekler. 1:1'de çıkış girişin aynısıdır.

def _msc_eksen(n_giris, n_cikis):
    """Bir eksen için MSC örnekleme: çıkış o -> giriş i0, i1 ve i1'in ağırlığı w (256 = 1)."""
    oran = np.float32(n_giris) / np.float32(n_cikis)
    bas = int(np.float32((oran * np.float32(0.5) - np.float32(0.5)) * np.float32(4096.0)) + np.float32(0.5))
    adim = (n_giris << 12) // n_cikis           # 12 bit kesirli adım
    acc = bas + adim * np.arange(n_cikis, dtype=np.int64)
    i0 = acc >> 12
    w = ((acc & 0xFFF) >> 6) << 2               # 64 faz, 8 bit katsayı
    i1 = np.clip(i0 + 1, 0, n_giris - 1)
    i0 = np.clip(i0, 0, n_giris - 1)
    return i0, i1, w


def _msc_gecis(duzlem, x0, y0, w, h, cw, ch):
    """Tek MSC geçişi: duzlem[y0:y0+h, x0:x0+w] -> (ch, cw), önce dikey sonra yatay, yuvarlamalı."""
    if (w, h) == (cw, ch):
        return np.ascontiguousarray(duzlem[y0:y0 + h, x0:x0 + w])
    b = duzlem[y0:y0 + h, x0:x0 + w].astype(np.int32)
    yi0, yi1, yw = _msc_eksen(h, ch)
    d = (b[yi0] * (256 - yw)[:, None] + b[yi1] * yw[:, None] + 128) >> 8
    xi0, xi1, xw = _msc_eksen(w, cw)
    return ((d[:, xi0] * (256 - xw) + d[:, xi1] * xw + 128) >> 8).astype(np.uint8)


def msc_asamalari(w, h, cw, ch):
    """TI'ın kuralı (edgeai-gst-apps): 4 kattan fazla küçültmede ara boyuta iki aşamada iner."""
    if w / cw > 4 or h / ch > 4:
        aw, ah = (w + cw) // 2, (h + ch) // 2
        aw, ah = aw + aw % 2, ah + ah % 2
        return [(aw, ah), (cw, ch)]
    return [(cw, ch)]


def nv12_olcekle(yuv, kutu, cw, ch):
    """NV12 görüntünün kutu=(x0, y0, w, h) bölgesini kırpar ve (cw, ch) boyutuna MSC gibi ölçekler.
    Dönüş: Y [ch, cw] ve iç içe UV [ch/2, cw/2, 2] (NV12 düzeni), uint8."""
    y, u, v = yuv
    x0, y0, w, h = kutu
    for (aw, ah) in msc_asamalari(w, h, cw, ch):
        y = _msc_gecis(y, x0, y0, w, h, aw, ah)
        u = _msc_gecis(u, x0 // 2, y0 // 2, w // 2, h // 2, aw // 2, ah // 2)
        v = _msc_gecis(v, x0 // 2, y0 // 2, w // 2, h // 2, aw // 2, ah // 2)
        x0, y0, w, h = 0, 0, aw, ah
    return y, np.stack([u, v], axis=-1)


def poz_boyutu(gw, gh):
    """İskelet modeli için tam karenin MSC çıkış boyutu: uzun kenar ICERIK (512), oran korunur (çift)."""
    olcek = ICERIK / max(gw, gh)
    return max(2, round(gw * olcek / 2) * 2), max(2, round(gh * olcek / 2) * 2)


def poz_tuvali(y, uv):
    """Ölçeklenmiş görüntüyü (Y [ph,pw], UV [ph/2,pw/2,2]) 640x640 griye sol üste yaslar."""
    ph, pw = y.shape
    Y = np.full((POZ, POZ), POZ_DOLGU_Y, np.uint8)
    UV = np.full((POZ // 2, POZ // 2, 2), POZ_DOLGU_UV, np.uint8)
    Y[:ph, :pw] = y
    UV[:ph // 2, :pw // 2] = uv
    return Y, UV


def poz_girisi(yuv):
    """Tam kare -> MSC ile uzun kenar 512 -> 640x640 NV12, kalan yer gri.
    Dönüş: Y [1,1,640,640], UV [1,320,320,2], ölçek (iskelet girişi pikseli / orijinal piksel)."""
    gh, gw = yuv[0].shape
    pw, ph = poz_boyutu(gw, gh)
    y, uv = nv12_olcekle(yuv, (0, 0, gw // 2 * 2, gh // 2 * 2), pw, ph)
    Y, UV = poz_tuvali(y, uv)
    return Y[None, None], UV[None], pw / (gw // 2 * 2)


def nv12_rgb(y, uv):
    """Modelin içindeki renk dönüşümünün numpy karşılığı (kontrol ve görselleştirme için): RGB float 0..255."""
    uv = uv.astype(np.float32).repeat(2, 0).repeat(2, 1)
    yuv = np.concatenate([y.astype(np.float32)[..., None], uv], -1)
    return np.clip(yuv @ YUV_RGB.T + YUV_RGB_EK, 0, 255)


# =====================================================================================
# 3) İskelet özellikleri
# =====================================================================================

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def kisi_sec(tespitler, esik=0.3):
    """İskelet modelinin çıktısından (her satır: x1 y1 x2 y2 skor sınıf + 17x(x y güven)) işaretçiyi seçer:
    skoru eşiği geçenler arasında kutusu en büyük olan. Yoksa None."""
    t = np.asarray(tespitler, dtype=np.float32).reshape(-1, 57)
    t = t[t[:, 4] >= esik]
    if len(t) == 0:
        return None
    alan = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    return t[int(np.argmax(alan))]


def ham_noktalar(tespit, olcek, guven_logit=True):
    """Seçilen kişiden 11 üst gövde noktası: [11, 3] = x, y (orijinal piksel), güven (0..1); ek olarak kutu."""
    k = tespit[6:].reshape(17, 3)[:NOKTA].copy()
    k[:, :2] /= olcek
    if guven_logit:
        k[:, 2] = _sigmoid(k[:, 2])
    return k, tespit[:4] / olcek


class IskeletIzleyici:
    """Kareleri sırayla alır, her kare için P=34 boyutlu iskelet özelliği üretir (kartta da aynı sınıf).
    Noktalar omuz ortasına göre kaydırılıp omuz genişliğine bölünür: konum ve uzaklıktan bağımsız.
    Omuzlar görünmezse son bilinen omuz ortası/genişliği, o da yoksa kişi kutusu kullanılır."""

    def __init__(self, esik=0.3):
        self.esik = esik
        self.merkez = None
        self.olcu = None

    def adim(self, noktalar, kutu):
        oz = np.zeros(P, dtype=np.float32)
        if noktalar is None:
            return oz
        sol, sag = noktalar[5], noktalar[6]
        if sol[2] >= self.esik and sag[2] >= self.esik and abs(sol[0] - sag[0]) > 1:
            self.merkez = (sol[:2] + sag[:2]) / 2
            self.olcu = float(np.hypot(*(sol[:2] - sag[:2])))
        elif self.merkez is None:
            gen = kutu[2] - kutu[0]
            self.merkez = np.array([(kutu[0] + kutu[2]) / 2, kutu[1] + 0.3 * (kutu[3] - kutu[1])], np.float32)
            self.olcu = max(1.0, 0.45 * gen)
        xy = (noktalar[:, :2] - self.merkez) / self.olcu
        g = noktalar[:, 2]
        xy[g < 0.2] = 0.0
        oz[0:3 * NOKTA:3] = xy[:, 0]
        oz[1:3 * NOKTA:3] = xy[:, 1]
        oz[2:3 * NOKTA:3] = g
        oz[-1] = 1.0
        return oz


def iskelet_ayna(oz):
    """Yatay çevrilmiş görüntünün iskelet özelliği: x işaret değiştirir, sol ve sağ yer değiştirir. oz: [..., P]"""
    oz = oz.copy()
    noktalar = oz[..., :3 * NOKTA].reshape(oz.shape[:-1] + (NOKTA, 3))[..., AYNA, :]
    noktalar[..., 0] *= -1
    oz[..., :3 * NOKTA] = noktalar.reshape(oz.shape[:-1] + (3 * NOKTA,))
    return oz


# =====================================================================================
# 3b) El kırpması: A53 ağırlık matrislerini kurar, kırpma el modelinin içinde (C7x)
# =====================================================================================

def el_kutulari(noktalar):
    """İskelet noktalarından ([11, 3]: x, y 640'lık iskelet girişinin pikselinde, güven 0..1) iki elin kırpması:
    [sol, sağ], her biri (merkez x, merkez y, kenar, açı) ya da bilek görünmüyorsa None.
    Açı önkolun (dirsek -> bilek) yönüdür: kırpma bu yönde döndürülürse parmaklar yukarı bakar.
    Kenar: önkolun 1,3 katı ya da omuz genişliğinin 0,9 katı (önkol kameraya dönükse kısa görünür)."""
    xy, g = noktalar[:, :2].astype(np.float64), noktalar[:, 2]
    omuz = float(np.hypot(*(xy[5] - xy[6]))) if g[5] >= EL_ESIK and g[6] >= EL_ESIK else 0.0
    sonuc = []
    for bilek, dirsek, omz in EL_KOL:
        if g[bilek] < EL_ESIK:
            sonuc.append(None)
            continue
        if g[dirsek] >= EL_ESIK:
            d = xy[bilek] - xy[dirsek]
        elif g[omz] >= EL_ESIK:
            d = 0.5 * (xy[bilek] - xy[omz])
        else:
            d = np.array([0.0, -1.0])
        L = float(np.hypot(*d))
        kenar = max(1.3 * L, 0.9 * omuz, 32.0)
        merkez = xy[bilek] + 0.35 * d
        aci = float(np.arctan2(d[0], -d[1])) if L > 1e-6 else 0.0
        sonuc.append((float(merkez[0]), float(merkez[1]), kenar, aci))
    return sonuc


def _eksen(bas, adim, n_cikis, n_giris):
    """Kırpmanın bir ekseni: çıkış i -> giriş konumu bas + adim * i (piksel merkezleri tamsayı).
    Çift doğrusal örnekleme için iki komşu ve ağırlıkları: (i0, w0, i1, w1); görüntü dışındaki komşunun ağırlığı 0
    (dışarısı: Y 0, UV 128; UV modelde 128 çıkarılıp sonra eklenir)."""
    x = bas + adim * np.arange(n_cikis, dtype=np.float64)
    x0 = np.floor(x).astype(np.int64)
    f = (x - x0).astype(np.float32)
    w0 = np.where((x0 >= 0) & (x0 < n_giris), 1 - f, 0).astype(np.float32)
    w1 = np.where((x0 + 1 >= 0) & (x0 + 1 < n_giris), f, 0).astype(np.float32)
    return np.clip(x0, 0, n_giris - 1), w0, np.clip(x0 + 1, 0, n_giris - 1), w1


def el_kirpma(kutu, adim_derece=None):
    """Bir elin kırpması (model içi): kutu = (merkez x, merkez y, kenar, açı) -> kırpmayı tanımlayan eksenler.
    Açı adim_derece'lik (varsayılan EL_DONUS) adımlara yuvarlanır; 90'da 0/90/180/270 olur. Bu açılarda kırpma
    ayrılabilir: önce satırlar, sonra sütunlar örneklenir; 90 ve 270'te sonuç devrilir (transpoze).
    Dönüş: dict(ay, ax, auy, aux: _eksen çıktıları; devrik: 0/1; fark: kalan açı (radyan))
      ay, auy: Y ve UV düzleminin satır ekseni (kırpmanın ilk ekseni), ax, aux: sütun ekseni.
    Kırpmanın merkez pikseli (111,5) kutunun merkezine denk gelir (A53'teki eski kırpmayla aynı)."""
    adim_derece = EL_DONUS if adim_derece is None else adim_derece
    cx, cy, kenar, aci = kutu
    if adim_derece:
        adim = np.deg2rad(adim_derece)
        q = int(np.round(aci / adim))
        tq = q * adim
    else:
        q, tq = 0, 0.0
    k = int(np.round(tq / (np.pi / 2))) % 4             # 90'ın katı (adim_derece 90'ın katı değilse kullanılmaz)
    a = kenar / EL
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    R = np.array([[c, -s], [s, c]], np.float64) * a
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    t_uv = 0.5 * (R @ np.array([0.5, 0.5]) + t) - 0.25   # UV yarı çözünürlükte, piksel merkezleri hizalı
    # x = R00 u + R01 v + tx, y = R10 u + R11 v + ty   (u sütun, v satır)
    if k % 2 == 0:      # y yalnız v'ye, x yalnız u'ya bağlı: kırpma = A · Y · Bᵀ
        sy, sx = R[1, 1], R[0, 0]
    else:               # y yalnız u'ya, x yalnız v'ye bağlı: kırpma = (A · Y · Bᵀ)ᵀ
        sy, sx = R[1, 0], R[0, 1]
    return dict(ay=_eksen(t[1], sy, EL, POZ), ax=_eksen(t[0], sx, EL, POZ),
                auy=_eksen(t_uv[1], sy, EL // 2, POZ // 2), aux=_eksen(t_uv[0], sx, EL // 2, POZ // 2),
                devrik=k % 2, fark=float(aci - tq))


def el_noktalari_giriste(kutu, noktalar, adim_derece=None):
    """El modelinin noktalarını (21 x (x, y, ...), 224'lük kırpmanın pikselinde) iskelet girişinin (640) pikseline
    çevirir: el_kirpma'daki eşlemenin aynısı (x, y) = R (u, v) + t. Görselleştirme için."""
    adim_derece = EL_DONUS if adim_derece is None else adim_derece
    cx, cy, kenar, aci = kutu
    tq = np.round(aci / np.deg2rad(adim_derece)) * np.deg2rad(adim_derece) if adim_derece else 0.0
    k = int(np.round(tq / (np.pi / 2))) % 4
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    R = np.array([[c, -s], [s, c]], np.float64) * (kenar / EL)
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    return np.asarray(noktalar, np.float64).reshape(-1, 3)[:, :2] @ R.T + t


def _yogun(eksen, n_giris):
    """_eksen çıktısından yoğun ağırlık matrisi [n_cikis, n_giris]."""
    i0, w0, i1, w1 = eksen
    W = np.zeros((len(i0), n_giris), np.float32)
    r = np.arange(len(i0))
    np.add.at(W, (r, i0), w0)
    np.add.at(W, (r, i1), w1)
    return W


def _secim(devrik):
    """Y kırpmasının devrik olup olmadığını seçen sabit matris: sec [1,1,448,224] = [I; 0] ya da [0; I].
    Model [K, Kᵀ] · sec hesaplar (yan yana birleştirme + matris çarpımı)."""
    I = np.eye(EL, dtype=np.float32)
    Z = np.zeros_like(I)
    return np.vstack([Z, I] if devrik else [I, Z])[None, None].copy()


class ElKirpmaGirdileri:
    """Kartta el modelinin kırpma girişleri (her el için, A53'te kurulur; her satırda iki ağırlık):
      Y:  ay [1,1,224,640] (satırlar), bxT [1,1,640,224] (sütunlar), sec [1,1,448,224] (devrik mi)
      UV: auv [1,1,224,640] (U ve V için blok köşegen satır ağırlıkları), bcT [1,1,640,112] (sütun ağırlıkları;
          devrikse ikinci yarısı dolu: model UV'yi devriğiyle yan yana koyar, hangi yarının okunacağını bcT seçer)
    Diziler bir kez ayrılır; her karede yalnızca önceki sıfır olmayan yerler temizlenip yenileri yazılır
    (PC'de ~0,2 ms). TIDL'de denenen biçimlerden yalnız bu ikisi birebir doğru çıktı (docs/kirpma_deneyi.md)."""

    SECIM = (_secim(0), _secim(1))

    def __init__(self):
        self.d = dict(ay=np.zeros((1, 1, EL, POZ), np.float32), bxT=np.zeros((1, 1, POZ, EL), np.float32),
                      auv=np.zeros((1, 1, EL, POZ), np.float32), bcT=np.zeros((1, 1, POZ, EL // 2), np.float32))
        self.yazilan = []

    def __call__(self, m):
        for ad, sira in self.yazilan:                   # önceki karenin ağırlıklarını sil
            self.d[ad][0, 0][sira] = 0.0
        self.yazilan = []
        r, ru = np.arange(EL), np.arange(EL // 2)

        def yaz(ad, satir, sutun, w):
            sira = (satir, sutun)
            np.add.at(self.d[ad][0, 0], sira, w)
            self.yazilan.append((ad, sira))

        i0, w0, i1, w1 = m["ay"]
        yaz("ay", r, i0, w0); yaz("ay", r, i1, w1)
        i0, w0, i1, w1 = m["ax"]
        yaz("bxT", i0, r, w0); yaz("bxT", i1, r, w1)
        dv = m["devrik"]
        satir, sutun = (m["auy"], m["aux"]) if dv == 0 else (m["aux"], m["auy"])
        i0, w0, i1, w1 = satir
        for blok in (0, 1):                             # U: satır 0..111 / sütun 0..319, V: 112.. / 320..
            yaz("auv", ru + blok * (EL // 2), i0 + blok * (POZ // 2), w0)
            yaz("auv", ru + blok * (EL // 2), i1 + blok * (POZ // 2), w1)
        i0, w0, i1, w1 = sutun
        yaz("bcT", i0 + dv * (POZ // 2), ru, w0); yaz("bcT", i1 + dv * (POZ // 2), ru, w1)
        self.d["sec"] = self.SECIM[dv]
        return self.d


def _ayrik_kirp(duzlem, ay, ax):
    """duzlem [H, W(, C)] -> satırlar ay ile, sütunlar ax ile örneklenmiş [n, n(, C)] (float32)."""
    i0, w0, i1, w1 = ay
    d = duzlem.astype(np.float32)
    sh = (-1,) + (1,) * (d.ndim - 1)
    satir = d[i0] * w0.reshape(sh) + d[i1] * w1.reshape(sh)
    i0, w0, i1, w1 = ax
    sh2 = (1, -1) + (1,) * (d.ndim - 2)
    return satir[:, i0] * w0.reshape(sh2) + satir[:, i1] * w1.reshape(sh2)


def el_kirp_model_ici(Y, UV, m, yuvarla=True):
    """Model içi kırpmanın numpy karşılığı (PC'de özellik çıkarma ve kontrol): (y [224,224], uv [112,112,2]).
    Modelde kırpma float kalır; yuvarla=True ise uint8'e yuvarlanır (el.onnx'in eski girişine verilebilir)."""
    y = _ayrik_kirp(Y, m["ay"], m["ax"])
    uv = _ayrik_kirp(UV.astype(np.float32) - 128.0, m["auy"], m["aux"]) + 128.0
    if m["devrik"]:
        y, uv = y.T, uv.transpose(1, 0, 2)
    if yuvarla:
        return np.clip(np.rint(y), 0, 255).astype(np.uint8), np.clip(np.rint(uv), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(y), np.ascontiguousarray(uv)


def _ornekle(duzlem, M, boyut, dolgu):
    """Çift doğrusal örnekleme: çıkış pikseli (u, v) -> giriş (x, y) = M @ (u, v, 1); dışarısı dolgu."""
    u = np.arange(boyut, dtype=np.float32)
    X = M[0, 0] * u[None, :] + M[0, 1] * u[:, None] + M[0, 2]
    Y = M[1, 0] * u[None, :] + M[1, 1] * u[:, None] + M[1, 2]
    x0, y0 = np.floor(X), np.floor(Y)
    fx, fy = X - x0, Y - y0
    x0, y0 = x0.astype(np.int32), y0.astype(np.int32)
    H, W = duzlem.shape[:2]
    kanal = duzlem.ndim == 3

    def al(yy, xx):
        icerde = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        v = duzlem[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)].astype(np.float32)
        return np.where(icerde[..., None] if kanal else icerde, v, np.float32(dolgu))

    if kanal:
        fx, fy = fx[..., None], fy[..., None]
    v = ((al(y0, x0) * (1 - fx) + al(y0, x0 + 1) * fx) * (1 - fy)
         + (al(y0 + 1, x0) * (1 - fx) + al(y0 + 1, x0 + 1) * fx) * fy)
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def el_kirp_a53(Y, UV, kutu):
    """v2'nin kırpması (karşılaştırma için; kartta artık kullanılmaz): tam açıyla döndürülmüş kırpma, A53'te numpy.
    Dönüş: y [224,224], uv [112,112,2]."""
    cx, cy, kenar, aci = kutu
    c, s = np.cos(aci), np.sin(aci)
    R = np.array([[c, -s], [s, c]]) * (kenar / EL)
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    t_uv = 0.5 * (R @ np.array([0.5, 0.5]) + t) - 0.25
    y = _ornekle(Y, np.hstack([R, t[:, None]]), EL, 0)
    uv = _ornekle(UV, np.hstack([R, t_uv[:, None]]), EL // 2, 128)
    return y, uv


def el_ozelligi(noktalar, var, fark=0.0):
    """El modelinin çıktısından (noktalar: 21 x (x, y, z), 224'lük kırpmanın pikselinde; var: 0..1) tek elin
    özelliği [EL_OZ]: 20 noktanın bileğe (0. nokta) göre (x, y)'si, kırpma kenarına bölünmüş + el var mı (1).
    fark: kırpmanın önkol yönünden kalan açısı (el_kirpma'nın "fark"ı): noktalar bu açı kadar geri döndürülür,
    böylece özellik her zaman önkol yönündedir (kırpma 90°'lik adımlarla dönse de). El yoksa sıfır."""
    oz = np.zeros(EL_OZ, np.float32)
    if var is None or float(var) < EL_VAR_ESIK:
        return oz
    n = np.asarray(noktalar, np.float32).reshape(21, 3)[:, :2]
    v = (n[1:] - n[0]) / EL
    if fark:
        c, s = np.cos(fark), np.sin(fark)
        v = v @ np.array([[c, -s], [s, c]], np.float32)   # her satır vektörü R(-fark) ile döner
    oz[:-1] = v.reshape(-1)
    oz[-1] = 1.0
    return oz


# =====================================================================================
# 4) Pencere
# =====================================================================================

def pencere_al(ozellikler, baslangic, n=None):
    """[T, D] özelliklerden n (varsayılan N) karelik pencereyi [D, n, 1] olarak keser. Klip kısaysa son kare
    tekrarlanır (eğitimde başlangıç eksi olabilir: o zaman baştaki kare tekrarlanır)."""
    n = n or N
    T = len(ozellikler)
    sira = [min(max(baslangic + i, 0), T - 1) for i in range(n)]
    return ozellikler[sira].T[:, :, None].copy()


def orta_baslangic(T, n=None):
    return max(0, (T - (n or N)) // 2)


VIDEO_UZANTILARI = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


def model_ayari(ayar):
    """Deney ayarından ZamanModeli'nin yapı argümanları (egit.py, disari_aktar.py ve ölçüm betikleri aynısını kullanır)."""
    return dict(genisleme=ayar.get("genisleme", 1), katman=ayar.get("katman", 1), genislemeler=ayar.get("genislemeler"),
                gizli=ayar.get("gizli", 128), iskelet_gizli=ayar.get("dal_gizli", 32), el_gizli=ayar.get("dal_gizli", 32),
                birakma=ayar.get("birakma", 0.3))


def isaretci_adi(klip):
    """Klip adından işaretçi: "signer12_sample5" ve v2'nin "train_signer12_sample5" adı -> "signer12".
    (Eskiden ilk parça alınıyordu; v2 adlarında "train" çıkıyor, gruplu çapraz doğrulama bozuluyordu.)"""
    import re
    m = re.search(r"signer\d+", str(klip))
    return m.group(0) if m else str(klip).split("_")[0]


def videolari_listele(kok):
    """Test klasöründeki videolar: [(kelime, yol), ...]. Düzen: <kök>/<kelime>/<video> ya da yarışmanın
    sınıflandırma biçimi <kök>/goruntuler/<kelime>/<video>. Adı KELIMELER'de olmayan klasör atlanır."""
    from pathlib import Path
    kok = Path(kok)
    if (kok / "goruntuler").is_dir():
        kok = kok / "goruntuler"
    cikti = []
    for klasor in sorted(p for p in kok.iterdir() if p.is_dir()):
        if klasor.name not in KELIMELER:
            print(f"'{klasor.name}' kelimelerden biri değil, atlandı")
            continue
        cikti += [(klasor.name, v) for v in sorted(klasor.iterdir()) if v.suffix.lower() in VIDEO_UZANTILARI]
    return cikti


# =====================================================================================
# 5) Modeller
# =====================================================================================

if torch is not None:
    class ModelIciOnIsleme(nn.Module):
        """Modelin ilk katmanları (kartta C7x'te çalışır):
        NV12 (Y uint8 [B,1,H,W], UV uint8 [B,H/2,W/2,2]) -> RGB (1x1 evrişim, BT.601) -> [0,255].
        bgr=True: kanal sırası BGR (iskelet modeli için)."""

        def __init__(self, bgr=False):
            super().__init__()
            agirlik = YUV_RGB[::-1].copy() if bgr else YUV_RGB
            ek = YUV_RGB_EK[::-1].copy() if bgr else YUV_RGB_EK
            self.renk = nn.Conv2d(3, 3, 1)
            with torch.no_grad():
                self.renk.weight.copy_(torch.from_numpy(agirlik).view(3, 3, 1, 1))
                self.renk.bias.copy_(torch.from_numpy(ek))
            self.renk.requires_grad_(False)

        def yuv(self, y, uv):
            """y float [B,1,H,W], uv float [B,2,H/2,W/2] -> RGB (0..255)."""
            uv = F.interpolate(uv, scale_factor=2.0, mode="nearest")   # 4:2:0 -> 4:4:4
            return torch.clamp(self.renk(torch.cat([y, uv], dim=1)), 0.0, 255.0)

        def forward(self, y, uv):
            return self.yuv(y.float(), uv.float().permute(0, 3, 1, 2))

    class ElKirpma(nn.Module):
        """El modelinin ön kısmı (kartta C7x_1): iskelet girişinden (y [1,1,640,640], uv [1,320,320,2], uint8)
        bir elin kırpması ve RGB'ye çevrilmesi -> [1,3,224,224] (0..255). Girişler: ElKirpmaGirdileri.
        Y:  K = ay · Y · bxT; 90° ve 270°'de devrilir: [K, Kᵀ] · sec.
        UV: X = [[U; V], [Uᵀ; Vᵀ]] (U ve V alt alta, devrikleri yanda; [640, 640]), K_uv = auv · (X - 128) · bcT + 128.
            auv blok köşegen olduğu için çarpımlarda yayınlama (broadcast) gerekmez; devrik seçimi bcT'dedir.
        TIDL'de denenen başka biçimler (değişkenle çarpma/toplama, işaretli değerlerde seçim, dilimleme) yanlış
        sonuç verdi; bu biçim kart taklidinde float ile birebir aynıdır (ortalama fark < 0,01 gri seviye)."""

        def __init__(self):
            super().__init__()
            self.on = ModelIciOnIsleme()

        def forward(self, y, uv, ay, bxT, sec, auv, bcT):
            yk = torch.matmul(torch.matmul(ay, y.float()), bxT)                          # [1,1,224,224]
            yk = torch.matmul(torch.cat([yk, yk.transpose(2, 3)], dim=3), sec)
            uvp = (uv.float() - 128.0).permute(0, 3, 1, 2)                               # [1,2,320,320]
            x = torch.cat([uvp.reshape(1, 1, POZ, POZ // 2), uvp.transpose(2, 3).reshape(1, 1, POZ, POZ // 2)], dim=3)
            uvk = (torch.matmul(torch.matmul(auv, x), bcT) + 128.0).reshape(1, 2, EL // 2, EL // 2)
            return self.on.yuv(yk, uvk)

    def _zaman_dali(giris, cikis, genisleme=1):
        return nn.Sequential(nn.Conv2d(giris, cikis, kernel_size=(3, 1), dilation=(genisleme, 1), bias=False),
                             nn.BatchNorm2d(cikis), nn.ReLU())

    class ZamanModeli(nn.Module):
        """Son N karenin özelliklerini okur -> [B,K]: iskelet [B,P,N,1], eller [B,E,N,1].
        Zaman yükseklik ekseninde; çekirdek 3x1, adım 1, dolgu yok (TIDL kuralları).
        giris: "iskelet+el" (son model) ya da "iskelet". genisleme: evrişimlerin zaman genişlemesi (dilation);
        15 FPS'te 2: alıcı alan 7,5 FPS'teki modelle aynı süreyi kapsar. katman: ortak evrişim sayısı."""

        def __init__(self, sinif_sayisi, giris="iskelet+el", gizli=128, iskelet_gizli=32, el_gizli=32, birakma=0.3,
                     genisleme=1, katman=1, genislemeler=None):
            # genislemeler: ortak evrişimlerin her birinin zaman genişlemesi (verilirse katman = uzunluğu); dolgu
            # olmadığı için her katman pencereyi 2·genişleme kare kısaltır (32 karede toplam en çok ~28)
            super().__init__()
            self.giris = giris
            self.iskelet_dali = _zaman_dali(P, iskelet_gizli, genisleme)
            dal = iskelet_gizli
            if giris == "iskelet+el":
                self.el_dali = _zaman_dali(E, el_gizli, genisleme)
                dal += el_gizli
            katmanlar = []
            genislemeler = list(genislemeler) if genislemeler else [genisleme] * katman
            for i, g in enumerate(genislemeler):
                katmanlar += [nn.Conv2d(dal if i == 0 else gizli, gizli, kernel_size=(3, 1), dilation=(g, 1),
                                        bias=False), nn.BatchNorm2d(gizli), nn.ReLU()]
            self.ortak = nn.Sequential(*katmanlar, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(birakma),
                                       nn.Linear(gizli, sinif_sayisi))

        def forward(self, *girdiler):
            dallar = [self.iskelet_dali(girdiler[0])]
            if self.giris == "iskelet+el":
                dallar.append(self.el_dali(girdiler[1]))
            x = dallar[0] if len(dallar) == 1 else torch.cat(dallar, dim=1)
            return self.ortak(x)
