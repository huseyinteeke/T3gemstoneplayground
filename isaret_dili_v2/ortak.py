# ortak.py — v2: diğer betiklerin birlikte kullandığı ayarlar, ön işleme, iskelet özellikleri ve modeller.
#
# v1'den farkı (model_kararlar.txt):
#   1) Ölçekleme kartta VPAC'ın MSC donanımında yapılır (tiovxmultiscaler). Eğitimde MSC'nin davranışı
#      bire bir taklit edilir: TI sürücüsündeki başlangıç fazı, 64 fazlı çift doğrusal katsayılar,
#      4 kattan büyük küçültmede TI'ın iki aşamalı kuralı.
#   2) Renk dönüşümü (NV12 -> RGB) ve normalizasyon modelin içindedir: kartta C7x'te çalışır.
#      Model, çözücünün verdiği NV12 görüntüyü (Y düzlemi + iç içe UV düzlemi, uint8) doğrudan alır.
#   3) Vücut iskeleti: TI'ın YOLOX-pose modeli (KD-7060) üst gövdenin 11 noktasını verir; bu noktalar
#      omuzlara göre ölçeklenip zaman modeline verilir.
#   4) El şekli: bileklerin çevresi (önkol yönünde döndürülmüş kırpma) MediaPipe'ın el noktaları modeline
#      (ikinci C7x çekirdeği) verilir; her elin 21 noktası zaman modelinin ikinci girişidir.
#   5) 15 FPS denendi (iki faz, B2): anlamlı kazanç yok; kart 7,5 FPS işler (FAZ = 1).
#
# Video, eğitimde de RGB'ye çevrilmeden ham YUV olarak okunur (PyAV): kartta çözücü de YUV verir.

from fractions import Fraction

import numpy as np

try:
    import av
except ImportError:  # kartta GStreamer kullanılır, PyAV gerekmez
    av = None

try:  # TI derleme ortamında PyTorch yoktur; orada yalnızca ön işleme kullanılır
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
except ImportError:
    torch = None

# ---- Ayarlar ----
# AUTSL (Türk İşaret Dili) 20 kelime, sıra veri_autsl/kelimeler.txt ile aynı (autsl_indir.py VARSAYILAN) +
# "diger": listede olmayan 40 AUTSL kelimesi (autsl_indir.py --diger 40); canlıda "başka işaret" demek, yazılmaz.
# Sıra modelin çıkış sırasıdır: egit.py, disari_aktar.py (siniflar.txt) ve kart kodu bunu kullanır.
KELIMELER = ["selam", "tesekkur", "evet", "hayir", "tamam", "yardim", "ozur_dilemek", "hoscakal", "anne", "baba",
             "arkadas", "ev", "okul", "doktor", "hastane", "telefon", "icmek", "yemek", "nasil", "nerede", "diger"]
N = 16            # pencere: zaman modelinin gördüğü kare sayısı (16 / 7,5 ≈ 2,1 s)
ZAMAN_FPS = 7.5   # zaman modelinin gördüğü kare hızı (16 kare ≈ 2,1 s)
FAZ = 1           # kartta kaç faz işlenir. 1: 7,5 FPS. 2: 15 FPS, zaman modeli çift ve tek kareleri iki ayrı pencere
                  # olarak görür, tahminler ortalanır (deney B2). B2 ölçümde anlamlı kazanç getirmedi (SONUCLAR.md).
HEDEF_FPS = ZAMAN_FPS * FAZ   # kartta saniyede işlenen kare; 30 FPS kamerada her 4. kare
OZELLIK_FPS = 15.0  # eğitim özelliklerinin kare hızı (ozellik_cikar.py): 7,5 FPS'in iki fazı birden (B1 ve B2 için)
ESKI_FPS = 7.5    # v1'in ve görüntü (CNN) deneylerinin kare hızı
GORUNTU = 224     # CNN girişinin kenarı
C = 1280          # MobileNetV2'nin özellik vektörü uzunluğu
POZ = 640         # iskelet modelinin girişi: 640x640, görüntü sol üste yaslı, kalan yer gri
POZ_DOLGU_Y, POZ_DOLGU_UV = 114, 128   # gri dolgu (RGB 114,114,114) YUV karşılığı
NOKTA = 11        # COCO 0-10: burun, 2 göz, 2 kulak, 2 omuz, 2 dirsek, 2 bilek
P = 3 * NOKTA + 1  # iskelet özellik vektörü: 11 x (x, y, güven) + kişi var mı = 34
EL = 224          # el noktaları modelinin (MediaPipe Hands) girişi: 224x224, önkol yönünde döndürülmüş kırpma
EL_ESIK = 0.3     # bileğin güveni bunun altındaysa o el için el modeli çalışmaz
EL_VAR_ESIK = 0.5  # el modelinin "el var" çıktısı bunun altındaysa el yok sayılır
EL_KOL = ((9, 7, 5), (10, 8, 6))   # (bilek, dirsek, omuz): sol, sağ
EL_OZ = 2 * 20 + 1   # tek elin özelliği: 20 noktanın bileğe göre (x, y)'si (kırpma kenarına bölünmüş) + el var mı
E = 2 * EL_OZ        # iki el: 82
NOKTA_ADLARI = ["burun", "sol_goz", "sag_goz", "sol_kulak", "sag_kulak", "sol_omuz", "sag_omuz",
                "sol_dirsek", "sag_dirsek", "sol_bilek", "sag_bilek"]
AYNA = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9]   # yatay çevirmede sol <-> sağ

ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
SAPMA = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# BT.601 sınırlı aralık YUV -> RGB (0..255). TI'ın RGB_YUV_model_converter aracıyla aynı katsayılar.
# Telefon, web kamerası ve OpenCV ile kaydedilen videoların çoğu bu biçimdedir.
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
    """Videonun hangi karelerinin işleneceği (v1 ile aynı kural): hedef_fps (varsayılan HEDEF_FPS) hızında, baştan.
    15 FPS'in çift sıradaki kareleri 7,5 FPS'in kareleriyle aynıdır."""
    h = hedef_fps or HEDEF_FPS
    adet = max(1, int(toplam / fps * h))
    return [min(round(k / h * fps), toplam - 1) for k in range(adet)]


def yuv_kareleri(yol, hedef_fps=None):
    """Videoyu çözer ve hedef_fps'e (varsayılan HEDEF_FPS) göre seçilen kareleri [(Y, U, V), ...] olarak döndürür.
    Kareler RGB'ye çevrilmez: kartta da çözücü YUV (NV12) verir, renk dönüşümü modelin içindedir."""
    h = hedef_fps or HEDEF_FPS
    if av is None:
        raise RuntimeError("PyAV yok: pip install av")
    with av.open(str(yol)) as kap:
        akis = kap.streams.video[0]
        akis.thread_type = "AUTO"
        fps = float(akis.average_rate or akis.guessed_rate or Fraction(30))
        aday, k, hedef, son, toplam = {}, 0, 0, None, 0
        for i, kare in enumerate(kap.decode(akis)):
            d = None
            while hedef == i:                  # bu kare seçilebilir (düşük FPS'te birden çok kez)
                d = d if d is not None else _duzlemler(kare)
                aday[k] = d
                k += 1
                hedef = round(k / h * fps)
            son, toplam = kare, i + 1
    if toplam == 0:
        return [], fps
    son_d = None
    cikti = []
    for k, idx in enumerate(secilecek_kareler(toplam, fps, h)):
        if k in aday and round(k / h * fps) == idx:
            cikti.append(aday[k])
        else:                                  # video sonu: son kare tekrarlanır
            son_d = son_d if son_d is not None else _duzlemler(son)
            cikti.append(son_d)
    return cikti, fps


# =====================================================================================
# 2) VPAC MSC (tiovxmultiscaler) taklidi
# =====================================================================================
# Kaynak: TI imaging (vx_vpac_msc_multi_scale_output_target.c, tivxVpacMscScaleUpdateStartPhases) ve
# edgeai-tiovx-modules (tiovx_multi_scaler_module_set_coeff). Varsayılanlar: çok fazlı filtre,
# 64 faz, katsayı kaydırma 8 (256 = 1), çift doğrusal: iki komşu piksel, ağırlıklar (256 - 4f, 4f).
# Başlangıç fazı = (giriş/çıkış * 0,5 - 0,5) piksel: piksel merkezleri hizalı (OpenCV INTER_LINEAR gibi).
# Ön süzgeç yoktur: büyük küçültmede INTER_AREA gibi ortalama almaz, örnekler.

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


def orta_kare_kutu(gw, gh):
    """Kartın CNN kırpması: görüntünün ortasından kare (çift sayılar, NV12 kuralı)."""
    k = min(gw, gh) // 2 * 2
    return ((gw - k) // 4 * 2, (gh - k) // 4 * 2, k, k)


def poz_boyutu(gw, gh):
    """İskelet modeli için tam karenin MSC çıkış boyutu: uzun kenar 640, oran korunur (çift)."""
    olcek = POZ / max(gw, gh)
    return max(2, round(gw * olcek / 2) * 2), max(2, round(gh * olcek / 2) * 2)


def poz_girisi(yuv):
    """Tam kare -> MSC ile 640 x (oran) -> 640x640 NV12, kalan yer gri. Dönüş: Y [1,1,640,640], UV [1,320,320,2]."""
    gh, gw = yuv[0].shape
    pw, ph = poz_boyutu(gw, gh)
    y, uv = nv12_olcekle(yuv, (0, 0, gw // 2 * 2, gh // 2 * 2), pw, ph)
    Y = np.full((POZ, POZ), POZ_DOLGU_Y, np.uint8)
    UV = np.full((POZ // 2, POZ // 2, 2), POZ_DOLGU_UV, np.uint8)
    Y[:ph, :pw] = y
    UV[:ph // 2, :pw // 2] = uv
    return Y[None, None], UV[None], POZ / max(gw, gh)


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
# 3b) El kırpması (kartta A53'te; el modeli C7x'te)
# =====================================================================================

def el_kutulari(noktalar):
    """İskelet noktalarından ([11, 3]: x, y 640'lık iskelet girişinin pikselinde, güven 0..1) iki elin kırpması:
    [sol, sağ], her biri (merkez x, merkez y, kenar, açı) ya da bilek görünmüyorsa None.
    Kırpma önkol (dirsek -> bilek) yönünde döndürülür: parmaklar yukarı bakar (MediaPipe'ın beklediği gibi).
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


def el_kirp(Y, UV, kutu):
    """NV12 iskelet girişinden (Y [640,640], UV [320,320,2]) bir elin kırpması: y [224,224], uv [112,112,2].
    Kırpmanın merkez pikseli (111,5) el kutusunun merkezine, yukarı yönü önkol yönüne denk gelir."""
    cx, cy, kenar, aci = kutu
    c, s = np.cos(aci), np.sin(aci)
    R = np.array([[c, -s], [s, c]]) * (kenar / EL)
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    t_uv = 0.5 * (R @ np.array([0.5, 0.5]) + t) - 0.25          # UV yarı çözünürlükte, piksel merkezleri hizalı
    y = _ornekle(Y, np.hstack([R, t[:, None]]), EL, 0)
    uv = _ornekle(UV, np.hstack([R, t_uv[:, None]]), EL // 2, 128)
    return y, uv


def el_kirp_cv2(Y, UV, kutu):
    """el_kirp'in OpenCV (cv2.warpAffine) karşılığı: aynı dönüşüm, kartın A53'ünde ~12 kat hızlı (el başına ~5 ms,
    numpy ~60 ms). Piksellerin ~%98'i birebir aynı, en büyük fark 3 gri seviyesi (cv2'nin sabit noktalı ağırlıkları);
    el modelinin noktalarında en fazla ~1 px (224'lük kırpmada), yani 16 bit nicemlemenin farkı düzeyinde.
    Eğitim özellikleri el_kirp ile çıkarıldı; canlı kipte hız için bu kullanılır."""
    import cv2
    cx, cy, kenar, aci = kutu
    c, s = np.cos(aci), np.sin(aci)
    R = np.array([[c, -s], [s, c]]) * (kenar / EL)
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    t_uv = 0.5 * (R @ np.array([0.5, 0.5]) + t) - 0.25
    bayrak = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    y = cv2.warpAffine(Y, np.hstack([R, t[:, None]]), (EL, EL), flags=bayrak,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    uv = cv2.warpAffine(UV, np.hstack([R, t_uv[:, None]]), (EL // 2, EL // 2), flags=bayrak,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128))
    return y, uv


def el_ozelligi(noktalar, var):
    """El modelinin çıktısından (noktalar: 21 x (x, y, z), 224'lük kırpmanın pikselinde; var: 0..1) tek elin
    özelliği [EL_OZ]: 20 noktanın bileğe (0. nokta) göre (x, y)'si, kırpma kenarına bölünmüş + el var mı (1).
    Kırpma önkola göre döndürüldüğü için bu, el şeklini ve kola göre duruşunu anlatır. El yoksa sıfır."""
    oz = np.zeros(EL_OZ, np.float32)
    if var is None or float(var) < EL_VAR_ESIK:
        return oz
    n = np.asarray(noktalar, np.float32).reshape(21, 3)[:, :2]
    oz[:-1] = ((n[1:] - n[0]) / EL).reshape(-1)
    oz[-1] = 1.0
    return oz


# =====================================================================================
# 4) Pencere
# =====================================================================================

def pencere_al(ozellikler, baslangic):
    """[T, D] özelliklerden N karelik pencereyi [D, N, 1] olarak keser. Klip kısaysa son kare tekrarlanır;
    baslangic negatifse (eğitimde yerleşim çeşitlemesi) baştaki eksik kareler ilk karenin tekrarıdır."""
    T = len(ozellikler)
    sira = [min(max(baslangic + i, 0), T - 1) for i in range(N)]
    return ozellikler[sira].T[:, :, None].copy()


def orta_baslangic(T):
    return max(0, (T - N) // 2)


def faz_pencereleri(ozellikler, son=False):
    """HEDEF_FPS'teki [T, D] özelliklerden zaman modelinin pencereleri: her faz (FAZ = 2 ise çift ve tek sıradaki
    kareler, 7,5 FPS) için ortadaki (son=True: en son) N kare -> [[D, N, 1], ...]. Tahmin, fazların
    olasılıklarının ortalamasıdır. FAZ = 1 (son model): tek pencere."""
    cikti = []
    for f in range(FAZ):
        d = ozellikler[f::FAZ]
        if len(d):
            cikti.append(pencere_al(d, max(0, len(d) - N) if son else orta_baslangic(len(d))))
    return cikti


VIDEO_UZANTILARI = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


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
        NV12 (Y uint8 [B,1,H,W], UV uint8 [B,H/2,W/2,2]) -> RGB (1x1 evrişim, BT.601) -> [0,255] -> ImageNet
        normalizasyonu (x - ortalama) * ölçek. bgr=True: kanal sırası BGR (iskelet modeli için)."""

        def __init__(self, normalize=True, bgr=False):
            super().__init__()
            agirlik = YUV_RGB[::-1].copy() if bgr else YUV_RGB
            ek = YUV_RGB_EK[::-1].copy() if bgr else YUV_RGB_EK
            self.renk = nn.Conv2d(3, 3, 1)
            with torch.no_grad():
                self.renk.weight.copy_(torch.from_numpy(agirlik).view(3, 3, 1, 1))
                self.renk.bias.copy_(torch.from_numpy(ek))
            self.renk.requires_grad_(False)
            self.normalize = normalize
            self.register_buffer("eksi_ortalama", torch.from_numpy(-255.0 * ORTALAMA).view(1, 3, 1, 1))
            self.register_buffer("olcek", torch.from_numpy(1.0 / (255.0 * SAPMA)).view(1, 3, 1, 1))

        def forward(self, y, uv):
            uv = uv.float().permute(0, 3, 1, 2)                       # [B,2,H/2,W/2]
            uv = F.interpolate(uv, scale_factor=2.0, mode="nearest")  # 4:2:0 -> 4:4:4
            x = self.renk(torch.cat([y.float(), uv], dim=1))
            x = torch.clamp(x, 0.0, 255.0)
            if self.normalize:
                x = (x + self.eksi_ortalama) * self.olcek
            return x

    class CNNGovde(nn.Module):
        """NV12 224x224 -> 1x1280. ImageNet'te eğitilmiş MobileNetV2 gövdesi (dondurulmuş)."""

        def __init__(self):
            super().__init__()
            self.on_isleme = ModelIciOnIsleme()
            ag = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
            self.ozellik = ag.features
            self.ortalama = nn.AdaptiveAvgPool2d(1)

        def forward(self, y, uv):
            return torch.flatten(self.ortalama(self.ozellik(self.on_isleme(y, uv))), 1)

    def _zaman_dali(giris, cikis):
        return nn.Sequential(nn.Conv2d(giris, cikis, kernel_size=(3, 1), bias=False),
                             nn.BatchNorm2d(cikis), nn.ReLU())

    class ZamanModeli(nn.Module):
        """Son N karenin özelliklerini okur -> [B,K]: CNN vektörleri [B,C,N,1], iskelet [B,P,N,1], eller [B,E,N,1].
        Zaman yükseklik ekseninde; çekirdek 3x1, adım 1, dolgu yok (TIDL kuralları).
        giris: "iskelet+el" (son model), "iskelet", "cnn" ya da "ikisi" (CNN + iskelet; karşılaştırma deneyleri)."""

        def __init__(self, sinif_sayisi, giris="ikisi", gizli=128, iskelet_gizli=32, birakma=0.3, kip_birakma=0.0,
                     el_gizli=32):
            super().__init__()
            self.giris = giris
            self.kip_birakma = kip_birakma      # eğitimde örneklerin bu kadarında görüntü dalı sıfırlanır
            dal = 0
            if giris in ("ikisi", "cnn"):
                self.cnn_dali = _zaman_dali(C, gizli)
                dal += gizli
            if giris in ("ikisi", "iskelet", "iskelet+el"):
                self.iskelet_dali = _zaman_dali(P, iskelet_gizli)
                dal += iskelet_gizli
            if giris == "iskelet+el":
                self.el_dali = _zaman_dali(E, el_gizli)
                dal += el_gizli
            self.ortak = nn.Sequential(
                nn.Conv2d(dal, gizli, kernel_size=(3, 1), bias=False), nn.BatchNorm2d(gizli), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(birakma), nn.Linear(gizli, sinif_sayisi))

        def forward(self, *girdiler):
            dallar = []
            if self.giris == "ikisi":
                cnn, iskelet = girdiler
                c = self.cnn_dali(cnn)
                if self.training and self.kip_birakma > 0:     # kip bırakma: model iskelete de dayanmayı öğrenir
                    c = c * (torch.rand(c.shape[0], 1, 1, 1) >= self.kip_birakma).to(c.dtype)
                dallar = [c, self.iskelet_dali(iskelet)]
            elif self.giris == "cnn":
                dallar = [self.cnn_dali(girdiler[0])]
            elif self.giris == "iskelet+el":
                dallar = [self.iskelet_dali(girdiler[0]), self.el_dali(girdiler[1])]
            else:
                dallar = [self.iskelet_dali(girdiler[-1])]
            x = dallar[0] if len(dallar) == 1 else torch.cat(dallar, dim=1)
            return self.ortak(x)
