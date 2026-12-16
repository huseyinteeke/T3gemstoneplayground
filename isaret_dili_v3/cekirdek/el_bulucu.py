# el_bulucu.py — iskeletten bağımsız el bulucu: MediaPipe palm detection (192x192, Apache 2.0) çıktısını çözer,
# el kırpmalarını (ROI) kurar ve sol/sağ ele atar. Kartta A53'te çalışır (numpy; çözme + NMS < 1 ms).
# Model: onnx/avuc.onnx (avuc_hazirla.py üretir; girişi iskelet modelinin 640x640 NV12 tamponu, kartta C7x_2).
# Çıktı biçimi ortak.el_kutulari ile aynı: [sol, sağ], her biri (merkez x, merkez y, kenar, açı) | None,
# 640'lık iskelet girişinin pikselinde; açı: kırpma bu açıyla döndürülünce parmaklar yukarı bakar.
#
# Neden: ortak.el_kutulari kutuyu dirsek -> bilek yönünden kurar. Kamera yakın/alçakken dirsekler kadraj dışında
# kalır, yön ve merkez yanlış olur, kutu avucun altına düşer ve el modeli eli kaybeder (docs/SORUNLAR.md).
# Avuç bulucu eli görüntüden bulur; iskelet yalnız sol/sağ ayrımında kullanılır.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import cv2   # başta: avuç girişinde (iş parçacığında) ilk kullanımda yüklenince kartta ~3 s duruyordu
import numpy as np

import ortak
from ortak import EL_KOL

AVUC = 192          # avuç modelinin girişi
AVUC_ALAN = 512     # avuç modeli iskelet girişinin sol üstteki 512x512'sine bakar (görüntünün tamamı; kalan gri)
AVUC_ESIK = 0.5     # avuç skoru eşiği (MediaPipe: 0,5)
NMS_ESIK = 0.3      # ağırlıklı NMS'in örtüşme eşiği (MediaPipe: 0,3)
# MediaPipe'ın avuçtan el kırpmasına dönüşümü (palm_detection_detection_to_roi): kare, uzun kenarın 2,6 katı,
# parmaklar yönünde kutu yüksekliğinin yarısı kadar kaydırılır; dönüş bilekten (0) orta parmak tabanına (2).
ROI_OLCEK = 2.6
ROI_KAYMA = 0.5
# Takip (isteğe bağlı): bulucu eli kaçırdığında önceki karenin el noktalarından kırpma
# (MediaPipe hand_landmark_landmarks_to_roi: ölçek 2,0, kayma 0,1).
TAKIP_OLCEK = 2.0
TAKIP_KAYMA = 0.1
TAKIP_KUTU_NOKTALARI = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
TAKIP_ESIK = 0.5    # takip: önceki karede el modelinin "el var" skoru bunu geçtiyse o elin noktaları kullanılır.
                    # Özellikler bununla çıkarıldı; ortak.EL_VAR_ESIK'ten (zaman modeline giden özellik) bağımsızdır.


def _capalar():
    """SSD çapaları (MediaPipe palm_detection_full: 4 katman, adımlar 8, 16, 16, 16; sabit boy; 2016 çapa).
    Aynı adımlı katmanlar birleşir: 24x24x2 + 12x12x6. Dönüş [2016, 2] (merkez x, y; 0..1)."""
    adimlar = [8, 16, 16, 16]
    capa = []
    i = 0
    while i < len(adimlar):
        n = 0
        j = i
        while j < len(adimlar) and adimlar[j] == adimlar[i]:
            n += 2          # her katman: en-boy oranı 1 + ara ölçek -> 2 çapa
            j += 1
        g = AVUC // adimlar[i]
        yy, xx = np.meshgrid((np.arange(g) + 0.5) / g, (np.arange(g) + 0.5) / g, indexing="ij")
        merkez = np.stack([xx.ravel(), yy.ravel()], 1)
        capa.append(np.repeat(merkez, n, axis=0))
        i = j
    return np.concatenate(capa).astype(np.float32)


CAPALAR = _capalar()
EN_FAZLA_ADAY = 64
TANI = {"aday": 0, "en_yuksek": 0.0}   # son çözmenin eşiği geçen aday sayısı ve en yüksek skoru (canlı tanı için)


def coz(kutular, skorlar, esik=None):
    """Avuç modelinin ham çıktısı (kutular [2016, 18], skorlar [2016] logit) -> tespitler:
    [(skor, kutu [xmin, ymin, xmax, ymax], noktalar [7, 2])], 0..1 (avuç girişine göre), ağırlıklı NMS'ten sonra."""
    esik = AVUC_ESIK if esik is None else esik
    kutular = np.asarray(kutular, np.float32).reshape(-1, 18)
    s = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(skorlar, np.float32).ravel(), -80, 80)))
    sec = np.nonzero(s >= esik)[0]
    TANI["aday"], TANI["en_yuksek"] = len(sec), float(s.max()) if s.size else 0.0
    if len(sec) == 0:
        return []
    if len(sec) > EN_FAZLA_ADAY:     # bozuk/aşırı çıktıda NMS döngüsü saniyeler sürmesin: en yüksek skorlular kalır
        sec = sec[np.argsort(-s[sec])[:EN_FAZLA_ADAY]]
    k = kutular[sec] / AVUC
    c = CAPALAR[sec]
    cx, cy = k[:, 0] + c[:, 0], k[:, 1] + c[:, 1]
    w, h = k[:, 2], k[:, 3]
    kutu = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    nok = k[:, 4:].reshape(-1, 7, 2) + c[:, None, :]
    s = s[sec]
    sira = np.argsort(-s)
    sonuc = []
    kalan = list(sira)
    while kalan:
        bas = kalan[0]
        x1 = np.maximum(kutu[bas, 0], kutu[kalan, 0])
        y1 = np.maximum(kutu[bas, 1], kutu[kalan, 1])
        x2 = np.minimum(kutu[bas, 2], kutu[kalan, 2])
        y2 = np.minimum(kutu[bas, 3], kutu[kalan, 3])
        kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        alan = (kutu[kalan, 2] - kutu[kalan, 0]) * (kutu[kalan, 3] - kutu[kalan, 1])
        iou = kes / (alan[0] + alan - kes + 1e-9)
        grup = [kalan[i] for i in range(len(kalan)) if iou[i] > NMS_ESIK]
        a = s[grup] / s[grup].sum()
        sonuc.append((float(s[bas]), (kutu[grup] * a[:, None]).sum(0), (nok[grup] * a[:, None, None]).sum(0)))
        kalan = [kalan[i] for i in range(len(kalan)) if iou[i] <= NMS_ESIK]
    return sonuc


def _aci(bilek, ust):
    """Bilekten parmaklara doğru vektörün açısı: ortak.el_kutulari'nın açısıyla aynı anlam (0 = parmaklar yukarı)."""
    d = np.asarray(ust, np.float64) - np.asarray(bilek, np.float64)
    return float(np.arctan2(d[0], -d[1])) if np.hypot(*d) > 1e-6 else 0.0


def tespit_kutusu(tespit):
    """Bir avuç tespiti -> el kırpması (cx, cy, kenar, açı), 640'lık iskelet girişinin pikselinde."""
    _, kutu, nok = tespit
    kutu = kutu * AVUC_ALAN
    nok = nok * AVUC_ALAN
    aci = _aci(nok[0], nok[2])
    w, h = kutu[2] - kutu[0], kutu[3] - kutu[1]
    yukari = np.array([np.sin(aci), -np.cos(aci)])          # kırpmanın "yukarısı" (parmaklar) görüntüde
    merkez = np.array([(kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2]) + ROI_KAYMA * h * yukari
    return (float(merkez[0]), float(merkez[1]), float(ROI_OLCEK * max(w, h)), aci)


def noktalardan_kutu(n640):
    """Önceki karenin el noktalarından (21 x (x, y), 640'lık girişte) bu karenin kırpması (takip)."""
    n = np.asarray(n640, np.float64)[:, :2]
    ust = (n[5] + n[13]) / 2 * 0.25 + n[9] * 0.75            # MediaPipe: orta parmak tabanı, işaret ve yüzükle
    aci = _aci(n[0], ust)
    c, s = np.cos(aci), np.sin(aci)
    p = n[TAKIP_KUTU_NOKTALARI]
    R = np.array([[c, s], [-s, c]])                          # görüntü -> kırpma ekseni (parmaklar yukarı)
    q = p @ R.T
    lo, hi = q.min(0), q.max(0)
    w, h = hi - lo
    orta = R.T @ ((lo + hi) / 2)
    yukari = np.array([s, -c])
    merkez = orta + TAKIP_KAYMA * h * yukari
    return (float(merkez[0]), float(merkez[1]), float(TAKIP_OLCEK * max(w, h)), aci)


def _taraf_ref(noktalar):
    """Sol/sağ ayrımı için gövdenin ortası (x): omuzlar, yoksa burun."""
    if noktalar is None:
        return None
    g = noktalar[:, 2]
    if g[5] >= 0.3 and g[6] >= 0.3:
        return float((noktalar[5, 0] + noktalar[6, 0]) / 2)
    if g[0] >= 0.3:
        return float(noktalar[0, 0])
    return None


def eslestir(kutular, bilekler, noktalar, bilek_esik=0.2):
    """Tespit kutularını (en çok 2, cx/cy ile) sol ve sağ ele atar. bilekler: her tespitin bilek noktası (640 px).
    İskeletin bileği görünüyorsa en yakın bileğe; görünmüyorsa gövde ortasına göre: kamera aynalı DEĞİL, kişinin solu
    görüntünün sağında (x büyük). Dönüş [sol, sağ]."""
    sonuc = [None, None]
    if not kutular:
        return sonuc
    B = []
    for bilek, _, _ in EL_KOL:
        if noktalar is not None and noktalar[bilek, 2] >= bilek_esik:
            B.append(noktalar[bilek, :2].astype(np.float64))
        else:
            B.append(None)
    ref = _taraf_ref(noktalar)
    if ref is None:
        ref = AVUC_ALAN / 2

    def maliyet(i, e):
        """Tespit i'yi e eline atamanın maliyeti (piksel cinsinden)."""
        if B[e] is not None:
            return float(np.hypot(*(np.asarray(bilekler[i]) - B[e])))
        x = bilekler[i][0]
        taraf_dogru = (x >= ref) if e == 0 else (x < ref)
        return 50.0 if taraf_dogru else 400.0

    if len(kutular) == 1:
        e = int(np.argmin([maliyet(0, 0), maliyet(0, 1)]))
        sonuc[e] = kutular[0]
        return sonuc
    duz = maliyet(0, 0) + maliyet(1, 1)
    ters = maliyet(0, 1) + maliyet(1, 0)
    if duz <= ters:
        sonuc[0], sonuc[1] = kutular[0], kutular[1]
    else:
        sonuc[0], sonuc[1] = kutular[1], kutular[0]
    return sonuc


def _cakisir(a, b):
    """İki kırpma aynı eli mi gösteriyor (merkezler kenarın 0,3'ünden yakın)."""
    return np.hypot(a[0] - b[0], a[1] - b[1]) < 0.3 * max(a[2], b[2])


def el_kutulari_dedektor(tespitler, noktalar=None, kisi_kutu=None, onceki=None, takip_once=False,
                         iskelet_yedek=False):
    """Avuç tespitlerinden iki elin kırpması: [sol, sağ] (cx, cy, kenar, açı) | None — ortak.el_kutulari gibi.
    tespitler: coz() çıktısı. noktalar: iskeletin 11 noktası (640 px, güven) ya da None (sol/sağ için).
    kisi_kutu: işaretçinin kutusu (640 px; verilirse dışındaki avuçlar atılır: arkadaki başka kişiler).
    onceki: [sol, sağ] için önceki karenin el noktaları (21 x 2, 640 px) ya da None (takip). None verilirse takip yok.
    takip_once: önceki karenin noktaları varsa kırpma onlardan (MediaPipe'ın yolu), bulucu yalnız kaybolan el için;
      False ise bulucu önce, takip yalnız bulucunun kaçırdığı el için.
    iskelet_yedek: ikisi de yoksa ve o kolun dirseği görünüyorsa (güven >= ortak.EL_ESIK) iskeletten kutu
      (ortak.el_kutulari; dirseksiz yedekleri kullanılmaz: kamera yakınken yanlış yere düşüyorlardı)."""
    adaylar = []
    for t in tespitler:
        kutu = tespit_kutusu(t)
        bilek = t[2][0] * AVUC_ALAN
        if kisi_kutu is not None:
            x1, y1, x2, y2 = kisi_kutu
            pay = 0.25 * max(x2 - x1, y2 - y1)
            if not (x1 - pay <= bilek[0] <= x2 + pay and y1 - pay <= bilek[1] <= y2 + pay):
                continue
        adaylar.append((t[0], kutu, bilek))
    adaylar = sorted(adaylar, key=lambda a: -a[0])[:2]
    bulucu = eslestir([a[1] for a in adaylar], [a[2] for a in adaylar], noktalar)
    takip = [noktalardan_kutu(o) if o is not None else None for o in (onceki or (None, None))]
    sonuc = [None, None]
    sira = (takip, bulucu) if takip_once else (bulucu, takip)
    if iskelet_yedek and noktalar is not None:
        isk = ortak.el_kutulari(noktalar)
        isk = [k if k is not None and noktalar[EL_KOL[e][1], 2] >= ortak.EL_ESIK else None
               for e, k in enumerate(isk)]
        sira = sira + (isk,)
    for kaynak in sira:
        for e in range(2):
            if sonuc[e] is None and kaynak[e] is not None:
                diger = sonuc[1 - e]
                if diger is None or not _cakisir(kaynak[e], diger):     # aynı el iki kez kullanılmaz
                    sonuc[e] = kaynak[e]
    return sonuc


def el_kutulari_iskelet_takip(noktalar, onceki):
    """Avuç bulucusuz yol (iskelet + takip): önce önceki karenin el noktalarından kutu (noktalardan_kutu), el
    kaybolunca iskelet kutusu (ortak.el_kutulari, tanima.py'nin "iskelet" yoluyla aynı). onceki: [sol, sağ] el
    noktaları (21 x 2, 640 px) ya da None. Dönüş [sol, sağ] (cx, cy, kenar, açı) | None."""
    takip = [noktalardan_kutu(o) if o is not None else None for o in (onceki or (None, None))]
    isk = ortak.el_kutulari(noktalar) if noktalar is not None else (None, None)
    sonuc = [None, None]
    for kaynak in (takip, isk):
        for e in range(2):
            if sonuc[e] is None and kaynak[e] is not None:
                diger = sonuc[1 - e]
                if diger is None or not _cakisir(kaynak[e], diger):     # aynı el iki kez kullanılmaz
                    sonuc[e] = kaynak[e]
    return sonuc


def el_kutulari_iskelet_takip_avuc(tespitler, noktalar, onceki, kisi_kutu=None):
    """iskelet_takip + avuç bulucu yalnız kayıpta: önce takip (önceki karenin el noktaları), sonra avuç bulucu
    (tespitler; o karede çalıştıysa), en son iskelet kutusu (el_kutulari_iskelet_takip'teki gibi). tespitler None ya
    da boşsa sonuç el_kutulari_iskelet_takip ile aynıdır. Dönüş [sol, sağ] (cx, cy, kenar, açı) | None."""
    takip = [noktalardan_kutu(o) if o is not None else None for o in (onceki or (None, None))]
    bulucu = (el_kutulari_dedektor(tespitler, noktalar, kisi_kutu) if tespitler else [None, None])
    isk = ortak.el_kutulari(noktalar) if noktalar is not None else (None, None)
    sonuc = [None, None]
    for kaynak in (takip, bulucu, isk):
        for e in range(2):
            if sonuc[e] is None and kaynak[e] is not None:
                diger = sonuc[1 - e]
                if diger is None or not _cakisir(kaynak[e], diger):     # aynı el iki kez kullanılmaz
                    sonuc[e] = kaynak[e]
    return sonuc


def avuc_gerekli(kayip, noktalar):
    """Avuç bulucu bu karede çalışsın mı: takibi kaybolmuş (kayip[e]) bir elin bileği iskelette görünüyorsa
    (güven >= ortak.EL_ESIK). Bilek kadraj dışındaysa çalışmaz: el aşağıda / görünmüyorken C7x_2'ye boşuna iş."""
    if noktalar is None:
        return False
    return any(k and noktalar[EL_KOL[e][0], 2] >= ortak.EL_ESIK for e, k in enumerate(kayip))


def avuc_girisi_numpy(Y, UV):
    """avuc.onnx'in ön kısmının numpy karşılığı (kontrol için): 640x640 NV12 -> [1, 3, 192, 192] RGB 0..1."""
    from avuc_hazirla import olcek_matrisi
    import ortak
    A = olcek_matrisi(AVUC_ALAN, 640, AVUC)
    Au = olcek_matrisi(AVUC_ALAN // 2, 320, AVUC // 2)
    y = A @ Y.astype(np.float32) @ A.T
    u = Au @ UV[..., 0].astype(np.float32) @ Au.T
    v = Au @ UV[..., 1].astype(np.float32) @ Au.T
    uv = np.stack([u, v], -1).repeat(2, 0).repeat(2, 1)
    yuv = np.concatenate([y[..., None], uv], -1)
    rgb = np.clip(yuv @ ortak.YUV_RGB.T + ortak.YUV_RGB_EK, 0, 255) / 255.0
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)


def avuc_girisi_192(Y, UV):
    """avuc_d.onnx'in girişi (küçültme modelin dışında, A53'te; avuc_c'deki MatMul küçültmesi kartta yanlış
    hesaplanıyordu): 640'lık NV12'nin sol üstteki 512x512'si (görüntünün tamamı) -> 192x192, alan ortalaması
    (cv2.INTER_AREA). Y: [640, 640] ya da [1, 1, 640, 640] uint8; UV: [320, 320, 2] ya da [1, 320, 320, 2] uint8.
    Dönüş: y [1, 1, 192, 192], uv [1, 96, 96, 2] uint8."""
    Y = np.asarray(Y).reshape(Y.shape[-2:])
    UV = np.asarray(UV).reshape(UV.shape[-3:])
    y = cv2.resize(np.ascontiguousarray(Y[:AVUC_ALAN, :AVUC_ALAN]), (AVUC, AVUC), interpolation=cv2.INTER_AREA)
    uv = cv2.resize(np.ascontiguousarray(UV[:AVUC_ALAN // 2, :AVUC_ALAN // 2]), (AVUC // 2, AVUC // 2),
                    interpolation=cv2.INTER_AREA)
    return y[None, None], uv[None]
