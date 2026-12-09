"""
Kartta çalışacak nokta çıkarma zincirinin PC sürümü (MediaPipe programı YOK).

Modeller ONNX Runtime ile çalışır; kartta aynı ONNX'ler TIDL ile C7x'te çalışacak.
Bu dosyadaki "bağlama kodu" (kutu hesaplama, kırpma, geri çevirme) kartta A53'te
çalışacak kodun aynısıdır.

Şimdilik içinde:
  B1  vucut_noktalari(kare, kutu)  : vücut noktası modeli
  B2  kisi_bul(kare)              : vücut bulucu + kutu (ROI) hesabı

Hesapların kaynağı MediaPipe'ın açık kaynak ayar dosyalarıdır
(pose_detection_cpu.pbtxt, pose_detection_to_roi.pbtxt, pose_landmark_by_roi_cpu.pbtxt).
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import os
import time

KART = Path(__file__).parent / "modeller" / "kart"

# DENEY (Hüseyin v3 tarzı model içi kırpma): kırpma açısı bu kadar derecelik adımlara yuvarlanır.
# 0 = tam açı (bugünkü), 90 = 0/90/180/270 (matris çarpımıyla C7x'te yapılabilen kırpma).
# Ortam değişkeni KART_ACI_ADIMI ile ayarlanır (paralel işlemler de görsün diye).
import os
ACI_ADIMI = float(os.environ.get("KART_ACI_ADIMI", "0"))


# Hangi model dosyaları ve hangi işlemci (ortam değişkenleriyle; varsayılan = PC'deki eski davranış):
#   KART_MODEL_DIR  model klasörü. modeller/kart (float giriş) ya da modeller/kart_u8 (uint8 giriş, kart için)
#   KART_SAGLAYICI  otomatik (GPU varsa GPU) | cpu | tidl
#   KART_TIDL_DIR   tidl ise: her model için <klasör>/<model adı>/ derleme dosyaları (artifacts).
#                   Bir modelin klasörü yoksa o model işlemcide (CPU) çalışır.
MODEL_DIR = Path(os.environ.get("KART_MODEL_DIR", str(KART)))
SAGLAYICI = os.environ.get("KART_SAGLAYICI", "otomatik")
TIDL_DIR = Path(os.environ.get("KART_TIDL_DIR", "tidl_kart"))
# Kartta 2 C7x var. 2 verilirse sağ el modeli 2. C7x'te, sol el 1.'de AYNI ANDA çalışır (iki iş parçacığı).
CEKIRDEK = int(os.environ.get("KART_CEKIRDEK", "1"))
SURELER = {}             # model adı -> [toplam ms, çağrı sayısı]  (kartta hız ölçümü için)


def _saglayicilar():
    """GPU (onnxruntime-gpu kuruluysa) yoksa işlemci. Kartta bunun yerine TIDL olacak."""
    if SAGLAYICI == "otomatik" and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            import torch  # noqa: F401  PyTorch'un getirdiği CUDA kütüphanelerini yükler
            ort.preload_dlls()
        except Exception:
            pass
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _tidl_ayar(art, cekirdek=None):
    """TIDL ayarı. Kartta sadece derleme klasörü yeter; PC'de (emülasyon, WSL) TIDL araçlarının
    yeri de gerekir: TIDL_TOOLS_PATH ortam değişkeni (TI'ın setup_env.sh'ı ayarlar)."""
    ayar = {"artifacts_folder": str(art), "debug_level": 0}
    if os.environ.get("TIDL_TOOLS_PATH"):
        ayar["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    if cekirdek:
        ayar["core_number"] = cekirdek          # hangi C7x (1 ya da 2)
    return ayar


class _Model:
    """Bir ONNX modeli. Giriş türünü kendisi anlar:
    uint8 giriş (kart_u8): kırpılmış resim hiç dokunulmadan (1,H,W,3) verilir, normalizasyon modelde;
    float giriş (kart):    A53'te normalize edilir (x * olcek + kayma) ve NCHW'ye çevrilir."""

    def __init__(self, ad, cekirdek=None):
        self.ad = ad
        yol = str(MODEL_DIR / f"{ad}.onnx")
        art = TIDL_DIR / ad
        if SAGLAYICI == "tidl" and art.is_dir():
            self.o = ort.InferenceSession(
                yol, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[_tidl_ayar(art, cekirdek), {}])
        else:
            self.o = ort.InferenceSession(yol, providers=_saglayicilar())
        g = self.o.get_inputs()[0]
        self.giris, self.uint8 = g.name, g.type == "tensor(uint8)"
        self.cikislar = [c.name for c in self.o.get_outputs()]
        SURELER.setdefault(ad, [0.0, 0])

    def get_providers(self):
        return self.o.get_providers()

    def __call__(self, resim, olcek, kayma=0.0):
        """resim: (H,W,3) uint8 RGB, modelin giriş boyutunda. Döner: {çıkış adı: dizi}."""
        if self.uint8:
            x = np.ascontiguousarray(resim[None])
        else:
            x = (resim.astype(np.float32) * olcek + kayma).transpose(2, 0, 1)[None]
        t = time.perf_counter()
        c = self.o.run(None, {self.giris: x})
        s = SURELER[self.ad]
        s[0] += (time.perf_counter() - t) * 1000
        s[1] += 1
        return dict(zip(self.cikislar, c))


def _oturum(ad, cekirdek=None):
    return _Model(ad, cekirdek)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))    # clip: çok büyük sayılarda taşma uyarısı olmasın


# --------------------------------------------------------------------------- kırpma
class Kutu:
    """Döndürülmüş kare kutu: merkez (cx, cy) piksel, kenar (piksel), açı (radyan)."""

    def __init__(self, cx, cy, kenar, aci=0.0):
        self.cx, self.cy, self.kenar, self.aci = cx, cy, kenar, aci

    def matris(self, boyut):
        """Çıktı resmi (boyut x boyut) -> büyük resim dönüşümü (2x3 afin matris)."""
        aci = self.aci
        if ACI_ADIMI:                                   # deney: açıyı adımlara yuvarla
            adim = np.deg2rad(ACI_ADIMI)
            aci = np.round(aci / adim) * adim
        c, s = np.cos(aci), np.sin(aci)
        R = np.array([[c, -s], [s, c]]) * (self.kenar / boyut)
        t = np.array([self.cx, self.cy]) - R @ np.array([boyut / 2, boyut / 2])
        return np.hstack([R, t[:, None]])

    def kes(self, resim, boyut):
        """Kutunun içini kesip döndürür, boyut x boyut resim olarak verir."""
        M = self.matris(boyut)
        return cv2.warpAffine(resim, M, (boyut, boyut),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def geri_cevir(self, xy, boyut):
        """Kesilmiş resimdeki piksel noktaları (N,2) -> büyük resimdeki piksel."""
        M = self.matris(boyut)
        return xy @ M[:, :2].T + M[:, 2]

    def koseler(self):
        return self.geri_cevir(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), 1)


# ------------------------------------------------------------------ B2: vücut bulucu
def _capalar():
    """2254 aday kutunun merkezleri. (MediaPipe SSD ayarı: 5 katman, adımlar
    8,16,32,32,32; her konumda 2 çapa; sabit boyut.) 28*28*2 + 14*14*2 + 3*7*7*2 = 2254"""
    adimlar = [8, 16, 32, 32, 32]
    merkezler, i = [], 0
    while i < len(adimlar):
        n = 0
        j = i
        while j < len(adimlar) and adimlar[j] == adimlar[i]:   # aynı adımlı katmanlar birleşir
            n += 2
            j += 1
        f = int(np.ceil(224 / adimlar[i]))
        for y in range(f):
            for x in range(f):
                for _ in range(n):
                    merkezler.append(((x + 0.5) / f, (y + 0.5) / f))
        i = j
    return np.array(merkezler, np.float32)


class VucutBulucu:
    def __init__(self):
        self.o = _oturum("pose_detector")
        self.capa = _capalar()
        assert len(self.capa) == 2254

    def __call__(self, rgb, esik=0.5):
        """Kare resim (RGB) -> en iyi kişinin 4 anahtar noktası (piksel) ve puanı, ya da None.
        Anahtar noktalar: 0 kalça ortası, 1 tüm vücut çemberi noktası,
                          2 omuz ortası, 3 üst gövde çemberi noktası"""
        H, W = rgb.shape[:2]
        assert H == W, "kare resim bekleniyor (önce ortadan kare kırp)"
        c = self.o(cv2.resize(rgb, (224, 224)), 1 / 127.5, -1.0)          # bulucu -1..1 ister
        reg, puan = (c[k] for k in self.o.cikislar)
        puan = sigmoid(np.clip(puan[0, :, 0], -100, 100))
        reg = reg[0]
        aday = np.where(puan >= esik)[0]
        if len(aday) == 0:
            return None
        # kutular (0..1): merkez = çapa + kayma
        kutu = np.stack([reg[aday, 0] / 224 + self.capa[aday, 0],
                         reg[aday, 1] / 224 + self.capa[aday, 1],
                         reg[aday, 2] / 224, reg[aday, 3] / 224], 1)
        nok = reg[aday, 4:12].reshape(-1, 4, 2) / 224 + self.capa[aday, None, :]
        # en iyi aday + onunla çakışanların puan ağırlıklı ortalaması (ağırlıklı NMS)
        en = int(np.argmax(puan[aday]))
        ort_ = _ortusme(kutu[en], kutu) > 0.3
        w = puan[aday][ort_][:, None, None]
        nokta = (nok[ort_] * w).sum(0) / w.sum()
        return nokta * W, float(puan[aday][en])


def _ortusme(a, b):
    """a (4,) ile b (N,4) kutuları (merkez, en, boy) arasındaki IoU."""
    a1, a2 = a[:2] - a[2:] / 2, a[:2] + a[2:] / 2
    b1, b2 = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    ic = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(1)
    return ic / (a[2:].prod() + b[:, 2:].prod(1) - ic + 1e-9)


def noktalardan_kutu(merkez, uc, olcek=1.25):
    """İki noktadan döndürülmüş kutu (MediaPipe'ın yöntemi):
    merkez = 1. nokta, kenar = 2 x iki nokta arası uzaklık x olcek,
    açı = iki nokta arasındaki çizgi dik (90 derece) olacak şekilde."""
    dx, dy = uc[0] - merkez[0], uc[1] - merkez[1]
    aci = np.pi / 2 - np.arctan2(-dy, dx)
    aci = (aci + np.pi) % (2 * np.pi) - np.pi
    return Kutu(merkez[0], merkez[1], 2 * np.hypot(dx, dy) * olcek, aci)


# ---------------------------------------------------------------- B1: vücut noktaları
class VucutNoktalari:
    def __init__(self):
        self.o = _oturum("pose_landmarks_detector")

    def __call__(self, rgb, kutu):
        """Kutunun içinden 39 nokta. Döner: xy (39,2) büyük resimde piksel,
        gorunurluk (39,), kisi_puani."""
        c = self.o(kutu.kes(rgb, 256), 1 / 255)                       # 0..1 ister
        n = c["Identity"].reshape(39, 5)
        xy = kutu.geri_cevir(n[:, :2], 256)
        return xy, sigmoid(n[:, 3]), float(c["Identity_1"].ravel()[0])


# --------------------------------------------------------------------- B3: el zinciri
# Ayarlar Holistic'in el noktalarıyla karşılaştırılarak ölçüldü (b3 keşfi, 309 el):
#   kaba kutu 2.7 kat + 0.1 yukarı kayma, düzeltici girdisi 0..1, hedef açı -90 derece,
#   düzeltilmiş kutu ölçeği 1.0  ->  Holistic'e ortanca 0.7 px, ortalama 2.4 px
EL_TARAF = {"sol": (15, 19, 17), "sag": (16, 20, 18)}   # bilek, işaret, serçe (pose numaraları)


def kaba_el_kutusu(vucut_xy, taraf, olcek=2.7, kayma=-0.1):
    """Vücut noktalarından (bilek, işaret, serçe) elin kaba kutusu."""
    w, i, p = (vucut_xy[j] for j in EL_TARAF[taraf])
    orta = (2 * i + p) / 3                         # parmak köklerinin ortası (yaklaşık)
    dx, dy = orta - w
    aci = np.pi / 2 - np.arctan2(-dy, dx)          # bilek -> parmaklar yukarı baksın
    aci = (aci + np.pi) % (2 * np.pi) - np.pi
    kenar = 2 * np.hypot(dx, dy)
    cx, cy = (w + orta) / 2
    # kutunun kendi "yukarı" yönünde kaydır, sonra büyüt
    cx, cy = cx - kenar * kayma * np.sin(aci), cy + kenar * kayma * np.cos(aci)
    return Kutu(cx, cy, kenar * olcek, aci)


class ElZinciri:
    def __init__(self, cekirdek=None):
        self.duzeltici = _oturum("hand_roi_refinement", cekirdek)
        self.el = _oturum("hand_landmarks_detector", cekirdek)

    def duzelt(self, rgb, kutu):
        """Kaba kutuyu düzeltici modelle iyileştirir."""
        c = self.duzeltici(kutu.kes(rgb, 256), 1 / 255)
        p = c[self.duzeltici.cikislar[0]].reshape(2, 2)
        p = kutu.geri_cevir(p, 256)                 # 2 nokta: el merkezi ve yön noktası
        dx, dy = p[1] - p[0]
        aci = -np.pi / 2 - np.arctan2(-dy, dx)
        aci = (aci + np.pi) % (2 * np.pi) - np.pi
        return Kutu(p[0][0], p[0][1], 2 * np.hypot(dx, dy), aci)

    def noktalar(self, rgb, kutu):
        """Kutudan 21 el noktası. Döner: xyz (21,3) [x,y piksel; z piksel ölçeğinde], puan 0..1"""
        c = self.el(kutu.kes(rgb, 224), 1 / 255)
        o = [c[k] for k in self.el.cikislar]
        n = o[0].reshape(21, 3)
        xy = kutu.geri_cevir(n[:, :2], 224)
        # MediaPipe el z'sini ayrıca 0.4'e bölüyor (normalize_z: 0.4); ölçüldü: Holistic z = 2.5 x bizim
        z = n[:, 2] * kutu.kenar / 224 / 0.4
        return np.column_stack([xy, z]), float(o[1].ravel()[0])

    def __call__(self, rgb, vucut_xy, taraf):
        kutu = self.duzelt(rgb, kaba_el_kutusu(vucut_xy, taraf))
        xyz, puan = self.noktalar(rgb, kutu)
        return xyz, puan, kutu


# ------------------------------------------------------------------- yumuşatma
class OneEuro:
    """One Euro filtresi (MediaPipe'ın nokta yumuşatma yöntemi).
    Nokta yavaş hareket ediyorsa titreme gürültüdür -> güçlü yumuşat;
    hızlı hareket ediyorsa gerçek harekettir -> az yumuşat (gecikme olmasın).
      min_cutoff: durgunken ne kadar yumuşatılsın (küçük = daha yumuşak)
      beta:       hız arttıkça yumuşatma ne kadar çabuk azalsın
    Hız, nesnenin boyuna (olcek, piksel) bölünerek ölçülür: uzaktaki küçük el ile
    yakındaki büyük el aynı davranır."""

    def __init__(self, min_cutoff=0.05, beta=80.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.sifirla()

    def sifirla(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alfa(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t, olcek):
        x = np.asarray(x, np.float64)
        if self.x is None or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt / max(olcek, 1e-6)            # hız: saniyede kaç "nesne boyu"
        a = self._alfa(self.d_cutoff, dt)
        self.dx = a * dx + (1 - a) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alfa(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


# ------------------------------------------------------------- B4: tüm zincir + takip
class KartZinciri:
    """Bir video ya da kamera akışı için tam zincir.

    Her karede: (gerekirse bulucu) -> vücut noktaları -> sol/sağ el zinciri.
    TAKİP: vücut modelinin 33. ve 34. yardımcı noktaları, bir sonraki karede
    kişinin kutusunu verir (MediaPipe'ın yöntemi). Bulucu sadece ilk karede ya da
    kişi kaybolunca (kişi puanı < 0.5) çalışır.

    Çıktı biçimi noktalari_cikar.py ile AYNI (x, y 0..1; bulunamayan NaN):
      vucut (33,4) x,y,z,görünürlük   sol (21,3)   sag (21,3)
    """

    def __init__(self, el_esigi=0.1, takip=True, yumusat=False, bilek_esigi=0.0):
        self.bulucu, self.vucut, self.el = VucutBulucu(), VucutNoktalari(), ElZinciri()
        # İki çekirdek: sağ el için ayrı bir el zinciri 2. C7x'te; iki el aynı anda (iş parçacığı)
        self.el2, self.havuz = None, None
        if CEKIRDEK >= 2 and SAGLAYICI == "tidl":
            from concurrent.futures import ThreadPoolExecutor
            self.el2, self.havuz = ElZinciri(cekirdek=2), ThreadPoolExecutor(2)
        self.el_esigi, self.takip, self.yumusat = el_esigi, takip, yumusat
        # Bileğin görünürlüğü bunun altındaysa (el kadraj dışı, vücut modeli tahmin ediyor)
        # el modeli hiç çalışmaz: yüzü el sanmayı önler, kartta zaman kazandırır.
        # Val'de bedeli yok (bilek_esik_dene.py: 0.3'te atılan el %0, val aynı).
        # AMA canlıda 0.3 elleri çoğu yerde kaybettirdi -> varsayılan 0 (kapalı), canlı ölçüm bekleniyor.
        self.bilek_esigi = bilek_esigi
        # KAPALI (varsayılan): val'de doğruluğu düşürdü (%99,2 -> %98,2). Model ham noktalarla çalışır;
        # canlıda yumuşatma sadece ekrandaki çizime uygulanır (canli.py).
        # Ayarlar MediaPipe'ın varsayılanları: görünen noktalar 0.05/80, takip noktaları 0.01/10
        self.f_vucut = OneEuro(0.05, 80.0)
        self.f_takip = OneEuro(0.01, 10.0)
        self.f_el = {"sol": OneEuro(0.05, 80.0), "sag": OneEuro(0.05, 80.0)}
        self.sayac = {"kare": 0, "bulucu": 0}
        self.sifirla()

    def sifirla(self):
        """Yeni video başlarken çağır."""
        self.kutu = None
        self.t = 0.0
        self._filtreleri_sifirla()
        # Son karenin el ayrıntıları (canlı demoda ekrana yazmak için):
        # taraf -> (bileğin görünürlüğü 0..1, el modelinin puanı 0..1, bileğin yeri piksel)
        self.son_el = {}

    def _filtreleri_sifirla(self):
        for f in (self.f_vucut, self.f_takip, *self.f_el.values()):
            f.sifirla()

    def __call__(self, rgb, t=None):
        """t: karenin zamanı (saniye). Verilmezse 30 FPS varsayılır."""
        self.t = self.t + 1 / 30 if t is None else t
        H, W = rgb.shape[:2]
        self.sayac["kare"] += 1
        self.son_el = {}
        self.son_kutu = {}        # inceleme için: el kırpma kutularının köşeleri (piksel) ve vücut kutusu
        bos = (np.full((33, 4), np.nan, np.float32),
               np.full((21, 3), np.nan, np.float32), np.full((21, 3), np.nan, np.float32))

        if self.kutu is None or not self.takip:
            self.sayac["bulucu"] += 1
            b = self.bulucu(rgb)
            if b is None:
                self.kutu = None
                self._filtreleri_sifirla()
                return bos
            self.kutu = noktalardan_kutu(b[0][0], b[0][1])

        xy, gorunur, kisi = self.vucut(rgb, self.kutu)
        if kisi < 0.5:                       # kişi kayboldu: sonraki karede bulucu çalışsın
            self.kutu = None
            self._filtreleri_sifirla()
            return bos
        if self.yumusat:
            olcek = self.kutu.kenar
            xy = xy.copy()
            xy[:33] = self.f_vucut(xy[:33], self.t, olcek)
            xy[33:35] = self.f_takip(xy[33:35], self.t, olcek)
        self.son_kutu["vucut"] = self.kutu.koseler()
        self.kutu = noktalardan_kutu(xy[33], xy[34])   # takip: sonraki karenin kutusu

        vucut = np.column_stack([xy[:33, 0] / W, xy[:33, 1] / H,
                                 np.zeros(33), gorunur[:33]]).astype(np.float32)
        eller = []
        self.son_el = {}

        def el_calistir(taraf):
            zincir = self.el2 if (taraf == "sag" and self.el2 is not None) else self.el
            return zincir(rgb, xy, taraf)
        calisacak = [t for t in ("sol", "sag") if gorunur[EL_TARAF[t][0]] >= self.bilek_esigi]
        if self.havuz is not None and len(calisacak) == 2:
            sonuc = dict(zip(calisacak, self.havuz.map(el_calistir, calisacak)))
        else:
            sonuc = {t: el_calistir(t) for t in calisacak}
        for taraf in ("sol", "sag"):
            b = EL_TARAF[taraf][0]
            if gorunur[b] < self.bilek_esigi:
                self.f_el[taraf].sifirla()
                self.son_el[taraf] = (float(gorunur[b]), 0.0, xy[b])
                eller.append(np.full((21, 3), np.nan, np.float32))
                continue
            xyz, puan, _el = sonuc[taraf]
            self.son_kutu[taraf] = _el.koseler()
            self.son_el[taraf] = (float(gorunur[b]), puan, xy[b])
            if puan < self.el_esigi:
                self.f_el[taraf].sifirla()
                eller.append(np.full((21, 3), np.nan, np.float32))
            else:
                if self.yumusat:
                    xyz = self.f_el[taraf](xyz, self.t, _el.kenar)
                eller.append((xyz / [W, H, W]).astype(np.float32))
        return vucut, eller[0], eller[1]
