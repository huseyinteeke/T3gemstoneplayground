# tanima.py — modelleri (iskelet, el, zaman; deneyler için CNN) birlikte çalıştıran tanıyıcı. PC testinde
# (float ONNX), PC'de TIDL emülasyonunda ve kartta (TIDL, C7x) aynı kod kullanılır; yalnızca "arka uç" değişir.
# Girdi her kare için kartın VPAC çıkışlarıdır (NV12, uint8):
#   iskelet: y [640,640], uv [320,320,2]   (tam kare, uzun kenar 640, kalan yer gri) ve ölçek
#   el:      bu girişten A53'te kırpılır: y [224,224], uv [112,112,2] (her bilek için, önkol yönünde)
#   CNN:     y [224,224], uv [112,112,2]   (yalnız görüntü deneyleri: ortadan kare kırpma)
# Kartta iskelet modeli C7x_2'de, el ve zaman modelleri C7x_1'de; ikisi aynı anda (ardışık düzen) çalışır.

import hashlib
import os
import pickle
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort

import ortak
from ortak import KELIMELER, N, P

KARTTA = platform.machine() == "aarch64"

# İskelet modelinin nokta güveni: float ONNX logit verir. Kartta (TIDL'in algılama katmanı) güven, logit'in
# sıkıştırılmış bir karşılığıdır: logit(g) ≈ EGIM * logit + KAYMA (float modelle 136 noktada ölçüldü,
# korelasyon 0,98; emule_et.py yeniden ölçer). Ters dönüşümle float'ın logit'ine çevrilir; eşik kararları
# (omuz görünüyor mu) %98-99 aynı çıkar.
KART_GUVEN_EGIM, KART_GUVEN_KAYMA = 0.01283, 0.2448


def kart_guvenini_cevir(tespitler):
    """TIDL çıktısındaki nokta güvenlerini float modelin logit'ine çevirir (kişi skoru ve konumlar değişmez)."""
    t = np.array(tespitler, dtype=np.float32).reshape(-1, 57)
    g = np.clip(t[:, 8::3], 1e-6, 1 - 1e-6)
    t[:, 8::3] = (np.log(g / (1 - g)) - KART_GUVEN_KAYMA) / KART_GUVEN_EGIM
    return t


def oturum(model, artifacts=None, cekirdek=1):
    """artifacts=None: CPU'da float. Aksi halde TIDL: kartta C7x (cekirdek 1 ya da 2), PC'de emülasyon."""
    if artifacts is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    ayar = {"artifacts_folder": os.path.abspath(artifacts), "debug_level": 0}
    if KARTTA:
        ayar["core_number"] = cekirdek
    else:
        if not os.environ.get("TIDL_TOOLS_PATH"):
            raise SystemExit("TIDL emülasyonu için TI ortamı gerekli: source ~/ti_ortam.sh")
        ayar["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(model, sess_options=so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                             provider_options=[ayar, {}])
    if "TIDLExecutionProvider" not in s.get_providers():
        raise RuntimeError(f"{model}: TIDL sağlayıcısı yüklenemedi")
    return s


class Tanici:
    """Kare kare besle, sonunda (dosya) ya da her an (canlı) tahmin al.
    artifacts: None (float) ya da zaman/, poz/, el/ (ve görüntü deneyleri için cnn/) içeren derleme klasörü.
    Kartta iskelet modeli C7x_2'de, el modeli ve zaman modeli C7x_1'de çalışır. Ardışık düzen: kare t'nin iskeleti
    C7x_2'de hesaplanırken kare t-1'in elleri (A53'te kırpma, C7x_1'de el modeli) işlenir; kare başına süre iki
    modelin toplamı değil, büyük olanıdır. Kareler HEDEF_FPS'te gelir (son model 7,5 FPS). FAZ = 2 denemesinde
    (15 FPS) zaman modeli çift ve tek kareleri ayrı ayrı görür, tahminler ortalanır; her fazın iskelet izleyicisi
    ayrıdır (eğitimde de).
    sureler: her kare için (CNN ms, iskelet ms, el ms, kare ms)."""

    def __init__(self, onnx_klasoru="onnx", artifacts=None, iskelet=True, poz_onbellek=None, poz_float=False):
        art = (lambda ad: None) if artifacts is None else (lambda ad: os.path.join(artifacts, ad))
        poz_art = None if poz_float else art("poz")     # poz_float: yalnız PC'de, iskelet modeli float'ta
        # PC'de emülasyon yavaştır: iskelet ve el modellerinin çıktıları girişin özetiyle saklanabilir (yalnızca PC).
        # Anahtar, derlenmiş modelin içeriğini de içerir (klasör adı değil).
        self.onbellek_yolu, self.onbellek, self.onbellek_yeni = poz_onbellek, {}, 0
        self.kilit = threading.Lock()                   # iskelet (iş parçacığı) ve el aynı önbelleğe yazar
        self.tur = {"poz": "float", "el": "float"}
        for ad, klasor in (("poz", poz_art), ("el", art("el"))):
            bin_ = os.path.join(klasor, "subgraph_0_tidl_net.bin") if klasor else None
            if poz_onbellek and bin_ and os.path.exists(bin_):
                with open(bin_, "rb") as f:
                    self.tur[ad] = hashlib.md5(f.read()).hexdigest()
        if poz_onbellek and os.path.exists(poz_onbellek):
            with open(poz_onbellek, "rb") as f:
                self.onbellek = pickle.load(f)
        # ZAMAN_CPU=1: zaman modeli A53'te float (ör. artifacts kartın TIDL sürümüyle derlenmemişse); küçük model, ~ms
        zaman_art = None if os.environ.get("ZAMAN_CPU") == "1" else art("zaman")
        self.zaman = oturum(os.path.join(onnx_klasoru, "zaman.onnx"), zaman_art, cekirdek=1)
        self.zaman_girisleri = [g.name for g in self.zaman.get_inputs()]
        # Hangi modellerin çalışacağını zaman modelinin girişleri belirler (son model: iskelet + el)
        self.goruntu = "cnn" in self.zaman_girisleri
        self.cnn = oturum(os.path.join(onnx_klasoru, "cnn.onnx"), art("cnn"), cekirdek=1) if self.goruntu else None
        self.iskelet = iskelet and "iskelet" in self.zaman_girisleri
        if not (self.goruntu or self.iskelet):
            raise SystemExit("zaman modeli iskelet girişli; --iskeletsiz bu modelle kullanılamaz")
        self.eller = self.iskelet and "el" in self.zaman_girisleri
        self.poz = oturum(os.path.join(onnx_klasoru, "poz.onnx"), poz_art, cekirdek=2) if self.iskelet else None
        self.el = oturum(os.path.join(onnx_klasoru, "el.onnx"), art("el"), cekirdek=1) if self.eller else None
        self.poz_kart = poz_art is not None
        self.is_parcacigi = ThreadPoolExecutor(1) if self.iskelet else None
        self.sureler = []
        self.sifirla()

    def sifirla(self):
        self.vektorler, self.iskeletler, self.el_ozellikleri = [], [], []
        self.izleyiciler = [ortak.IskeletIzleyici() for _ in range(ortak.FAZ)]
        self.bekleyen = None            # ardışık düzen: iskeleti hesaplanmış, elleri işlenmemiş kare
        self.kare_sayisi = 0

    def _calistir(self, ad, s, girdi, ozet):
        """Modeli çalıştırır; önbellek açıksa (PC) önce önbelleğe bakar. Dönüş: (çıktılar, ms)."""
        t = time.perf_counter()
        anahtar = None
        if self.onbellek_yolu:
            anahtar = hashlib.md5(ozet + self.tur[ad].encode()).hexdigest()
            if anahtar in self.onbellek:
                return self.onbellek[anahtar], 0.0
        cikti = s.run(None, girdi)
        cikti = cikti[0] if ad == "poz" else tuple(cikti)
        if anahtar:
            with self.kilit:
                self.onbellek[anahtar] = cikti
                self.onbellek_yeni += 1
        return cikti, (time.perf_counter() - t) * 1000

    def _poz(self, poz_y, poz_uv):
        return self._calistir("poz", self.poz, {"y": poz_y.reshape(1, 1, *poz_y.shape[-2:]),
                                                "uv": poz_uv.reshape(1, *poz_uv.shape[-3:])},
                              poz_y.tobytes() + poz_uv.tobytes())

    def onbellek_kaydet(self):
        """Yeni kare varsa önbelleği yazar (geçici dosya + yeniden adlandırma: aynı anda çalışan süreçler bozmaz)."""
        if self.onbellek_yolu and self.onbellek_yeni:
            gecici = f"{self.onbellek_yolu}.{os.getpid()}.tmp"
            with self.kilit, open(gecici, "wb") as f:
                pickle.dump(self.onbellek, f)
            os.replace(gecici, self.onbellek_yolu)
            self.onbellek_yeni = 0

    def _bekleyeni_bitir(self):
        """Ardışık düzende bekleyen karenin elleri: bileklerden kırpma (A53), el modeli (C7x_1). Dönüş: ms."""
        if self.bekleyen is None:
            return 0.0
        t = time.perf_counter()
        poz_y, poz_uv, noktalar = self.bekleyen
        self.bekleyen = None
        oz = []
        for kutu in (ortak.el_kutulari(noktalar) if noktalar is not None else (None, None)):
            if kutu is None:
                oz.append(np.zeros(ortak.EL_OZ, np.float32))
                continue
            y, uv = ortak.el_kirp(poz_y, poz_uv, kutu)
            (n, v), _ = self._calistir("el", self.el, {"y": y[None, None], "uv": uv[None]},
                                       b"el" + y.tobytes() + uv.tobytes())
            oz.append(ortak.el_ozelligi(n, float(np.ravel(v)[0])))
        self.el_ozellikleri.append(np.concatenate(oz))
        return (time.perf_counter() - t) * 1000

    def kare(self, y, uv, poz_y=None, poz_uv=None, poz_olcek=1.0):
        """Bir işlenmiş kare (VPAC çıkışları; görüntü modeli kullanılmıyorsa y, uv None olabilir).
        poz_y [640,640], poz_uv [320,320,2]: iskelet modelinin girişi (el kırpmaları da buradan)."""
        t0 = time.perf_counter()
        is_ = self.is_parcacigi.submit(self._poz, poz_y, poz_uv) if self.iskelet else None
        v = None
        if self.goruntu:
            v = self.cnn.run(None, {"y": y.reshape(1, 1, *y.shape[-2:]), "uv": uv.reshape(1, *uv.shape[-3:])})[0][0]
            v = v.astype(np.float32)
        t_cnn = (time.perf_counter() - t0) * 1000
        t_el = self._bekleyeni_bitir() if self.eller else 0.0       # önceki kare, iskeletle aynı anda
        oz, t_poz = np.zeros(P, np.float32), 0.0
        if self.iskelet:
            tespit, t_poz = is_.result()
            if self.poz_kart:
                tespit = kart_guvenini_cevir(tespit)
            kisi = ortak.kisi_sec(tespit)
            izleyici = self.izleyiciler[self.kare_sayisi % ortak.FAZ]
            noktalar640 = None
            if kisi is not None:
                noktalar, kutu = ortak.ham_noktalar(kisi, poz_olcek)
                oz = izleyici.adim(noktalar, kutu)
                noktalar640 = ortak.ham_noktalar(kisi, 1.0)[0]
            else:
                oz = izleyici.adim(None, None)
            if self.eller:
                self.bekleyen = (poz_y.reshape(poz_y.shape[-2:]), poz_uv.reshape(poz_uv.shape[-3:]), noktalar640)
        self.sureler.append((t_cnn, t_poz, t_el, (time.perf_counter() - t0) * 1000))
        if self.goruntu:
            self.vektorler.append(v)
        self.iskeletler.append(oz)
        self.kare_sayisi += 1
        return v, oz

    def olasiliklar(self, son=False):
        """Kelimelerin (KELIMELER) olasılıkları. Dosya için (son=False): bekleyen kare bitirilir, iki fazın orta pencereleri.
        Canlı (son=True): bitmiş karelerin en son pencereleri (bekleyen kare beklenmez)."""
        if not son and self.eller:
            self._bekleyeni_bitir()
        T = len(self.el_ozellikleri) if self.eller else len(self.iskeletler)
        if T == 0:
            return np.full(len(KELIMELER), 1.0 / len(KELIMELER))
        dizi = {"cnn": self.vektorler, "iskelet": self.iskeletler, "el": self.el_ozellikleri}
        pencereler = {ad: ortak.faz_pencereleri(np.stack(dizi[ad][:T]), son) for ad in self.zaman_girisleri}
        toplam = 0.0
        adet = len(pencereler[self.zaman_girisleri[0]])
        for i in range(adet):
            cikti = self.zaman.run(None, {ad: pencereler[ad][i][None] for ad in self.zaman_girisleri})[0][0]
            e = np.exp(cikti - cikti.max())
            toplam = toplam + e / e.sum()
        return toplam / adet

    def son_pencere(self):
        """Canlı kullanım: son 2N kare (her fazın son N karesi)."""
        return self.olasiliklar(son=True)


def kartin_girdileri(yuv, goruntu=True):
    """PC'de kartın VPAC çıkışlarının taklidi (ortak.py'deki MSC taklidi): (y, uv, poz_y, poz_uv, ölçek).
    goruntu=False: CNN kırpması hesaplanmaz (y, uv None)."""
    gh, gw = yuv[0].shape
    y = uv = None
    if goruntu:
        y, uv = ortak.nv12_olcekle(yuv, ortak.orta_kare_kutu(gw, gh), ortak.GORUNTU, ortak.GORUNTU)
    poz_y, poz_uv, olcek = ortak.poz_girisi(yuv)
    return y, uv, poz_y[0, 0], poz_uv[0], olcek


def video_kareleri(yol, goruntu=True):
    """Videonun işlenecek kareleri, kartın göreceği biçimde."""
    kareler, _ = ortak.yuv_kareleri(yol)
    for yuv in kareler:
        yield kartin_girdileri(yuv, goruntu)


def video_tani(tanici, yol):
    tanici.sifirla()
    for y, uv, py, puv, olcek in video_kareleri(yol, tanici.goruntu):
        tanici.kare(y, uv, py, puv, olcek)
    return tanici.olasiliklar()
