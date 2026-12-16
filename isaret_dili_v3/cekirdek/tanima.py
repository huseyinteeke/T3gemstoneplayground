# tanima.py — modelleri (iskelet, el, zaman) birlikte çalıştıran tanıyıcı. PC testinde (float ONNX), PC'de TIDL
# emülasyonunda ve kartta (TIDL, C7x) aynı kod kullanılır; yalnızca "arka uç" değişir.
# Girdi her kare için iskelet modelinin girişidir (NV12, uint8): y [640,640], uv [320,320,2] (görüntü uzun kenarı
# 512, sol üste yaslı, kalan yer gri) ve ölçek. El kırpması el modelinin içindedir (C7x_1): A53 yalnızca her el
# için kırpmanın ağırlık matrislerini kurar (ortak.ElKirpmaGirdileri, PC'de ~0,2 ms).
# Kartta iskelet modeli C7x_2'de, el ve zaman modelleri C7x_1'de; ikisi aynı anda (ardışık düzen) çalışır.
# El kırpmaları (el_bulucu="avuc"): avuç bulucu (onnx/avuc.onnx) iskeletle aynı girişte, iskeletten sonra aynı
# çekirdekte (C7x_2) çalışır; çözme, sol/sağ ve takip A53'te (el_bulucu.py). "iskelet_takip" (kartta varsayılan):
# önce önceki karenin el noktalarından kutu, el kaybolunca iskelet kutusu; C7x'e iş eklemez. "iskelet": yalnız
# iskelet kutusu (ortak.el_kutulari: dirsek -> bilek yönünden). "iskelet_takip_avuc": iskelet_takip gibi, ama bir
# elin takibi kaybolmuşken bileği iskelette görünüyorsa avuç bulucu (onnx/avuc_d.onnx, girişi A53'te 192'ye
# küçültülür) o karede iskeletin ardından C7x_2'de çalışır (16 bit ~48 ms); kutu sırası takip, avuç, iskelet.
# Seyrek iskelet (iskelet_her=2): iskelet modeli iki karede bir çalışır; aradaki karede iskelet özelliği bir önceki
# karenin aynısıdır (zaman modeli yine 15 FPS görür, eller her karede gerçek; yeniden eğitim gerekmez). Avuç bulucu
# iskeletsiz karede, boş C7x_2'de, ellerle aynı anda çalışır (iskeletle art arda ~114 ms'lik kare yerine).

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import hashlib
import os
import pickle
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort

import el_bulucu as eb
import ortak
from avuc_hazirla import avuc_ham
from ortak import KELIMELER, N, P

AVUC_BEKLE = 5      # iskelet_takip_avuc: avuç bulucu avuç bulamazsa (bilek görünür ama el yok) bu kadar kare susar
AVUC_ARA = 4        # iskelet_takip_avuc: kayıp sürse de avuç bulucu en çok AVUC_ARA karede bir çalışır (FPS için)
EL_BULUCULAR = ("iskelet_takip", "iskelet_takip_avuc", "iskelet", "avuc")   # el kırpmasının yolu (Tanici, betiklerin --el-bulucu'su)
AVUC_BOYUT = {1152: 0, 20736: 1, 864: 2, 15552: 3}   # avuç modelinin çıkışları boyuta göre: skor8, kutu8, skor16, kutu16

KARTTA = platform.machine() == "aarch64"

# İskelet modelinin nokta güveni: float ONNX logit verir. Kartta (TIDL'in algılama katmanı) güven, logit'in
# sıkıştırılmış bir karşılığıdır: logit(g) ≈ EGIM * logit + KAYMA (float modelle ölçüldü, korelasyon 0,98;
# emule_et.py yeniden ölçer). Ters dönüşümle float'ın logit'ine çevrilir; eşik kararları %98-99 aynı çıkar.
KART_GUVEN_EGIM, KART_GUVEN_KAYMA = 0.01283, 0.2448


def kart_guvenini_cevir(tespitler):
    """TIDL çıktısındaki nokta güvenlerini float modelin logit'ine çevirir (kişi skoru ve konumlar değişmez)."""
    t = np.array(tespitler, dtype=np.float32).reshape(-1, 57)
    g = np.clip(t[:, 8::3], 1e-6, 1 - 1e-6)
    t[:, 8::3] = (np.log(g / (1 - g)) - KART_GUVEN_KAYMA) / KART_GUVEN_EGIM
    return t


def oturum(model, artifacts=None, cekirdek=1, debug_level=0):
    """artifacts=None: CPU'da float. Aksi halde TIDL: kartta C7x (cekirdek 1 ya da 2), PC'de emülasyon."""
    if artifacts is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    ayar = {"artifacts_folder": os.path.abspath(artifacts), "debug_level": debug_level}
    if KARTTA:
        ayar["core_number"] = cekirdek
    else:
        if not os.environ.get("TIDL_TOOLS_PATH"):
            raise SystemExit("TIDL emülasyonu için TI ortamı gerekli: source ~/ti_ortam.sh")
        ayar["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1     # CPU'da kalan tek düğüm zaman modelinin son katmanı (küçük Gemm): A53'te
                                    # bekleyen iş parçacıkları boşuna dönmesin
    s = ort.InferenceSession(model, sess_options=so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                             provider_options=[ayar, {}])
    if "TIDLExecutionProvider" not in s.get_providers():
        raise RuntimeError(f"{model}: TIDL sağlayıcısı yüklenemedi")
    return s


class Tanici:
    """Kare kare besle, sonunda (dosya) ya da her an (canlı) tahmin al.
    artifacts: None (float) ya da zaman/, poz/, el/ içeren derleme klasörü. zaman=False: zaman modeli yüklenmez,
    olasiliklar() None döner (yalnız iskelet ve el çıktıları; onbellek_doldur.py).
    Ardışık düzen: kare t'nin iskeleti C7x_2'de hesaplanırken kare t-1'in elleri (A53'te kırpma ağırlıkları,
    C7x_1'de kırpma + el modeli) işlenir; kare başına süre iki işin toplamı değil, büyük olanıdır.
    Kareler HEDEF_FPS'te (15) gelir. sureler: her kare için (iskelet ms, el ms, kare ms, elin A53 payı ms).
    kirpma: "model" (v3: kırpma el modelinin içinde, C7x_1) ya da "a53" (v2'nin kırpması: tam açıyla döndürme
    A53'te numpy, el modeli onnx/el_kirpik.onnx; yalnızca kartta iki yolun hızını karşılaştırmak için).
    yok_kayma: "işaret yok" logit'inden çıkarılır. 0: çapraz doğrulamada dengeli nokta (kaçırma ile yanlış alarm);
    büyüdükçe kelimeler daha az kaçırılır, başka hareketler daha sık kelime sanılır (docs/SONUCLAR.md'de tablo).
    el_bulucu: "avuc" (iskeletten bağımsız avuç bulucu + takip; zaman modeli bununla eğitildi), "iskelet_takip"
    (avuç bulucusuz: önce takip, el kaybolunca iskelet kutusu; el_bulucu.el_kutulari_iskelet_takip) ya da "iskelet"
    (yalnız iskelet kutusu). AUTSL testinde, kart gibi kesilmiş kadrajda, S6b ile: avuc 0,953, iskelet_takip 0,939,
    iskelet 0,904 (PC, float; deneyler/el_ust_sinir/RAPOR.md). takip (yalnız "avuc" için) True (ozellik_cikar.py'deki "avuct"):
    önce önceki karenin el noktalarından kırpma, el kaybolunca avuç bulucu, o da yoksa ve dirsek görünüyorsa iskelet
    kutusu. takip=False: yalnız avuç bulucu ("avuc")."""

    def __init__(self, onnx_klasoru="onnx", artifacts=None, onbellek=None, poz_float=False, kirpma="model",
                 zaman=True, yok_kayma=0.0, el_artifacts=None, el_bulucu="avuc", takip=True, iskelet_her=1):
        self.yok_kayma = float(yok_kayma)
        if int(iskelet_her) < 1:
            raise ValueError(f"iskelet_her en az 1 olmalı, {iskelet_her!r} verildi")
        self.iskelet_her = int(iskelet_her)     # iskelet modeli kaç karede bir (1: her karede; 2: seyrek iskelet)
        if el_bulucu not in EL_BULUCULAR:
            raise ValueError(f"el_bulucu: {', '.join(EL_BULUCULAR)} olmalı, {el_bulucu!r} verildi")
        self.el_bulucu, self.takip = el_bulucu, takip
        art = (lambda ad: None) if artifacts is None else (lambda ad: os.path.join(artifacts, ad))
        if artifacts is not None and el_artifacts:      # el modelinin başka bir derlemesi (ör. 8 bit denemesi)
            _art = art
            art = lambda ad: el_artifacts if ad == "el" else _art(ad)  # noqa: E731
        poz_art = None if poz_float else art("poz")     # poz_float: yalnız PC'de, iskelet modeli float'ta
        # PC'de emülasyon yavaştır: iskelet ve el modellerinin çıktıları girişin özetiyle saklanabilir (yalnızca PC).
        # Anahtar, derlenmiş modelin içeriğini de içerir (klasör adı değil).
        self.onbellek_yolu, self.onbellek, self.onbellek_yeni = onbellek, {}, 0
        self.kilit = threading.Lock()                   # iskelet (iş parçacığı) ve el aynı önbelleğe yazar
        if kirpma not in ("model", "a53"):
            raise ValueError(f"kirpma: model ya da a53 olmalı, {kirpma!r} verildi")
        self.kirpma_turu = kirpma
        el_ad = "el" if kirpma == "model" else "el_kirpik"
        self.tur = {"poz": "float", "el": f"float-{kirpma}", "avuc": "float"}
        # avuç bulucu: "avuc" yolunda avuc.onnx (640'lık giriş), "iskelet_takip_avuc"ta avuc_d.onnx (192'lik giriş)
        self.avuc_ad = "avuc_d" if el_bulucu == "iskelet_takip_avuc" else "avuc"
        for ad, klasor in (("poz", poz_art), ("el", art(el_ad)), ("avuc", poz_art and art(self.avuc_ad))):
            bin_ = os.path.join(klasor, "subgraph_0_tidl_net.bin") if klasor else None
            if onbellek and bin_ and os.path.exists(bin_):
                with open(bin_, "rb") as f:
                    self.tur[ad] = hashlib.md5(f.read()).hexdigest()
        if onbellek and os.path.exists(onbellek):
            with open(onbellek, "rb") as f:
                self.onbellek = pickle.load(f)
        if zaman:
            self.zaman = oturum(os.path.join(onnx_klasoru, "zaman.onnx"), art("zaman"), cekirdek=1)
            cikis = self.zaman.get_outputs()[0].shape[-1]
            if cikis != len(KELIMELER):
                raise SystemExit(f"zaman.onnx {cikis} sınıf veriyor, ortak.KELIMELER {len(KELIMELER)}: "
                                 "model bu sürümün değil")
            self.eller = "el" in [g.name for g in self.zaman.get_inputs()]
        else:               # yalnız iskelet ve el modeli (onbellek_doldur.py: önbellek zaman modelinden bağımsız)
            self.zaman, self.eller = None, True
        self.poz = oturum(os.path.join(onnx_klasoru, "poz.onnx"), poz_art, cekirdek=2)
        # avuç bulucu iskeletle aynı çekirdekte (C7x_2), hemen ardından; poz_float'ta o da float
        self.avuc = (oturum(os.path.join(onnx_klasoru, f"{self.avuc_ad}.onnx"), poz_art and art(self.avuc_ad),
                            cekirdek=2)
                     if self.el_bulucu in ("avuc", "iskelet_takip_avuc") else None)
        self.avuc_sayac = [0, 0]        # iskelet_takip_avuc: [avuç bulucunun çalıştığı kare, toplam kare]
        self.avuc_bekle = 0             # avuç bulucu bu kadar kare çalışmaz (yukarıda AVUC_ARA, AVUC_BEKLE)
        self.el = (oturum(os.path.join(onnx_klasoru, f"{el_ad}.onnx"), art(el_ad), cekirdek=1)
                   if self.eller else None)
        self.kirpma = ortak.ElKirpmaGirdileri()
        # her el için ayrı tampon: ElKirpmaGirdileri dizileri yeniden kullanır; örtüşmeli düzende (bir el C7x'te
        # çalışırken diğerinin girişi kurulurken) tek tampon iki elin girişini karıştırırdı
        self.kirpma_el = [ortak.ElKirpmaGirdileri(), ortak.ElKirpmaGirdileri()]
        self.poz_kart = poz_art is not None
        self.is_parcacigi = ThreadPoolExecutor(1)
        self.el_havuz = ThreadPoolExecutor(1)       # el modeli çağrıları (C7x_1), A53 hazırlığıyla örtüşsün diye
        self.sureler = []
        self.profil = {}                # parça parça süreler (ms): ad -> [toplam, sayı]; canli_tani --profil yazar
        self.sifirla()

    def sifirla(self):
        self.iskeletler, self.el_ozellikleri = [], []
        self.son_iskelet = None         # son karenin iskeleti (görselleştirme): (noktalar [11,3] 640'lık giriş, ölçek)
        self.son_eller = []             # ellerin son işlenen karesi: [(kutu, noktalar [21,3] kırpmada, var) | None]
        self.izleyici = ortak.IskeletIzleyici()
        self.bekleyen = None            # ardışık düzen: iskeleti hesaplanmış, elleri işlenmemiş kare
                                        # (Y, UV, noktalar640, kişi kutusu 640, avuç tespitleri)
        self.kare_no = 0                # seyrek iskelet: işlenen kare sayacı
        self.son_isk = None             # seyrek iskelet: son iskeletli karenin (özellik, noktalar640, kişi kutusu)
        self.onceki_el = [None, None]   # takip: son işlenen karenin el noktaları (640 px) ya da None

    def _calistir(self, ad, s, girdi, ozet):
        """Modeli çalıştırır; önbellek açıksa (PC) önce önbelleğe bakar. Dönüş: (çıktılar, ms)."""
        t = time.perf_counter()
        anahtar = None
        if self.onbellek_yolu:
            anahtar = hashlib.md5(ozet() + self.tur[ad].encode()).hexdigest()
            if anahtar in self.onbellek:
                return self.onbellek[anahtar], 0.0
        cikti = s.run(None, girdi)
        # el modeli: (noktalar [1,63], var [1,1]); sıra boyuta göre sabitlenir (TIDL çıkış sırasını değiştirebilir)
        if ad == "poz":
            cikti = cikti[0]
        elif ad == "avuc":              # çıkış sırası TIDL'de değişebilir: boyuta göre skor8, kutu8, skor16, kutu16
            cikti = tuple(sorted(cikti, key=lambda x: AVUC_BOYUT[x.size]))
        else:
            cikti = tuple(sorted(cikti, key=lambda x: -x.size))
        if anahtar:
            with self.kilit:
                self.onbellek[anahtar] = cikti
                self.onbellek_yeni += 1
        return cikti, (time.perf_counter() - t) * 1000

    def _poz(self, Y, UV, kayip=None, iskelet=True):
        """İskelet modeli ve (varsa) avuç bulucu, aynı çekirdekte art arda. Dönüş: (tespit, avuç çıktıları, ms, avuç ms).
        kayip: iskelet_takip_avuc'ta [sol, sağ] takibi kaybolmuş mu; avuç bulucu yalnız kaybolan elin bileği bu
        karenin iskeletinde görünüyorsa çalışır (el_bulucu.avuc_gerekli).
        iskelet=False (seyrek iskeletin aradaki karesi): iskelet modeli çalışmaz (tespit None); avuç bulucu
        gerekiyorsa son iskeletli karenin bileklerine göre burada, C7x_2 boşken çalışır. Seyrek iskelette
        iskeletli karede avuç bulucu çalışmaz (bir sonraki, iskeletsiz kareye kalır)."""
        if iskelet:
            tespit, ms = self._calistir("poz", self.poz, {"y": Y, "uv": UV}, lambda: Y.tobytes() + UV.tobytes())
        else:
            tespit, ms = None, 0.0
        if self.avuc is None:
            return tespit, None, ms, 0.0
        if self.el_bulucu == "iskelet_takip_avuc":
            self.avuc_sayac[1] += 1
            if iskelet:
                kisi = ortak.kisi_sec(kart_guvenini_cevir(tespit) if self.poz_kart else tespit)
                noktalar = ortak.ham_noktalar(kisi, 1.0)[0] if kisi is not None else None
            else:
                noktalar = self.son_isk[1] if self.son_isk is not None else None
            if self.avuc_bekle > 0:         # yakında çalıştı (AVUC_ARA) ya da avuç bulamadı (AVUC_BEKLE)
                self.avuc_bekle -= 1
                return tespit, None, ms, 0.0
            if iskelet and self.iskelet_her > 1:    # seyrek iskelet: avuç bulucu iskeletsiz karede
                return tespit, None, ms, 0.0
            if not eb.avuc_gerekli(kayip, noktalar):
                return tespit, None, ms, 0.0
            self.avuc_sayac[0] += 1
            self.avuc_bekle = AVUC_ARA - 1
            y, uv = eb.avuc_girisi_192(Y, UV)
            avuc, ms_a = self._calistir("avuc", self.avuc, {"y": y, "uv": uv},
                                        lambda: b"avuc_d" + y.tobytes() + uv.tobytes())
            return tespit, avuc, ms, ms_a
        avuc, ms_a = self._calistir("avuc", self.avuc, {"y": Y, "uv": UV},
                                    lambda: b"avuc" + Y.tobytes() + UV.tobytes())
        return tespit, avuc, ms, ms_a

    def onbellek_kaydet(self):
        """Yeni kare varsa önbelleği yazar (geçici dosya + yeniden adlandırma: aynı anda çalışan süreçler bozmaz)."""
        if self.onbellek_yolu and self.onbellek_yeni:
            gecici = f"{self.onbellek_yolu}.{os.getpid()}.tmp"
            with self.kilit, open(gecici, "wb") as f:
                pickle.dump(self.onbellek, f)
            os.replace(gecici, self.onbellek_yolu)
            self.onbellek_yeni = 0

    def _bekleyeni_bitir(self):
        """Ardışık düzende bekleyen karenin elleri: kırpma ağırlıkları (A53), kırpma + el modeli (C7x_1).
        Dönüş: (toplam ms, A53 payı ms)."""
        if self.bekleyen is None:
            return 0.0, 0.0
        t = time.perf_counter()
        pr = self._profil
        model_ms = 0.0
        Y, UV, noktalar, kisi_kutu, avuc = self.bekleyen
        self.bekleyen = None
        if self.el_bulucu == "avuc":
            kutular = eb.el_kutulari_dedektor(avuc, noktalar, kisi_kutu, *(
                (self.onceki_el, True, True) if self.takip else (None, False, False)))
        elif self.el_bulucu == "iskelet_takip":
            kutular = eb.el_kutulari_iskelet_takip(noktalar, self.onceki_el)
        elif self.el_bulucu == "iskelet_takip_avuc":
            kutular = eb.el_kutulari_iskelet_takip_avuc(avuc, noktalar, self.onceki_el, kisi_kutu)
        else:
            kutular = ortak.el_kutulari(noktalar) if noktalar is not None else (None, None)
        pr("el: kutular", t)
        # Örtüşme: bir el C7x_1'de çalışırken (ONNX çağrısı GIL'i bırakır) A53 sonraki elin girişini hazırlar.
        # Sonuçlar el sırasına göre yerleştirilir: çıktı sıralı sürümle aynı.
        oz = [None] * len(kutular)
        self.son_eller = [None] * len(kutular)
        model_ms_kutu = [0.0]

        def bitir(e, kutu, fark, gelecek):
            (n, v), ms = gelecek.result()
            model_ms_kutu[0] += ms
            t1 = time.perf_counter()
            oz[e] = ortak.el_ozelligi(n, float(np.ravel(v)[0]), fark)
            self.onceki_el[e] = (ortak.el_noktalari_giriste(kutu, np.asarray(n).reshape(21, 3))
                                 if float(np.ravel(v)[0]) >= eb.TAKIP_ESIK else None)
            self.son_eller[e] = (kutu, np.asarray(n, np.float32).reshape(21, 3), float(np.ravel(v)[0]))
            pr("el: özellik + takip", t1)

        bekleyen_el = None
        for e, kutu in enumerate(kutular):
            if kutu is None:
                oz[e] = np.zeros(ortak.EL_OZ, np.float32)
                self.onceki_el[e] = None
                continue
            if self.kirpma_turu == "a53":     # v2: tam açıyla döndürülmüş kırpma A53'te (karşılaştırma için)
                y, uv = ortak.el_kirp_a53(Y[0, 0], UV[0], kutu)
                girdi, fark = {"y": y[None, None], "uv": uv[None]}, 0.0
            else:                             # v3: A53 yalnız ağırlık matrislerini kurar, kırpma C7x_1'de
                t1 = time.perf_counter()
                m = ortak.el_kirpma(kutu)
                pr("el: el_kirpma (kutu -> parametre)", t1)
                t1 = time.perf_counter()
                girdi, fark = dict(self.kirpma_el[e](m), y=Y, uv=UV), m["fark"]
                pr("el: kırpma ağırlıkları", t1)
            if bekleyen_el is not None:       # önceki el C7x'te bu sırada çalışıyordu
                t1 = time.perf_counter()
                bitir(*bekleyen_el)
                pr("el: önceki eli bekleme", t1)
            gelecek = self.el_havuz.submit(
                self._calistir, "el", self.el, girdi,
                (lambda kutu=kutu: b"el" + Y.tobytes() + UV.tobytes() + np.array(kutu).tobytes()))
            bekleyen_el = (e, kutu, fark, gelecek)
        if bekleyen_el is not None:
            t1 = time.perf_counter()
            bitir(*bekleyen_el)
            pr("el: son eli bekleme", t1)
        model_ms = model_ms_kutu[0]
        self.el_ozellikleri.append(np.concatenate(oz))
        toplam = (time.perf_counter() - t) * 1000
        return toplam, max(0.0, toplam - model_ms)

    def _profil(self, ad, t):
        s = self.profil.setdefault(ad, [0.0, 0])
        s[0] += (time.perf_counter() - t) * 1000
        s[1] += 1

    def kare(self, Y, UV, olcek=1.0):
        """Bir işlenmiş kare: Y [1,1,640,640] ya da [640,640], UV [1,320,320,2] ya da [320,320,2] (iskelet modelinin
        girişi; el kırpmaları da buradan, model içinde). olcek: iskelet girişi pikseli / orijinal piksel."""
        t0 = time.perf_counter()
        Y = Y.reshape(1, 1, ortak.POZ, ortak.POZ)
        UV = UV.reshape(1, ortak.POZ // 2, ortak.POZ // 2, 2)
        # kayıp eller: önceki el karesinin sonucu (bu çağrıdaki el işi iskeletle aynı anda biter; bir kare gecikmeli)
        # seyrek iskelet: iskelet modeli her iskelet_her karede bir (ilk karede ve iskelet yokken her zaman)
        iskelet = self.son_isk is None or self.kare_no % self.iskelet_her == 0
        self.kare_no += 1
        is_ = self.is_parcacigi.submit(self._poz, Y, UV, [o is None for o in self.onceki_el], iskelet)
        t_el, t_el_a53 = self._bekleyeni_bitir() if self.eller else (0.0, 0.0)   # önceki kare, iskeletle aynı anda
        t1 = time.perf_counter()
        tespit, avuc_ham_cikti, t_poz, t_avuc = is_.result()
        self._profil("iskeleti bekleme (el bittikten sonra)", t1)
        t1 = time.perf_counter()
        t_poz += t_avuc
        avuc = eb.coz(*avuc_ham(avuc_ham_cikti)) if avuc_ham_cikti is not None else None
        if self.el_bulucu == "iskelet_takip_avuc" and avuc_ham_cikti is not None and not avuc:
            self.avuc_bekle = AVUC_BEKLE
        if not iskelet:                 # seyrek iskelet: bir önceki iskeletli karenin özelliği ve noktaları
            oz, noktalar640, kisi_kutu = self.son_isk
            oz = oz.copy()
        else:
            if self.poz_kart:
                tespit = kart_guvenini_cevir(tespit)
            kisi = ortak.kisi_sec(tespit)
            noktalar640 = kisi_kutu = None
            if kisi is not None:
                noktalar, kutu = ortak.ham_noktalar(kisi, olcek)
                oz = self.izleyici.adim(noktalar, kutu)
                noktalar640, kisi_kutu = ortak.ham_noktalar(kisi, 1.0)
                self.son_iskelet = (noktalar640, olcek)
            else:
                self.son_iskelet = None
                oz = self.izleyici.adim(None, None)
            self.son_isk = (oz, noktalar640, kisi_kutu)
        self._profil("iskelet sonrası (kişi seçimi, izleyici)", t1)
        if self.eller:
            self.bekleyen = (Y, UV, noktalar640, kisi_kutu, avuc)
        # sureler: iskelet (+ avuç) ms, el ms, kare ms, elin A53 payı ms, avuç ms (iskelet süresinin içinde)
        self.sureler.append((t_poz, t_el, (time.perf_counter() - t0) * 1000, t_el_a53, t_avuc))
        self.iskeletler.append(oz)
        return oz

    def olasiliklar(self, son=False):
        """Sınıfların olasılıkları [K]. Dosya için (son=False): bekleyen kare bitirilir, ortadaki N kare.
        Canlı (son=True): bitmiş karelerin son N karesi (bekleyen kare beklenmez)."""
        if not son and self.eller:
            self._bekleyeni_bitir()
        if self.zaman is None:
            return None
        T = len(self.el_ozellikleri) if self.eller else len(self.iskeletler)
        if T == 0:
            p = np.zeros(len(KELIMELER), np.float32)
            p[KELIMELER.index(ortak.ISARET_YOK)] = 1.0
            return p
        isk = np.stack(self.iskeletler[:T])
        b = max(0, T - N) if son else ortak.orta_baslangic(T)
        girdi = {"iskelet": ortak.pencere_al(isk, b)[None]}
        if self.eller:
            girdi["el"] = ortak.pencere_al(np.stack(self.el_ozellikleri[:T]), b)[None]
        cikti = self.zaman.run(None, girdi)[0][0].copy()
        cikti[KELIMELER.index(ortak.ISARET_YOK)] -= self.yok_kayma
        e = np.exp(cikti - cikti.max())
        return e / e.sum()

    def son_pencere(self):
        """Canlı kullanım: son N kare."""
        return self.olasiliklar(son=True)


def cizim_verisi(iskelet, eller):
    """Görselleştirme: bir karenin iskeleti ve elleri orijinal görüntünün pikselinde. iskelet: Tanici.son_iskelet
    (o karenin), eller: aynı karenin Tanici.son_eller'i (eller ardışık düzende bir kare geriden biter).
    Dönüş: (iskelet [[x, y, güven] * 11] | None, [el | None, el | None]); el: {"k": [cx, cy, kenar], "var", "n"}."""
    if iskelet is None:
        return None, [None, None]
    nk, olcek = iskelet
    cikti = [[round(float(x) / olcek, 1), round(float(y) / olcek, 1), round(float(g), 2)] for x, y, g in nk]
    el_cikti = [None, None]
    for i, el in enumerate((eller or [])[:2]):
        if el is None:
            continue
        kutu, n, var = el
        e = {"k": [round(kutu[0] / olcek, 1), round(kutu[1] / olcek, 1), round(kutu[2] / olcek, 1)],
             "var": round(var, 2), "n": None}
        if var >= ortak.EL_VAR_ESIK:
            e["n"] = [[round(float(x) / olcek, 1), round(float(y) / olcek, 1)]
                      for x, y in ortak.el_noktalari_giriste(kutu, n)]
        el_cikti[i] = e
    return cikti, el_cikti


def kartin_girdileri(yuv):
    """PC'de kartın girdisinin taklidi (ortak.py'deki MSC taklidi): (Y [640,640], UV [320,320,2], ölçek)."""
    Y, UV, olcek = ortak.poz_girisi(yuv)
    return Y[0, 0], UV[0], olcek


def video_tani(tanici, yol):
    tanici.sifirla()
    for yuv in ortak.yuv_akisi(yol):
        tanici.kare(*kartin_girdileri(yuv))
    return tanici.olasiliklar()
