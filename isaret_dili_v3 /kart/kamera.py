# kamera.py — canlı tanıma için görüntü kaynakları. Her kaynak kendi iş parçacığında kare üretir;
# son() en yeni kareyi (sayaç, (Y, U, V), RGB) olarak verir. Y, U, V: uint8 düzlemler (I420), RGB: ekran için.
#
#   Imx500Kamera  Raspberry Pi AI Camera (IMX500), CSI0. Ham RAW10 kare CPU'da küçültülüp renklendirilir
#                 (gemstone-o1-imx500/araclar/yayin.py ile aynı yol: 4 kat küçültme -> 1008x752, ~10 FPS).
#                 Sensörün kendi yapay zekâ işlemcisi KULLANILMAZ: kamera yalnızca görüntü kaynağıdır.
#   DosyaKaynak   Video dosyasını gerçek zamanlı hızında oynatır (kamera olmadan denemek için).

import fcntl
import mmap
import os
import select
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def i420_duzlemler(i420, w, h):
    """cv2'nin I420 çıktısından (Y, U, V) düzlemleri."""
    d = i420.reshape(-1)
    y = d[:w * h].reshape(h, w)
    u = d[w * h:w * h * 5 // 4].reshape(h // 2, w // 2)
    v = d[w * h * 5 // 4:w * h * 3 // 2].reshape(h // 2, w // 2)
    return y, u, v


class _Kaynak:
    def __init__(self):
        self._kilit = threading.Lock()
        self._son = (0, None, None)
        self._dur = threading.Event()
        self.hata = None

    def _yayinla(self, rgb):
        h, w = rgb.shape[:2]
        yuv = i420_duzlemler(cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420), w, h)
        with self._kilit:
            self._son = (self._son[0] + 1, yuv, rgb)

    def son(self):
        """(sayaç, (Y, U, V) düzlemleri, RGB ya da None). RGB None ise gerektiğinde rgb_cevir(yuv) ile üretilir."""
        if self.hata:
            raise RuntimeError(self.hata)
        with self._kilit:
            return self._son

    def rgb_cevir(self, yuv):
        """Y, U, V düzlemlerinden RGB (yalnız ekran için; tanıma Y/UV ile çalışır)."""
        y, u, v = yuv
        h, w = y.shape
        i420 = np.concatenate([y.reshape(-1), np.ascontiguousarray(u).reshape(-1), np.ascontiguousarray(v).reshape(-1)])
        return cv2.cvtColor(i420.reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_I420)

    def _baslat(self, hedef):
        def sar():
            try:
                hedef()
            except Exception as e:  # noqa: BLE001  ana döngü son() çağrısında görür
                self.hata = f"{type(self).__name__}: {e}"
        self._is = threading.Thread(target=sar, daemon=True)
        self._is.start()

    def kapat(self):
        self._dur.set()
        self._is.join(5)


class DosyaKaynak(_Kaynak):
    """Video dosyası, dosyanın kendi FPS'inde (gerçek zamanlı). dongu=True: bitince baştan."""

    def __init__(self, yol, dongu=True):
        super().__init__()
        self.kap = cv2.VideoCapture(str(yol))
        if not self.kap.isOpened():
            raise SystemExit(f"{yol}: açılamadı")
        self.fps = self.kap.get(cv2.CAP_PROP_FPS) or 30.0
        self.dongu = dongu
        self.bitti = False
        self.ad = f"dosya ({os.path.basename(str(yol))}, {self.fps:.0f} FPS)"
        self._baslat(self._calis)

    def _calis(self):
        aralik, sonraki = 1.0 / self.fps, time.perf_counter()
        while not self._dur.is_set():
            ok, bgr = self.kap.read()
            if not ok:
                if not self.dongu:
                    self.bitti = True
                    return
                self.kap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            h, w = bgr.shape[:2]
            bgr = bgr[:h // 2 * 2, :w // 2 * 2]
            self._yayinla(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            sonraki += aralik
            time.sleep(max(0.0, sonraki - time.perf_counter()))


# ---------------------------------------------------------------------------------------------
# IMX500: V4L2 ioctl'leriyle ham RAW10 yakalama (v4l-utils / GStreamer gerekmez), yayin.py'den
# ---------------------------------------------------------------------------------------------

W, H, SIYAH = 4056, 3040, 64
POZLAMA, KAZANC = 0x00980911, 0x009e0903   # sensör V4L2 kontrolleri
POZ_MAX, KOD_MAX = 4135, 978               # analog kazanç = 1024 / (1024 - kod)


def _io(d, n, s):
    return (d << 30) | (s << 16) | (ord('V') << 8) | n


def _bul(ad):
    for d in os.listdir('/sys/class/video4linux'):
        with open(f'/sys/class/video4linux/{d}/name') as f:
            if ad in f.read():
                return os.open('/dev/' + d, os.O_RDWR)
    raise SystemExit(f'HATA: "{ad}" bulunamadı. Kamera tanınmamış: '
                     "sudo dmesg | grep -iE 'imx500|rp2040' çıktısına bak (kart kapalıyken kabloyu kontrol et)")


def _tampon(i=0):
    b = bytearray(88)
    struct.pack_into('<II', b, 0, i, 1)
    struct.pack_into('<I', b, 60, 1)
    return b


def _lut(kazanc, beyaz):
    x = np.clip((np.arange(1024) - SIYAH) * kazanc / beyaz, 0, 1)
    return (x ** (1 / 2.2) * 255).astype(np.uint8)


class Imx500Kamera(_Kaynak):
    """en_fazla_fps: renk işleme CPU'yu yorar; tanıma 7,5 FPS kullandığından fazlası boşa gider."""

    def __init__(self, olcek=4, en_fazla_fps=8.0):
        self.min_aralik = 1.0 / en_fazla_fps
        super().__init__()
        self.sensor = _bul('imx500')
        kopru, self.alici = _bul('csi-bridge'), _bul('ticsi2rx context 0')
        f = bytearray(88)
        struct.pack_into('<II', f, 0, 1, 0)
        fcntl.ioctl(self.sensor, _io(3, 4, 88), f)
        fcntl.ioctl(kopru, _io(3, 5, 88), bytearray(f))
        fcntl.ioctl(_bul('.ticsi2rx\n'), _io(3, 5, 88), bytearray(f))
        fm = bytearray(208)
        struct.pack_into('<I', fm, 0, 1)
        struct.pack_into('<4I', fm, 8, W, H, int.from_bytes(b'RG10', 'little'), 1)
        fcntl.ioctl(self.alici, _io(3, 5, 208), fm)
        gw, gh, _, _, bpl, _ = struct.unpack_from('<6I', fm, 8)
        if (gw, gh) != (W, H):
            raise SystemExit(f'HATA: alıcı {gw}x{gh} verdi, beklenen {W}x{H}')
        rq = bytearray(struct.pack('<5I', 4, 1, 1, 0, 0))
        fcntl.ioctl(self.alici, _io(3, 8, 20), rq)
        self.kareler = []
        for i in range(struct.unpack_from('<I', rq)[0]):
            b = _tampon(i)
            fcntl.ioctl(self.alici, _io(3, 9, 88), b)
            m = mmap.mmap(self.alici, struct.unpack_from('<I', b, 72)[0], offset=struct.unpack_from('<I', b, 64)[0])
            self.kareler.append(np.frombuffer(m, np.uint16, count=H * bpl // 2).reshape(H, bpl // 2))
            fcntl.ioctl(self.alici, _io(3, 15, 88), b)

        s = olcek
        self.OW, self.OH = (W // s) & ~15, (H // s) & ~15
        self.x0, self.y0 = ((W // s - self.OW) // 2) * s, ((H // s - self.OH) // 2) * s
        self.s = s
        self.ad = f"IMX500 ({self.OW}x{self.OH}, CPU'da renk işleme)"
        self.olculen_fps = 0.0
        self._baslat(self._calis)

    def _ayarla(self, cid, deger):
        fcntl.ioctl(self.sensor, _io(3, 28, 8), bytearray(struct.pack('<Ii', cid, int(deger))))

    def _calis(self):
        OW, OH, s, x0, y0 = self.OW, self.OH, self.s, self.x0, self.y0
        N = 4      # DMA belleği önbelleksiz: iş 4 şeride bölünür
        havuz = ThreadPoolExecutor(N)
        serit = [slice(k * OH // N, (k + 1) * OH // N) for k in range(N)]
        ust, alt = (np.empty((OH, W), np.uint16) for _ in range(2))
        sutun, sutun1 = slice(x0, x0 + OW * s, s), slice(x0 + 1, x0 + 1 + OW * s, s)
        wb, beyaz = np.ones(3), 959.0
        tablolar = [_lut(1, beyaz)] * 3
        poz, kod = 1600, 0
        self._ayarla(POZLAMA, poz)
        self._ayarla(KAZANC, kod)

        def kopyala(ham, d):
            ust[d] = ham[y0:y0 + OH * s:s][d, :W]
            alt[d] = ham[y0 + 1:y0 + 1 + OH * s:s][d, :W]

        tur = struct.pack('<i', 1)
        fcntl.ioctl(self.alici, _io(1, 18, 4), tur)
        n, bas, son = 0, time.time(), 0.0
        try:
            while not self._dur.is_set():
                bekle = son + self.min_aralik - time.time()
                if bekle > 0:
                    time.sleep(bekle)
                son = time.time()
                if not select.select([self.alici], [], [], 10)[0]:
                    raise RuntimeError('kameradan kare gelmiyor')
                b = _tampon()
                fcntl.ioctl(self.alici, _io(3, 17, 88), b)
                i = struct.unpack_from('<I', b)[0]
                while select.select([self.alici], [], [], 0)[0]:     # eskiyi at, en yeniyi işle
                    fcntl.ioctl(self.alici, _io(3, 15, 88), _tampon(i))
                    b = _tampon()
                    fcntl.ioctl(self.alici, _io(3, 17, 88), b)
                    i = struct.unpack_from('<I', b)[0]
                ham = self.kareler[i]
                list(havuz.map(lambda d: kopyala(ham, d), serit))
                fcntl.ioctl(self.alici, _io(3, 15, 88), _tampon(i))
                if n % 5 == 0:   # otomatik pozlama + gri dünya beyaz dengesi
                    ornek = [k[::8, ::8] & 1023 for k in (ust[:, sutun], ust[:, sutun1], alt[:, sutun1])]
                    ort = np.array([max(o.mean() - SIYAH, 1) for o in ornek])
                    wb = 0.7 * wb + 0.3 * np.clip(ort[1] / ort, 0.5, 4)
                    ust98 = max(np.percentile(ornek[1], 98) - SIYAH, 1)
                    toplam = poz * 1024 / (1024 - kod) * float(np.clip(700 / ust98, 0.7, 1.4))
                    poz = int(np.clip(toplam, 8, POZ_MAX))
                    kod = int(np.clip(1024 - 1024 * poz / max(toplam, poz), 0, KOD_MAX))
                    self._ayarla(POZLAMA, poz)
                    self._ayarla(KAZANC, kod)
                    beyaz = 0.7 * beyaz + 0.3 * max(ust98, 100)
                    tablolar = [_lut(wb[c], beyaz) for c in range(3)]
                rgb = np.empty((OH, OW, 3), np.uint8)

                def renklendir(d, rgb=rgb, t=tablolar):
                    kanallar = (ust[d, sutun], ust[d, sutun1], alt[d, sutun1])
                    rgb[d] = cv2.merge([tb.take(k & 1023) for tb, k in zip(t, kanallar)])
                list(havuz.map(renklendir, serit))
                self._yayinla(rgb)
                n += 1
                self.olculen_fps = n / max(time.time() - bas, 1e-6)
        finally:
            fcntl.ioctl(self.alici, _io(1, 19, 4), tur)
            havuz.shutdown(wait=False)


# ---------------------------------------------------------------------------------------------
# IMX500, tam donanım hattı: ISP (VPAC VISS) + 2A (otomatik pozlama ve beyaz dengesi) + MSC ölçekleyici
# ---------------------------------------------------------------------------------------------

class GriDunya:
    """Yazılımda beyaz dengesi: IMX500 için DCC ayarı olmadığından ISP'nin AWB'si yeşilde kalıyor.
    Kanal ortalamalarını eşitleyen kazançlar, yavaşça güncellenir (titreme olmasın)."""

    def __init__(self, her=3):
        self.kazanc = np.ones(3, np.float32)
        self.her, self.n = her, 0
        self.lut = None

    def __call__(self, rgb):
        if self.n % self.her == 0:
            ornek = rgb[::8, ::8].reshape(-1, 3).astype(np.float32)
            parlak = ornek.max(1)
            ornek = ornek[(parlak > 20) & (parlak < 235)]        # karanlık ve patlamış pikseller sayılmaz
            if len(ornek) > 100:
                ort = np.maximum(ornek.mean(0), 1.0)
                # en güçlü kanala göre: hiçbir kanal kısılmaz (kazanç >= 1). Kısılırsa doymuş (patlamış) alanlar,
                # ör. pencere, mor/mavi olur; böylece beyaz kalır.
                hedef = np.clip(ort.max() / ort, 1.0, 4.0)
                self.kazanc = 0.8 * self.kazanc + 0.2 * hedef
            x = np.arange(256, dtype=np.float32)
            self.lut = np.stack([np.clip(x * k, 0, 255) for k in self.kazanc], 1).astype(np.uint8)[None]
        self.n += 1
        return cv2.LUT(rgb, self.lut)


class GriDunyaUV:
    """Beyaz dengesi doğrudan renk (U, V) düzlemlerinde: gri dünya varsayımıyla orta parlaklıktaki piksellerin
    ortalama U ve V'si 128'e (renksiz) kaydırılır. RGB'ye çevirmeden yapılır: modelin girişi ISP'nin NV12'sinden
    A53'te dönüşüm olmadan gelir (yalnız iki küçük düzleme bir toplama)."""

    def __init__(self, her=5, en_fazla=40):
        self.kayma = np.zeros(2, np.float32)
        self.her, self.n, self.en_fazla = her, 0, en_fazla

    def __call__(self, y, u, v):
        if self.n % self.her == 0:
            yk = y[::4, ::4]
            uk, vk = u[::2, ::2].astype(np.float32), v[::2, ::2].astype(np.float32)
            m = (yk[:uk.shape[0], :uk.shape[1]] > 40) & (yk[:uk.shape[0], :uk.shape[1]] < 220)
            if m.sum() > 100:
                hedef = np.clip(128 - np.array([uk[m].mean(), vk[m].mean()]), -self.en_fazla, self.en_fazla)
                self.kayma = 0.8 * self.kayma + 0.2 * hedef
        self.n += 1
        du, dv = (int(round(k)) for k in self.kayma)
        if du:
            u = np.clip(u.astype(np.int16) + du, 0, 255).astype(np.uint8)
        if dv:
            v = np.clip(v.astype(np.int16) + dv, 0, 255).astype(np.uint8)
        return u, v


def ccm_bul(veri):
    """DCC (VISS) dosyasındaki renk matrislerinin (CCM, her renk sıcaklığı için bir tane) bayt konumları.
    Biçim: 3 satır x (3 katsayı + 1 boş) int16, ardından 3 int16 ofset; katsayılar 256 = 1,0 ve her satırın
    toplamı 256'dır."""
    a = np.frombuffer(veri[: len(veri) // 2 * 2], np.int16).astype(np.int64)
    konumlar = []
    for i in range(len(a) - 15):
        m = a[[i, i + 1, i + 2, i + 4, i + 5, i + 6, i + 8, i + 9, i + 10]].reshape(3, 3)
        if (np.abs(m.sum(1) - 256) <= 3).all() and (np.diag(m) > 256).all() and (m < 0).sum() >= 3:
            konumlar.append(2 * i)
    return konumlar


def birim_ccm_dcc(kaynak, hedef):
    """IMX219'un DCC'sindeki renk matrislerini birim matrisle değiştirip kopyalar. IMX219 matrisi IMX500'de maviden
    çok fazla yeşil çıkarıyor: koyu ve orta tonlarda mavi 0'a kesiliyor (görüntü sarı-yeşil, beyaz dengesiyle de
    düzelmiyor). Birim matrisle renkler biraz soluk ama kesilme yok; beyaz dengesi yazılımda (GriDunya)."""
    veri = bytearray(open(kaynak, "rb").read())
    konumlar = ccm_bul(veri)
    if not konumlar:
        raise RuntimeError(f"{kaynak}: renk matrisi bulunamadı")
    birim = np.array([256, 0, 0, 0, 0, 256, 0, 0, 0, 0, 256, 0, 0, 0, 0], np.int16).tobytes()
    for k in konumlar:
        veri[k:k + len(birim)] = birim
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    gecici = hedef + ".part"
    with open(gecici, "wb") as f:
        f.write(veri)
    os.chmod(gecici, 0o644)
    os.replace(gecici, hedef)
    return len(konumlar)


class Imx500IspKamera(_Kaynak):
    """IMX500 (2024x1520, 30 FPS modu) -> tiovxisp -> tiovxmultiscaler -> 640x480 NV12 -> appsink.
    Çıkış doğrudan iskelet modelinin giriş boyutudur (ortak.poz_boyutu(2024, 1520)); eğitimdeki MSC taklidiyle aynı
    tek aşamalı küçültme. CPU yalnızca 640x480'de beyaz dengesi yapar. root gerekir (TIOVX).
    poz_hazir = True: canli_tani ayrıca ölçekleme yapmaz.
    uv_ters: isp-renk-test.sh'de (e) ISP -> MSC çıkışında kırmızı ve mavi yer değiştirmiş göründü (U, V ters)."""
    poz_hazir = True
    W, H = 2024, 1520
    DCC = "/opt/imaging/imx219/linear"   # IMX500 için DCC yok; IMX219'unki ödünç (renk GriDunya ile düzeltilir)

    def __init__(self, cikis=(640, 480), dcc="1920x1080", uv_ters=True, beyaz_dengesi=True, en_fazla_fps=40.0,
                 birim_ccm=True, kazanc_cevir=True, oto_poz="yazilim", poz_ust=800, renk="uv"):
        super().__init__()
        self.kazanc_kodu = None
        import subprocess
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        self.Gst, self.GstVideo = Gst, GstVideo
        self.cw, self.ch = cikis
        self.uv_ters = uv_ters
        # renk: "uv" (ISP NV12 doğrudan modele, beyaz dengesi U/V kaydırması) ya da "rgb" (eski: NV21 -> RGB ->
        # gri dünya kazançları -> I420; A53'te kare başına ~9 ms)
        self.renk = renk
        self.wb = (GriDunyaUV() if renk == "uv" else GriDunya()) if beyaz_dengesi else None
        self.poz_ust = poz_ust
        self.min_aralik = 1.0 / en_fazla_fps

        def yol(ad):
            for d in os.listdir('/sys/class/video4linux'):
                with open(f'/sys/class/video4linux/{d}/name') as f:
                    if ad in f.read():
                        return '/dev/' + d
            raise SystemExit(f'HATA: "{ad}" bulunamadı (kamera tanınmamış)')
        sensor, video = yol('imx500'), yol('ticsi2rx context 0')
        with open(f"/sys/class/video4linux/{os.path.basename(sensor)}/name") as f:
            sensor_adi = f.read().strip()
        fmt = f"[fmt:SRGGB10_1X10/{self.W}x{self.H} field:none]"
        for varlik in (sensor_adi, "cdns_csi2rx.30101000.csi-bridge", "30102000.ticsi2rx"):
            subprocess.run(["media-ctl", "-d", "/dev/media0", "-V", f"'{varlik}':0 {fmt}"], check=True)
        # önce vblank: pozlama üst sınırı ona bağlı (isp-yayin.sh, 30 fps modu)
        subprocess.run(["v4l2-ctl", "-d", sensor, "--set-ctrl", "vertical_blanking=1117"], check=True)
        subprocess.run(["v4l2-ctl", "-d", sensor, "--set-ctrl", "exposure=2600,analogue_gain=700"], check=True)

        D = self.DCC
        viss = f"{D}/dcc_viss_10b_{dcc}.bin"
        if birim_ccm:
            yeni = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dcc", f"dcc_viss_10b_{dcc}_birim_ccm.bin")
            if not os.path.exists(yeni):
                print(f"Birim renk matrisli DCC: {birim_ccm_dcc(viss, yeni)} matris değişti -> {yeni}", flush=True)
            viss = yeni
        hat = (f"v4l2src device={video} io-mode=5 ! queue max-size-buffers=2 leaky=downstream ! "
               f"video/x-bayer,width={self.W},height={self.H},format=rggb10 ! "
               f"tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI format-msb=9 "
               f"dcc-isp-file={viss} sink_0::dcc-2a-file={D}/dcc_2a_10b_{dcc}.bin "
               f"{'' if oto_poz == 'yazilim' else f'sink_0::device={sensor} '}! video/x-raw,format=NV12 ! "
               f"tiovxmultiscaler ! video/x-raw,format=NV12,width={self.cw},height={self.ch} ! "
               f"appsink name=cikis max-buffers=1 drop=true sync=false emit-signals=false")
        self.boru = Gst.parse_launch(hat)
        self.cikis = self.boru.get_by_name("cikis")
        if self.boru.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise SystemExit("HATA: ISP hattı başlatılamadı")
        self.ad = (f"IMX500 donanım hattı (ISP + 2A + MSC -> {self.cw}x{self.ch}"
                   f"{', birim CCM' if birim_ccm else ''}{', yazılım beyaz dengesi' if self.wb else ''})")
        self.olculen_fps = 0.0
        self._baslat(self._calis)
        if oto_poz == "yazilim":
            threading.Thread(target=self._oto_poz, args=(sensor,), kwargs=dict(poz_ust=self.poz_ust),
                             daemon=True).start()
        elif kazanc_cevir:
            threading.Thread(target=self._kazanc_cevir, args=(sensor,), daemon=True).start()

    def _oto_poz(self, sensor, hedef=110.0, poz_ust=800, aralik=0.1):
        """Yazılım otomatik pozlama: 2A sensöre hiç yazmaz (sink_0::device verilmez; IMX219'un kazanç kodu IMX500'de
        yanlış ve her karede yazdığı için titretiyordu). ISP çıkışının parlaklığına (Y ortalaması) bakıp pozlama ve
        IMX500 kazancını ayarlar. Pozlama poz_ust satırla (~10 ms; 30 FPS modunda satır ~12,6 us) sınırlı: el hareketinde
        bulanıklık olmasın; daha fazlası analog kazançla (1024 / (1024 - kod), en fazla 978 ~ 22x)."""
        fd = os.open(sensor, os.O_RDWR)
        kazanc_ust = 1024 / (1024 - KOD_MAX)
        toplam = 600 * 4.0                       # pozlama (satır) x kazanç, başlangıç tahmini
        try:
            while not self._dur.is_set():
                time.sleep(aralik)
                ham = getattr(self, "son_ham", None)
                if ham is None:
                    continue
                y = float(ham[:ham.shape[0] * 2 // 3:4, ::4].mean())     # NV12'nin Y düzlemi, seyrek örnek
                toplam *= float(np.clip((hedef / max(y, 1.0)) ** 0.6, 0.5, 2.0))
                toplam = float(np.clip(toplam, 8, poz_ust * kazanc_ust))
                poz = int(min(toplam, poz_ust))
                kazanc = max(1.0, toplam / poz)
                kod = int(round(min(KOD_MAX, 1024 - 1024 / kazanc)))
                for cid, d in ((POZLAMA, poz), (KAZANC, kod)):
                    fcntl.ioctl(fd, _io(3, 28, 8), bytearray(struct.pack('<Ii', cid, d)))     # VIDIOC_S_CTRL
                self.kazanc_kodu = (f"Y {y:.0f}, pozlama {poz}", kod)
        except OSError as e:
            print(f"UYARI: yazılım otomatik pozlama durdu ({e})", flush=True)
        finally:
            os.close(fd)

    def _kazanc_cevir(self, sensor):
        """2A IMX219 sürücüsüyle çalışıyor ve sensöre IMX219'un kazanç kodunu yazıyor: kazanç = 256 / (256 - kod),
        en fazla 232. IMX500'de aynı kod çok daha az kazanç demek (1024 / (1024 - kod); 224 -> 8x yerine 1,28x):
        loş ışıkta görüntü ~6 kat karanlık kalıyordu. İkisini eşitleyen dönüşüm: IMX500 kodu = 4 x IMX219 kodu.
        2A'nın yazdığı kodu (<= 232) yakalayıp çevrilmişini yazar; kendi yazdığımızı yeniden çevirmez."""
        fd = os.open(sensor, os.O_RDWR)
        yazilan = None
        try:
            while not self._dur.is_set():
                b = bytearray(struct.pack('<Ii', KAZANC, 0))
                fcntl.ioctl(fd, _io(3, 27, 8), b)                  # VIDIOC_G_CTRL
                kod = struct.unpack('<Ii', b)[1]
                if kod != yazilan and kod <= 232:
                    yazilan = min(4 * kod, KOD_MAX)
                    fcntl.ioctl(fd, _io(3, 28, 8), bytearray(struct.pack('<Ii', KAZANC, yazilan)))   # VIDIOC_S_CTRL
                    self.kazanc_kodu = (kod, yazilan)
                time.sleep(0.02)
        except OSError as e:
            print(f"UYARI: kazanç çevirici durdu ({e}); görüntü loş ışıkta karanlık kalabilir", flush=True)
        finally:
            os.close(fd)

    def _nv12(self, ornek):
        Gst, GstVideo = self.Gst, self.GstVideo
        tampon = ornek.get_buffer()
        bilgi = GstVideo.VideoInfo.new_from_caps(ornek.get_caps())
        w, h = bilgi.width, bilgi.height
        meta = GstVideo.buffer_get_video_meta(tampon)
        kaynak = meta if meta is not None else bilgi
        ofs, adim = list(kaynak.offset)[:2], list(kaynak.stride)[:2]
        ok, harita = tampon.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("tampon okunamadı")
        try:
            veri = np.frombuffer(harita.data, np.uint8)
            y = np.lib.stride_tricks.as_strided(veri[ofs[0]:], (h, w), (adim[0], 1))
            uv = np.lib.stride_tricks.as_strided(veri[ofs[1]:], (h // 2, w), (adim[1], 1))
            nv12 = np.concatenate([y, uv], 0)          # kopya: tampon serbest bırakılabilir
        finally:
            tampon.unmap(harita)
        return nv12, w, h

    def _calis(self):
        Gst = self.Gst
        n, bas, son = 0, time.time(), 0.0
        try:
            while not self._dur.is_set():
                ornek = self.cikis.emit("try-pull-sample", 2 * Gst.SECOND)
                if ornek is None:
                    hata = self.boru.get_bus().timed_pop_filtered(0, Gst.MessageType.ERROR)
                    raise RuntimeError(hata.parse_error()[0].message if hata else "ISP'den kare gelmiyor")
                if time.time() - son < self.min_aralik:
                    continue
                son = time.time()
                nv12, w, h = self._nv12(ornek)
                self.son_ham = nv12                      # renk ayarı için: işlenmemiş ISP + MSC çıkışı (NV12)
                # A53'te piksel dönüşümü yok: ISP'nin NV12'si doğrudan modele (Y ve UV düzlemleri, görünüm olarak).
                # MSC çıkışı NV21 (V, U sırası): uv_ters ile U ve V yer değiştirir.
                if self.renk == "rgb":
                    rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV21 if self.uv_ters else cv2.COLOR_YUV2RGB_NV12)
                    if self.wb is not None:
                        rgb = self.wb(rgb)
                    self._yayinla(rgb)
                    n += 1
                    self.olculen_fps = n / max(time.time() - bas, 1e-6)
                    continue
                y = nv12[:h]
                uv = nv12[h:].reshape(h // 2, w // 2, 2)
                u, v = (uv[..., 1], uv[..., 0]) if self.uv_ters else (uv[..., 0], uv[..., 1])
                if self.wb is not None:
                    u, v = self.wb(y, u, v)
                with self._kilit:
                    self._son = (self._son[0] + 1, (y, u, v), None)
                n += 1
                self.olculen_fps = n / max(time.time() - bas, 1e-6)
        finally:
            self.boru.set_state(Gst.State.NULL)


def kaynak_ac(ad, **ayar):
    """'imx500' (CPU'da renk), 'imx500-isp' (tam donanım hattı) ya da video dosyası yolu."""
    if ad == "imx500-isp":
        return Imx500IspKamera(**ayar)
    if ad == "imx500":
        return Imx500Kamera()
    if not os.path.exists(ad):
        sys.exit(f"{ad}: yok ('imx500' ya da bir video dosyası ver)")
    return DosyaKaynak(ad)
