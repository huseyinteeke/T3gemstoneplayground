# izle.py — MacBook'ta (ya da başka bir bilgisayarda) canlı izleme: kamerayı açar, görüntüyü karta gönderir,
# kartın sonuçlarını kendi görüntüsünün üzerine çizer: iskelet noktaları, el kırpma kutuları, el noktaları,
# o anki tahmin (ilk 3 sınıf) ve tanınan son kelime.
#
# Kurulum (bir kez):  brew install ffmpeg   ve   pip3 install opencv-python numpy
# Önce kartta:        sudo python3 canli.py "tcp://0.0.0.0:5000?listen=1"
# Sonra burada:       python3 izle.py KART_IP            (ör. python3 izle.py 192.168.1.245)
#
# Görüntü, sonucu karttan gelen kareyle eşlenir (kare numarasıyla): çizimler tam o karenin üzerindedir, görüntü
# yalnızca gecikme kadar (ağ + işleme, ekranda yazar) geriden gelir. Çıkış: pencerede q ya da Esc. a: ayna aç/kapa.
# Karta saniyede 15 kare, 640 piksel genişlikte gider (model görüntünün uzun kenarını zaten 512'ye küçültür; daha
# büyüğü kartı yalnızca yorar). Ekranda kameranın tam çözünürlüğü görünür.
# Seçenekler: --kamera 1 (başka kamera), --kaydet izleme.mp4 (çizimli kayıt), --video dosya.mp4 (kamera yerine).

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque

import cv2
import numpy as np

GOSTER = {"tesekkur": "TESEKKUR", "hayir": "HAYIR", "yardim": "YARDIM", "ozur_dilemek": "OZUR DILEMEK",
          "hoscakal": "HOSCA KAL", "arkadas": "ARKADAS", "icmek": "ICMEK", "nasil": "NASIL",
          "isaret_yok": "isaret yok"}
ISKELET_KENAR = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]
EL_KENAR = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
GONDER_FPS = 15      # modelin kare hızı: karta bundan fazlası gönderilmez
RENK_ISKELET, RENK_EL = (80, 220, 255), [(255, 160, 60), (90, 230, 90)]   # BGR: sarı; sol el mavi, sağ el yeşil


def ad(s):
    return GOSTER.get(s, s.upper()) if s else ""


class Sonuclar:
    """Karttan (port 5001) gelen sonuçlar: kare numarası -> sonuç. Bağlantı koparsa yeniden dener."""

    def __init__(self, kart, port):
        self.kart, self.port = kart, port
        self.sonuclar = OrderedDict()
        self.son_no = None
        self.bagli = False
        self.adet = 0                   # gelen sonuç sayısı (tanı için ekranda)
        self.kilit = threading.Lock()
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        while True:
            try:
                s = socket.create_connection((self.kart, self.port), timeout=3)
                s.settimeout(None)
                self.bagli = True
                tampon = b""
                while True:
                    veri = s.recv(65536)
                    if not veri:
                        break
                    tampon += veri
                    *satirlar, tampon = tampon.split(b"\n")
                    for satir in satirlar:
                        r = json.loads(satir)
                        r["varis"] = time.monotonic()
                        if r.get("t") is not None:      # kartın zaman damgası: gönderilen kare = t x 15
                            r["i"] = int(round(r["t"] * GONDER_FPS))
                        with self.kilit:
                            self.adet += 1
                            self.sonuclar[r["i"]] = r
                            self.son_no = r["i"]
                            while len(self.sonuclar) > 300:
                                self.sonuclar.popitem(last=False)
            except (OSError, ValueError):
                pass
            self.bagli = False
            time.sleep(0.5)

    def son(self):
        with self.kilit:
            return None if self.son_no is None else self.sonuclar[self.son_no]


def ciz(goruntu, r, ayna):
    """Sonucu (orijinal piksellerde) görüntüye çizer; ayna: çizimden sonra yatay çevrilir, yazılar ondan sonra."""
    g = goruntu.copy()
    H, W = g.shape[:2]
    olc = W / r["w"] if r.get("w") else 1.0
    kalin = max(2, W // 400)
    if r.get("iskelet"):
        k = np.array(r["iskelet"], np.float32)
        for a, b in ISKELET_KENAR:
            if k[a, 2] >= 0.3 and k[b, 2] >= 0.3:
                cv2.line(g, tuple(int(v) for v in k[a, :2] * olc), tuple(int(v) for v in k[b, :2] * olc),
                         RENK_ISKELET, kalin, cv2.LINE_AA)
        for x, y, guven in k:
            if guven >= 0.3:
                cv2.circle(g, (int(x * olc), int(y * olc)), kalin + 2, RENK_ISKELET, -1, cv2.LINE_AA)
    for i, e in enumerate(r.get("eller") or []):
        if not e:
            continue
        cx, cy, kenar = (v * olc for v in e["k"])
        renk = RENK_EL[i]
        cv2.rectangle(g, (int(cx - kenar / 2), int(cy - kenar / 2)), (int(cx + kenar / 2), int(cy + kenar / 2)),
                      renk, kalin if e.get("n") else 1, cv2.LINE_AA)
        if e.get("n"):
            n = np.array(e["n"], np.float32) * olc
            for a, b in EL_KENAR:
                cv2.line(g, (int(n[a, 0]), int(n[a, 1])), (int(n[b, 0]), int(n[b, 1])), renk, kalin, cv2.LINE_AA)
            for x, y in n:
                cv2.circle(g, (int(x), int(y)), kalin + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return cv2.flip(g, 1) if ayna else g


def yazilar(g, r, gecikme_ms, kart_fps, durum):
    H, W = g.shape[:2]
    o = W / 1280.0
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(g, (0, 0), (int(430 * o), int(175 * o)), (0, 0, 0), -1)
    if r and r.get("p"):
        for j, (sinif, p) in enumerate(r["p"]):
            y = int((40 + 42 * j) * o)
            renk = (120, 120, 120) if sinif == "isaret_yok" else (255, 255, 255)
            cv2.rectangle(g, (int(10 * o), y - int(26 * o)), (int(10 * o + 200 * o * p), y + int(8 * o)),
                          (70, 70, 70) if sinif == "isaret_yok" else (40, 120, 40), -1)
            cv2.putText(g, f"{ad(sinif)}  {p:.2f}", (int(16 * o), y), yazi, 0.9 * o, renk, max(1, int(2 * o)),
                        cv2.LINE_AA)
    cv2.putText(g, durum, (int(16 * o), int(160 * o)), yazi, 0.6 * o, (200, 200, 200), 1, cv2.LINE_AA)
    if r and r.get("kelime"):
        metin = ad(r["kelime"])
        (tw, th), _ = cv2.getTextSize(metin, yazi, 2.2 * o, max(2, int(5 * o)))
        x, y = (W - tw) // 2, H - int(40 * o)
        cv2.rectangle(g, (x - int(20 * o), y - th - int(20 * o)), (x + tw + int(20 * o), y + int(20 * o)),
                      (0, 0, 0), -1)
        cv2.putText(g, metin, (x, y), yazi, 2.2 * o, (80, 255, 80), max(2, int(5 * o)), cv2.LINE_AA)
    return g


class Cerceve:
    """Kameranın çerçevesini kartın sonuçlarından denetler (son ~2 sn). Model yakın çekimde (dirsekler görünmezken)
    ve çok uzakta (el birkaç düzine piksel kalınca) zayıflar; AUTSL test videolarının yakın/uzak sürümleriyle
    ölçülen eşikler: iyi çerçevede en az bir dirsek her karede görünür ve omuz genişliği iskelet modelinin
    girişinde (uzun kenar 512) ~100 piksel; yakın çekimde dirsek karelerin ~%45'inde, omuz ~150 px; uzakta ~40 px."""

    DIRSEK_ORAN = 0.7     # en az bir dirseğin göründüğü karelerin oranı bunun altındaysa: çok yakın
    OMUZ_YAKIN = 135      # omuz genişliği (iskelet girişinde, px) bunun üstündeyse: çok yakın
    OMUZ_UZAK = 60        # ... bunun altındaysa: çok uzak

    def __init__(self, n=2 * GONDER_FPS):
        self.gecmis = deque(maxlen=n)

    def ekle(self, r):
        k = r.get("iskelet")
        if not k:
            self.gecmis.append(None)
            return
        k = np.asarray(k, np.float32)
        olcek = 512.0 / max(r["w"], r["h"])
        omuz = (float(np.hypot(*(k[5, :2] - k[6, :2]))) * olcek if k[5, 2] >= 0.3 and k[6, 2] >= 0.3 else None)
        self.gecmis.append((bool(k[7, 2] >= 0.3 or k[8, 2] >= 0.3), omuz))

    def uyari(self):
        if len(self.gecmis) < self.gecmis.maxlen // 2:
            return None
        kisi = [g for g in self.gecmis if g]
        if len(kisi) < 0.3 * len(self.gecmis):
            return "KISI GORUNMUYOR: kameranin karsisina gecin"
        omuz = [g[1] for g in kisi if g[1] is not None]
        omuz = float(np.median(omuz)) if omuz else None
        if np.mean([g[0] for g in kisi]) < self.DIRSEK_ORAN or (omuz and omuz > self.OMUZ_YAKIN):
            return "COK YAKIN: dirsekler ve eller gorunsun, biraz uzaklasin"
        if omuz and omuz < self.OMUZ_UZAK:
            return "COK UZAK: biraz yaklasin"
        return None


def uyari_yaz(g, metin):
    """Ekranın üst ortasında turuncu uyarı."""
    H, W = g.shape[:2]
    o = W / 1280.0
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(metin, yazi, 0.9 * o, max(1, int(2 * o)))
    x, y = (W - tw) // 2, int(240 * o)
    cv2.rectangle(g, (x - int(14 * o), y - th - int(14 * o)), (x + tw + int(14 * o), y + int(14 * o)),
                  (0, 140, 255), -1)
    cv2.putText(g, metin, (x, y), yazi, 0.9 * o, (0, 0, 0), max(1, int(2 * o)), cv2.LINE_AA)
    return g


class Kamera:
    """Kamerayı (ya da videoyu) ayrı iş parçacığında okur; yalnız en yeni kare tutulur (kamera arabelleğinde
    eski kare birikmez)."""

    def __init__(self, a):
        if a.video:
            self.kap = cv2.VideoCapture(a.video)
            self.video_fps = self.kap.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self.kap = cv2.VideoCapture(a.kamera, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" \
                else cv2.VideoCapture(a.kamera)
            w, h = (int(v) for v in a.boyut.lower().split("x"))
            self.kap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.kap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.kap.set(cv2.CAP_PROP_FPS, 30)
            self.video_fps = None
        tamam, kare = self.kap.read()
        if not tamam:
            raise SystemExit("Kamera açılamadı. macOS: Sistem Ayarları > Gizlilik ve Güvenlik > Kamera'da Terminal'e "
                             "izin verin; başka bir program kamerayı kullanıyorsa kapatın.")
        self.son = (kare, time.monotonic(), 0)      # (görüntü, yakalanma anı, sıra)
        self.bitti = False
        self.kosul = threading.Condition()
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        t_bas, j = time.monotonic(), 0
        while True:
            tamam, kare = self.kap.read()
            if not tamam:
                break
            j += 1
            if self.video_fps:                      # video: gerçek hızında
                bekle = t_bas + j / self.video_fps - time.monotonic()
                if bekle > 0:
                    time.sleep(bekle)
            with self.kosul:
                self.son = (kare, time.monotonic(), j)
                self.kosul.notify_all()
        with self.kosul:
            self.bitti = True
            self.kosul.notify_all()


class Gonderici:
    """Saniyede GONDER_FPS kareyi küçültüp ffmpeg'e verir (ffmpeg H.264'e çevirip karta yollar). Ağ ya da kart
    yavaşlarsa yazma bekler; bu sırada gelen kareler atlanır, gecikme birikmez. Her gönderilen kare sırayla
    numaralanır (zaman damgası sıra / GONDER_FPS); kart sonucu bu numarayla geri gönderir."""

    def __init__(self, a, kamera, gonder_boyut):
        self.kamera, self.gonder_boyut = kamera, gonder_boyut
        w, h = gonder_boyut
        self.ffmpeg = subprocess.Popen(
            [a.ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate",
             str(GONDER_FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-tune",
             "zerolatency", "-g", str(GONDER_FPS), "-b:v", "1M", "-flush_packets", "1", "-f", "mpegts",
             f"tcp://{a.kart}:{a.port}?send_buffer_size=32768"], stdin=subprocess.PIPE)
        self.gonderilen = OrderedDict()      # numara -> (tam görüntü, yakalanma anı)
        self.kilit = threading.Lock()
        self.hata = None
        self.son_no = -1
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        no, son_j, sonraki = 0, -1, time.monotonic()
        while not self.kamera.bitti:
            with self.kamera.kosul:
                while self.kamera.son[2] == son_j and not self.kamera.bitti:
                    self.kamera.kosul.wait(0.5)
                kare, t_yakala, son_j = self.kamera.son
            simdi = time.monotonic()
            if simdi < sonraki - 0.5 / GONDER_FPS:          # 15 FPS: arada gelen kareler gönderilmez
                continue
            sonraki = max(sonraki + 1.0 / GONDER_FPS, simdi - 0.5 / GONDER_FPS)
            kucuk = cv2.resize(kare, self.gonder_boyut, interpolation=cv2.INTER_AREA)
            with self.kilit:
                self.gonderilen[no] = (kare, t_yakala)
                while len(self.gonderilen) > 120:
                    self.gonderilen.popitem(last=False)
            try:
                self.ffmpeg.stdin.write(kucuk.tobytes())
                self.ffmpeg.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as e:     # ValueError: kapanışta kapatılmış boru
                self.hata = e
                return
            self.son_no = no
            no += 1

    def al(self, no):
        with self.kilit:
            return self.gonderilen.get(no)

    def kapat(self):
        try:
            self.ffmpeg.stdin.close()
        except OSError:
            pass
        try:
            self.ffmpeg.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.ffmpeg.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kart", help="kartın IP adresi (kartta: hostname -I)")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--boyut", default="1280x720", help="kamera çözünürlüğü (ekranda görünen)")
    ap.add_argument("--gonder", type=int, default=640,
                    help="karta gönderilen görüntünün genişliği (model zaten uzun kenarı 512'ye küçültür)")
    ap.add_argument("--video", default=None, help="kamera yerine video dosyası (gerçek hızında oynatılır)")
    ap.add_argument("--port", type=int, default=5000, help="kartta canli.py'nin dinlediği port")
    ap.add_argument("--sonuc-portu", type=int, default=5001)
    ap.add_argument("--kaydet", default=None, help="çizimli görüntüyü bu .mp4'e de yaz")
    ap.add_argument("--ayna", type=int, default=1, help="1: ayna gibi göster (yalnız ekranda; karta çevrilmeden gider)")
    ap.add_argument("--pencere-yok", action="store_true", help="pencere açma (yalnız --kaydet; deneme için)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()

    kamera = Kamera(a)
    H, W = kamera.son[0].shape[:2]
    gw = min(a.gonder, W) // 2 * 2
    gonder_boyut = (gw, int(round(H * gw / W / 2)) * 2)
    print(f"Kamera {W}x{H}; karta {gonder_boyut[0]}x{gonder_boyut[1]}, {GONDER_FPS} FPS gönderiliyor: "
          f"tcp://{a.kart}:{a.port}", flush=True)
    gonderici = Gonderici(a, kamera, gonder_boyut)
    sonuclar = Sonuclar(a.kart, a.sonuc_portu)
    kayit = None
    ayna = bool(a.ayna)
    gosterilen_no, ekran, son_sonuc_ani, eslesmeyen = None, None, time.monotonic(), None
    cerceve = Cerceve()
    varislar, son_j = [], -1
    try:
        while not kamera.bitti:
            if gonderici.hata is not None:
                raise SystemExit("\nKarta bağlantı yok ya da koptu: kartta canli.py çalışıyor ve 'Akış bekleniyor' "
                                 "yazıyor mu? IP doğru mu?")
            r = sonuclar.son()
            yeni = r is not None and r["i"] != gosterilen_no
            if yeni:
                gosterilen_no = r["i"]
                cerceve.ekle(r)
                varislar.append(r["varis"])
                varislar = [v for v in varislar if r["varis"] - v < 2.0]
                eslesen = gonderici.al(r["i"])
                if eslesen is None:
                    eslesmeyen = f"sonuc geliyor ama kare eslesmiyor: kart {r['i']}, gonderilen {gonderici.son_no}"
                if eslesen is not None:
                    goruntu, t_yakala = eslesen
                    son_sonuc_ani = time.monotonic()
                    gecikme = (r["varis"] - t_yakala) * 1000
                    kart_fps = (len(varislar) - 1) / max(1e-6, varislar[-1] - varislar[0]) if len(varislar) > 1 else 0
                    durum = f"gecikme {gecikme:.0f} ms | kartta islenen {kart_fps:.1f} FPS"
                    ekran = yazilar(ciz(goruntu, r, ayna), r, gecikme, kart_fps, durum)
                    uyari = cerceve.uyari()
                    if uyari:
                        ekran = uyari_yaz(ekran, uyari)
            if ekran is None or time.monotonic() - son_sonuc_ani > 1.0:    # sonuç gelmiyor: canlı görüntü
                kare, _, j = kamera.son
                if j != son_j:
                    son_j = j
                    g = cv2.flip(kare, 1) if ayna else kare.copy()
                    durum = (eslesmeyen or f"kart sonucu bekleniyor (gelen sonuc: {sonuclar.adet})" if sonuclar.bagli else
                             "kart sonuclarina baglaniliyor (port 5001)")
                    ekran = yazilar(g, None, 0, 0, durum)
                    yeni = True
            if yeni and a.kaydet:
                if kayit is None:
                    kayit = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"), GONDER_FPS, (W, H))
                kayit.write(ekran)
            if a.pencere_yok:
                time.sleep(0.01)
                continue
            cv2.imshow("Isaret dili - kart sonucu (q: cikis, a: ayna)", ekran)
            tus = cv2.waitKey(10) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord("a"):
                ayna = not ayna
    except KeyboardInterrupt:
        pass
    finally:
        gonderici.kapat()
        if kayit is not None:
            kayit.release()
        if not a.pencere_yok:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
