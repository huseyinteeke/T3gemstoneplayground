# canli.py — kartta canlı (gerçek zamanlı) tanıma: kameradan ya da ağdan gelen görüntüde kesintisiz tanıma (v3).
# Her kare kart_tani.py'deki gibi işlenir (VPAC ölçekleme, C7x_2 iskelet, C7x_1 el kırpması + el modeli). Zaman
# modeli son 32 kareye (2,1 s) saniyede 5 kez bakar; son 3 kararın ortalaması bir kelimede eşiği geçince kelime
# ekrana yazılır. Aynı kelime, arada "işaret yok" olmadan tekrar yazılmaz.
#
# Kaynaklar:
#   tcp://0.0.0.0:5000?listen=1    ağdan akış (MacBook kamerası; MacBook'taki komut aşağıda). Önce kartta başlat.
#   /dev/video0                    karta takılı USB kamera (V4L2)
#   video.mp4                      dosya: her kare işlenir (deneme); --gercek-zaman ile kamera gibi oynatılır
#
# MacBook'ta (bir kez: brew install ffmpeg), kartta canli.py başladıktan sonra, KART_IP yerine kartın adresi:
#   ffmpeg -f avfoundation -framerate 30 -video_size 1280x720 -i "0:none" -c:v libx264 -preset ultrafast \
#          -tune zerolatency -g 15 -b:v 3M -f mpegts "tcp://KART_IP:5000"
#   (Kamera izni istenirse Terminal'e verin. ffmpeg'in kamera görüntüsü ayna değildir: eğitimdekiyle aynı.)
#
# Kullanım:
#   sudo python3 canli.py "tcp://0.0.0.0:5000?listen=1"
#   sudo python3 canli.py /dev/video0
#   --yok-kayma K   kelimeler çok sık kaçırılıyorsa 1 (kart_tani.py'deki gibi)
#   --esik E        kelimenin yazılması için olasılık (varsayılan 0,5)
#   --kayit F       her kararı CSV'ye yaz (zaman, en olası sınıf, olasılık)
#   --cpu, --arm    kart_tani.py'deki gibi (modeller A53'te / ölçekleme A53'te)
# Çıkış: Ctrl+C; sonunda işlenen FPS, atlanan kare ve kare başına süreler yazılır.

import argparse
import collections
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
import kart_tani  # noqa: E402
import ortak      # noqa: E402
import tanima     # noqa: E402
from ortak import ISARET_YOK, KELIMELER, N  # noqa: E402

GOSTER = {"tesekkur": "teşekkür", "hayir": "hayır", "yardim": "yardım", "ozur_dilemek": "özür dilemek",
          "hoscakal": "hoşça kal", "arkadas": "arkadaş", "icmek": "içmek", "nasil": "nasıl",
          "isaret_yok": "işaret yok"}


class Kaynak:
    """Kareleri ayrı iş parçacığında çözer ve 15 FPS'e seçer. Canlı kaynakta yalnız en yeni seçilmiş kare tutulur:
    işleme yetişemezse eski kare atlanır (sayılır), gecikme birikmez. Dosyada (gercek_zaman=False) hiç kare atlanmaz."""

    def __init__(self, adres, gercek_zaman=None, kamera_boyutu=None):
        try:
            import av
        except ImportError:
            raise SystemExit("PyAV bu Python'da yok. Kod sudo ile çalıştığı için root'a kurun: "
                             "sudo pip3 install av==13.1.0") from None
        self.canli = adres.startswith(("/dev/video", "tcp:", "udp:", "rtsp:", "rtp:", "srt:"))
        self.gercek_zaman = self.canli if gercek_zaman is None else gercek_zaman
        if adres.startswith("/dev/video"):
            secenek = {"framerate": "30"}
            if kamera_boyutu:
                secenek["video_size"] = kamera_boyutu
            self.kap = av.open(adres, format="v4l2", options=secenek)
        elif self.canli:
            print(f"Akış bekleniyor: {adres} (MacBook'ta ffmpeg komutunu şimdi başlatın)", flush=True)
            self.kap = av.open(adres, options={"fflags": "nobuffer", "flags": "low_delay",
                                               "probesize": "500000", "analyzeduration": "500000"})
        else:
            self.kap = av.open(adres)
        self.akis = self.kap.streams.video[0]
        self.akis.thread_type = "AUTO"
        self.kosul = threading.Condition()
        self.kuyruk = collections.deque()
        self.bitti = False
        self.atlanan = 0
        self.cozme_ms = []
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        aralik = 1.0 / ortak.HEDEF_FPS
        sonraki, t_bas, ilk = None, time.monotonic(), None
        try:
            for kare in self.kap.decode(self.akis):
                t0 = time.perf_counter()
                if self.canli:
                    t = time.monotonic()                    # canlıda kareler geldiği anda: duvar saati
                else:
                    t = float(kare.time) if kare.time is not None else 0.0
                    ilk = t if ilk is None else ilk
                    t -= ilk
                    if self.gercek_zaman:                   # dosyayı kamera hızında oynat
                        bekle = t - (time.monotonic() - t_bas)
                        if bekle > 0:
                            time.sleep(bekle)
                if sonraki is None:
                    sonraki = t
                if t + 1e-6 < sonraki:
                    continue                                # 15 FPS'e seçim: bu kare atlanır (seçilmedi)
                sonraki = sonraki + aralik if t - sonraki < aralik else t + aralik
                d = ortak._duzlemler(kare)
                self.cozme_ms.append((time.perf_counter() - t0) * 1000)
                with self.kosul:
                    if self.gercek_zaman:
                        if self.kuyruk:                     # işlenmemiş eski kare: at (gecikme birikmesin)
                            self.atlanan += len(self.kuyruk)
                            self.kuyruk.clear()
                    else:
                        while len(self.kuyruk) >= 8:        # dosya: işleme yetişsin diye bekle, kare atma
                            self.kosul.wait()
                    self.kuyruk.append(d)
                    self.kosul.notify_all()
        except Exception as e:                              # noqa: BLE001  akış koptu
            print(f"\nKaynak kapandı: {e}", flush=True)
        with self.kosul:
            self.bitti = True
            self.kosul.notify_all()

    def al(self):
        with self.kosul:
            while not self.kuyruk and not self.bitti:
                self.kosul.wait(0.5)
            if not self.kuyruk:
                return None
            d = self.kuyruk.popleft()
            self.kosul.notify_all()
            return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak", help='"tcp://0.0.0.0:5000?listen=1", /dev/video0 ya da video dosyası')
    ap.add_argument("--onnx", default=str(kart_tani.MODEL_ONNX))
    ap.add_argument("--artifacts", default=str(kart_tani.MODEL_ARTIFACTS))
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--arm", action="store_true", help="ölçeklemeyi VPAC yerine A53'te yap")
    ap.add_argument("--yok-kayma", type=float, default=0.0)
    ap.add_argument("--esik", type=float, default=0.5, help="kelimenin yazılması için en düşük olasılık")
    ap.add_argument("--adim", type=int, default=3, help="zaman modeli kaç karede bir çalışır (3: saniyede 5)")
    ap.add_argument("--yumusatma", type=int, default=3, help="ortalaması alınan son karar sayısı")
    ap.add_argument("--kayit", default=None, help="kararların yazılacağı CSV")
    ap.add_argument("--gercek-zaman", action="store_true", help="dosyayı kamera hızında oynat (kare atlanabilir)")
    ap.add_argument("--kamera-boyutu", default=None, help="USB kamera için, ör. 1280x720")
    a = ap.parse_args()

    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts, yok_kayma=a.yok_kayma)
    olcekleyici = kart_tani.ArmOlcekleyici()
    if not a.arm:
        try:
            olcekleyici = kart_tani.VpacOlcekleyici()
        except Exception as e:                              # noqa: BLE001
            print(f"UYARI: VPAC kullanılamadı, ölçekleme A53'te: {e}", flush=True)
    kaynak = Kaynak(a.kaynak, gercek_zaman=True if a.gercek_zaman else None, kamera_boyutu=a.kamera_boyutu)
    print(f"Modeller: {'A53 (float)' if a.cpu else 'C7x (TIDL)'}; ölçekleme: {olcekleyici.ad}; "
          f"{ortak.HEDEF_FPS:g} FPS işlenir; pencere {N} kare ({N / ortak.HEDEF_FPS:.1f} s). Çıkış: Ctrl+C", flush=True)

    yok = KELIMELER.index(ISARET_YOK)
    gecmis = collections.deque(maxlen=a.yumusatma)
    kayit = open(a.kayit, "w", encoding="utf-8") if a.kayit else None
    if kayit:
        kayit.write("saniye,sinif,olasilik\n")
    son_yazilan, n, t_bas, t_durum = None, 0, time.monotonic(), time.monotonic()
    kare_ms, zaman_ms, soylenen = [], [], []
    try:
        while True:
            yuv = kaynak.al()
            if yuv is None:
                break
            t1 = time.perf_counter()
            tanici.kare(*olcekleyici(yuv))
            kare_ms.append((time.perf_counter() - t1) * 1000)
            n += 1
            fazla = len(tanici.el_ozellikleri) - 2 * N               # bellek: yalnız son pencereler tutulur
            if fazla > 0:
                del tanici.iskeletler[:fazla], tanici.el_ozellikleri[:fazla]
            if len(tanici.sureler) > 2000:
                del tanici.sureler[:1000]
            if n % a.adim or len(tanici.el_ozellikleri) < N:
                continue
            t2 = time.perf_counter()
            gecmis.append(tanici.son_pencere())
            zaman_ms.append((time.perf_counter() - t2) * 1000)
            p = np.mean(gecmis, 0)
            k = int(p.argmax())
            saniye = time.monotonic() - t_bas
            if kayit:
                kayit.write(f"{saniye:.2f},{KELIMELER[k]},{p[k]:.3f}\n")
            if k == yok or p[k] < a.esik:
                if k == yok:
                    son_yazilan = None                               # işaret bitti: aynı kelime yeniden yazılabilir
            elif k != son_yazilan:
                son_yazilan = k
                soylenen.append(KELIMELER[k])
                print(f"\r{saniye:7.1f} s  ▶ {GOSTER.get(KELIMELER[k], KELIMELER[k]).upper()}  ({p[k]:.2f})"
                      + " " * 30, flush=True)
            if time.monotonic() - t_durum > 1.0:                     # durum satırı (yerinde güncellenir)
                t_durum = time.monotonic()
                fps = n / max(1e-6, time.monotonic() - t_bas)
                print(f"\r  şu an: {GOSTER.get(KELIMELER[k], KELIMELER[k])} {p[k]:.2f} | işlenen {fps:.1f} FPS, "
                      f"atlanan {kaynak.atlanan}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    sure = time.monotonic() - t_bas
    olcekleyici.kapat()
    if kayit:
        kayit.close()
    s = np.array(tanici.sureler) if tanici.sureler else np.zeros((1, 4))
    print(f"\n\n{n} kare, {sure:.0f} s: işlenen {n / max(sure, 1e-6):.1f} FPS (hedef {ortak.HEDEF_FPS:g}); "
          f"yetişilemeyip atlanan {kaynak.atlanan} kare")
    if kare_ms:
        print(f"Kare başına: iskelet (C7x_2) {s[:, 0].mean():.1f} ms, el (iki el) {s[:, 1].mean():.1f} ms (A53 payı "
              f"{s[:, 3].mean():.1f} ms), ölçekleme + modeller {np.mean(kare_ms):.1f} ms (p95 "
              f"{np.percentile(kare_ms, 95):.1f}); çözme {np.mean(kaynak.cozme_ms):.1f} ms (ayrı iş parçacığında); "
              f"zaman modeli {np.mean(zaman_ms) if zaman_ms else 0:.2f} ms/karar")
    if kaynak.atlanan > 0.1 * max(n, 1):
        print("UYARI: işleme 15 FPS'e yetişemedi; pencere 2,1 saniyeden uzun zamanı kapsar, doğruluk düşebilir.")
    print("Söylenen kelimeler:", ", ".join(GOSTER.get(x, x) for x in soylenen) or "yok")


if __name__ == "__main__":
    main()
