# canli.py — kartta canlı (gerçek zamanlı) tanıma: kameradan ya da ağdan gelen görüntüde kesintisiz tanıma (v3).
# Her kare kart_tani.py'deki gibi işlenir (VPAC ölçekleme, C7x_2 iskelet, C7x_1 el kırpması + el modeli). Zaman
# modeli son 32 kareye (2,1 s) saniyede 5 kez bakar; son 3 kararın ortalaması bir kelimede eşiği geçince kelime
# ekrana yazılır. Aynı kelime, arada "işaret yok" olmadan tekrar yazılmaz.
#
# Görüntülü izleme: bilgisayarda pc/izle.py kamerayı açar, karta gönderir ve karttan gelen sonuçları (iskelet, el kutuları
# ve noktaları, o anki tahmin) kendi görüntüsünün üzerine çizer. Sonuçlar 5001 portundan gönderilir (--sonuc-portu).
# Ağ akışı bitince canli.py yeni bağlantıyı bekler: izle.py yeniden başlatılabilir.
#
# Kaynaklar:
#   tcp://0.0.0.0:5000?listen=1    ağdan akış (bilgisayarın kamerası; pc/izle.py ya da aşağıdaki ffmpeg). Önce kartta başlat.
#   /dev/video0                    karta takılı USB kamera (V4L2)
#   video.mp4                      dosya: her kare işlenir (deneme); --gercek-zaman ile kamera gibi oynatılır
#
# izle.py'siz, yalnız ffmpeg ile (Windows PowerShell; bir kez: winget install Gyan.FFmpeg). Kameranın adı:
#   ffmpeg -list_devices true -f dshow -i dummy
# Kartta canli.py başladıktan sonra, KAMERA ve KART_IP yerine kendi değerleriniz:
#   ffmpeg -f dshow -framerate 30 -video_size 1280x720 -i video="KAMERA" -c:v libx264 -preset ultrafast `
#          -tune zerolatency -g 15 -b:v 3M -f mpegts "tcp://KART_IP:5000"
#   (ffmpeg'in kamera görüntüsü ayna değildir: eğitimdekiyle aynı.)
#
# Kullanım:
#   sudo python3 kart/canli.py "tcp://0.0.0.0:5000?listen=1"
#   sudo python3 kart/canli.py /dev/video0
#   --yok-kayma K   kelimeler çok sık kaçırılıyorsa 1 (kart_tani.py'deki gibi)
#   --esik E        kelimenin yazılması için olasılık (varsayılan 0,5)
#   --kayit F       her kararı CSV'ye yaz (zaman, en olası sınıf, olasılık)
#   --cpu, --arm    kart_tani.py'deki gibi (modeller A53'te / ölçekleme A53'te)
# Çıkış: Ctrl+C; sonunda işlenen FPS, atlanan kare ve kare başına süreler yazılır.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import collections
import json
import signal
import sys
import threading
import time

import numpy as np

import kart_tani  # noqa: E402
import ortak      # noqa: E402
import tanima     # noqa: E402
from ortak import ISARET_YOK, KELIMELER, N  # noqa: E402

# Ctrl+C bayrağı: PyAV bağlantı beklerken Python'un KeyboardInterrupt'ını yutar; bayrağa döngüler kendisi bakar
DUR = threading.Event()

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
        self.ag = self.canli and not adres.startswith("/dev/video")   # ağ akışı: kareler damgalarıyla seçilir
        self.gercek_zaman = self.canli if gercek_zaman is None else gercek_zaman
        if adres.startswith("/dev/video"):
            secenek = {"framerate": "30"}
            if kamera_boyutu:
                secenek["video_size"] = kamera_boyutu
            self.kap = av.open(adres, format="v4l2", options=secenek)
        elif self.canli:
            print(f"Akış bekleniyor: {adres} (bilgisayarda izle.py'yi şimdi başlatın)", flush=True)
            # küçük alma arabelleği: kart yetişemezse gecikme ağda birikmesin
            secenek = {"fflags": "nobuffer", "flags": "low_delay", "recv_buffer_size": "65536",
                       "probesize": "200000", "analyzeduration": "200000"}
            if "listen=1" in adres:     # 1 s'lik denemelerle bekle: arada Ctrl+C çalışsın
                secenek["listen_timeout"] = "1000"
            while True:
                if DUR.is_set():
                    raise KeyboardInterrupt
                try:
                    self.kap = av.open(adres, options=secenek)
                    break
                except TimeoutError:            # av.error.TimeoutError: bağlantı gelmedi, yeniden bekle
                    if "listen=1" not in adres:
                        raise
        else:
            self.kap = av.open(adres)
        self.akis = self.kap.streams.video[0]
        # canlıda dilim (slice) iş parçacıkları: kare iş parçacıkları kareyi birkaç kare geç verir (gecikme)
        self.akis.thread_type = "SLICE" if self.canli else "AUTO"
        self.fps = float(self.akis.average_rate or self.akis.guessed_rate or 30)
        self.kosul = threading.Condition()
        self.kuyruk = collections.deque()
        self.bitti = False
        self.atlanan = 0
        self.cozme_ms = []
        self.gecikme_ms = 0.0       # ağ akışı: karelerin gönderenin hızına göre ne kadar geç geldiği (birikme)
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        aralik = 1.0 / ortak.HEDEF_FPS
        sonraki, t_bas, ilk, ilk_pts, en_kucuk = None, time.monotonic(), None, None, None
        try:
            for j, kare in enumerate(self.kap.decode(self.akis)):
                t0 = time.perf_counter()
                # Kare numarası (gönderenin sırası; izle.py sonuçları bununla kendi karesine eşler): zaman damgasından,
                # yoksa çözme sırasından
                if kare.time is not None:
                    ilk_pts = kare.time if ilk_pts is None else ilk_pts
                    no = int(round((kare.time - ilk_pts) * self.fps))
                else:
                    no = j
                if self.ag and kare.time is not None:       # ağ: gönderenin damgası (gönderen 15 FPS ise hepsi)
                    t = kare.time - ilk_pts
                    fark = time.monotonic() - t
                    en_kucuk = fark if en_kucuk is None else min(en_kucuk, fark)
                    self.gecikme_ms = (fark - en_kucuk) * 1000
                elif self.canli:
                    t = time.monotonic()                    # kamera: kareler geldiği anda, duvar saati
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
                t_akis = round(kare.time - ilk_pts, 4) if kare.time is not None and ilk_pts is not None else None
                d = ((no, t_akis), ortak._duzlemler(kare))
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
                if DUR.is_set():
                    raise KeyboardInterrupt
                self.kosul.wait(0.5)
            if not self.kuyruk:
                return None
            d = self.kuyruk.popleft()
            self.kosul.notify_all()
            return d


class SonucSunucusu:
    """Her işlenen karenin sonucunu (iskelet, eller, olasılıklar) bağlanan izleyiciye (izle.py) JSON satırı olarak
    gönderir. İzleyici yoksa ya da yavaşsa sonuç atılır: işleme hiç beklemez."""

    def __init__(self, port):
        import queue
        import socket
        self.kuyruk = queue.Queue(maxsize=60)
        self.istemci = None
        self.sunucu = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sunucu.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sunucu.bind(("0.0.0.0", port))
        except OSError:
            raise SystemExit(f"{port} portu kullanımda: eski bir canli.py hâlâ çalışıyor olabilir. Kapatın: "
                             "sudo pkill -f canli.py") from None
        self.sunucu.listen(1)
        threading.Thread(target=self._kabul, daemon=True).start()
        threading.Thread(target=self._gonder, daemon=True).start()

    def _kabul(self):
        while True:
            istemci, adres = self.sunucu.accept()
            istemci.setsockopt(__import__("socket").IPPROTO_TCP, __import__("socket").TCP_NODELAY, 1)
            if self.istemci is not None:
                try:
                    self.istemci.close()
                except OSError:
                    pass
            self.istemci = istemci
            print(f"\rİzleyici bağlandı: {adres[0]}" + " " * 40, flush=True)

    def _gonder(self):
        while True:
            satir = self.kuyruk.get()
            istemci = self.istemci
            if istemci is None:
                continue
            try:
                istemci.sendall(satir)
            except OSError:
                self.istemci = None

    def koy(self, ileti):
        if self.istemci is None:
            return
        try:
            self.kuyruk.put_nowait((json.dumps(ileti, separators=(",", ":")) + "\n").encode())
        except Exception:                                   # noqa: BLE001  kuyruk dolu: izleyici yetişemiyor
            pass


def kare_sonucu(tanici, no, boyut, olasilik, kelime):
    """Bir önceki işlenen karenin (eller ardışık düzende bir kare geriden gelir) iskeleti ve elleri, orijinal
    görüntünün pikselinde."""
    no, t_akis = no             # t: akıştaki zaman damgası (ilk kareye göre, s); izle.py kareyi bununla bulur
    iskelet, eller = tanima.cizim_verisi(tanici.onceki_iskelet, tanici.son_eller)
    ileti = {"i": no, "t": t_akis, "w": boyut[0], "h": boyut[1], "iskelet": iskelet, "eller": eller}
    if olasilik is not None:
        ilk = np.argsort(-olasilik)[:3]
        ileti["p"] = [[KELIMELER[int(k)], round(float(olasilik[k]), 3)] for k in ilk]
    ileti["kelime"] = kelime
    return ileti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak", help='"tcp://0.0.0.0:5000?listen=1", /dev/video0 ya da video dosyası')
    ap.add_argument("--onnx", default=str(kart_tani.MODEL_ONNX))
    ap.add_argument("--artifacts", default=str(kart_tani.MODEL_ARTIFACTS))
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--arm", action="store_true", help="ölçeklemeyi VPAC yerine A53'te yap")
    ap.add_argument("--yok-kayma", type=float, default=0.0)
    ap.add_argument("--iskelet-her", type=int, default=2, metavar="K",
                    help="iskelet modeli K karede bir (2: seyrek iskelet, varsayılan; aradaki karede iskelet özelliği bir önceki karenin aynısı, boşalan C7x_2'de avuç bulucu çalışır). 1: eski davranış, her karede iskelet")
    ap.add_argument("--el-bulucu", default="iskelet_takip_avuc", choices=tanima.EL_BULUCULAR,
                    help="el kırpması: iskelet_takip_avuc (varsayılan: önce önceki karenin el noktaları; takip kaybolup "
                         "bilek görünürse avuç bulucu, 16 bit; seyrek iskelette iskeletsiz karede, boş C7x_2'de; o da "
                         "yoksa iskelet kutusu), iskelet_takip (avuç bulucusuz), iskelet (yalnız iskelet) ya da avuc "
                         "(avuç bulucu her karede; ~10 FPS)")
    ap.add_argument("--takipsiz", action="store_true", help="yalnız avuç bulucu (takip ve iskelet yedeği yok; zaman modeli takipli yolla eğitildi)")
    ap.add_argument("--el", default=None, help="el modelinin başka bir derleme klasörü (ör. artifacts_deneme/el_8bit)")
    ap.add_argument("--esik", type=float, default=0.5, help="kelimenin yazılması için en düşük olasılık")
    ap.add_argument("--adim", type=int, default=3, help="zaman modeli kaç karede bir çalışır (3: saniyede 5)")
    ap.add_argument("--yumusatma", type=int, default=3, help="ortalaması alınan son karar sayısı")
    ap.add_argument("--kayit", default=None, help="kararların yazılacağı CSV")
    ap.add_argument("--gercek-zaman", action="store_true", help="dosyayı kamera hızında oynat (kare atlanabilir)")
    ap.add_argument("--kamera-boyutu", default=None, help="USB kamera için, ör. 1280x720")
    ap.add_argument("--sonuc-portu", type=int, default=5001,
                    help="izle.py'nin bağlanıp sonuçları (iskelet, eller, tahmin) aldığı port; 0: kapalı")
    a = ap.parse_args()
    signal.signal(signal.SIGINT, lambda *_: DUR.set())

    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts, yok_kayma=a.yok_kayma, el_artifacts=a.el, el_bulucu=a.el_bulucu, takip=not a.takipsiz,
                           iskelet_her=a.iskelet_her)
    olcekleyici = kart_tani.ArmOlcekleyici()
    if not a.arm:
        try:
            olcekleyici = kart_tani.VpacOlcekleyici()
        except Exception as e:                              # noqa: BLE001
            print(f"UYARI: VPAC kullanılamadı, ölçekleme A53'te: {e}", flush=True)
    sunucu = SonucSunucusu(a.sonuc_portu) if a.sonuc_portu else None
    yeniden = a.kaynak.startswith("tcp:") and "listen=1" in a.kaynak  # akış bitince yeniden beklenir
    try:
        kaynak = Kaynak(a.kaynak, gercek_zaman=True if a.gercek_zaman else None, kamera_boyutu=a.kamera_boyutu)
    except KeyboardInterrupt:
        olcekleyici.kapat()
        print("\nÇıkıldı (bağlantı gelmedi).")
        return
    print(f"Modeller: {'A53 (float)' if a.cpu else 'C7x (TIDL)'}; ölçekleme: {olcekleyici.ad}; "
          f"{ortak.HEDEF_FPS:g} FPS işlenir; pencere {N} kare ({N / ortak.HEDEF_FPS:.1f} s). Çıkış: Ctrl+C", flush=True)

    yok = KELIMELER.index(ISARET_YOK)
    gecmis = collections.deque(maxlen=a.yumusatma)
    kayit = open(a.kayit, "w", encoding="utf-8") if a.kayit else None
    if kayit:
        kayit.write("saniye,sinif,olasilik\n")
    son_yazilan, n, t_bas, t_durum = None, 0, time.monotonic(), time.monotonic()
    kare_ms, zaman_ms, soylenen, atlanan = [], [], [], 0
    p, onceki_no = None, None
    try:
        while not DUR.is_set():
            al = kaynak.al()
            if al is None:
                if not yeniden:
                    break
                atlanan += kaynak.atlanan
                kaynak.atlanan = 0
                print("\nAkış bitti; yeni bağlantı bekleniyor (çıkış: Ctrl+C)", flush=True)
                tanici.sifirla()
                gecmis.clear()
                son_yazilan, onceki_no, p = None, None, None
                kaynak = Kaynak(a.kaynak)
                continue
            no, yuv = al
            t1 = time.perf_counter()
            tanici.onceki_iskelet = tanici.son_iskelet
            tanici.kare(*olcekleyici(yuv))
            kare_ms.append((time.perf_counter() - t1) * 1000)
            if sunucu and onceki_no is not None:     # önceki karenin elleri şimdi bitti: o karenin sonucu
                sunucu.koy(kare_sonucu(tanici, onceki_no, (yuv[0].shape[1], yuv[0].shape[0]), p,
                                       KELIMELER[son_yazilan] if son_yazilan is not None else None))
            onceki_no = no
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
                      f"atlanan {atlanan + kaynak.atlanan}"
                      + (f", akış gecikmesi {kaynak.gecikme_ms:.0f} ms" if kaynak.ag else "") + "   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    sure = time.monotonic() - t_bas
    atlanan += kaynak.atlanan
    olcekleyici.kapat()
    if kayit:
        kayit.close()
    s = np.array(tanici.sureler) if tanici.sureler else np.zeros((1, 5))
    print(f"\n\n{n} kare, {sure:.0f} s: işlenen {n / max(sure, 1e-6):.1f} FPS (hedef {ortak.HEDEF_FPS:g}); "
          f"yetişilemeyip atlanan {atlanan} kare")
    if kare_ms:
        print(f"Kare başına: iskelet + avuç (C7x_2) {s[:, 0].mean():.1f} ms (avuç {s[:, 4].mean():.1f}), el (iki el) {s[:, 1].mean():.1f} ms (A53 payı "
              f"{s[:, 3].mean():.1f} ms), ölçekleme + modeller {np.mean(kare_ms):.1f} ms (p95 "
              f"{np.percentile(kare_ms, 95):.1f}); çözme {np.mean(kaynak.cozme_ms):.1f} ms (ayrı iş parçacığında); "
              f"zaman modeli {np.mean(zaman_ms) if zaman_ms else 0:.2f} ms/karar")
    if atlanan > 0.1 * max(n, 1):
        print("UYARI: işleme 15 FPS'e yetişemedi; pencere 2,1 saniyeden uzun zamanı kapsar, doğruluk düşebilir.")
    print("Söylenen kelimeler:", ", ".join(GOSTER.get(x, x) for x in soylenen) or "yok")


if __name__ == "__main__":
    main()
