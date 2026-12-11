# canli_tani.py — kameradan canlı işaret dili tanıma (T3 Gemstone O1).
#
#   Kamera (IMX500, CPU'da renk) -> 7,5 FPS kare seçimi -> ölçekleme (VPAC ya da A53)
#   -> iskelet (C7x_2) + el (C7x_1) -> son 16 kare (~2,1 s) -> zaman modeli (C7x_1) -> kelime
#
# Sonuç terminale yazılır ve tarayıcıda görüntülenir: http://<BIND>:<port> (iskelet noktaları, kelime, olasılıklar).
# "İşaret yok": en yüksek olasılık --esik'in altındaysa, son pencerenin çoğunda el görünmüyorsa ya da en olası sınıf
# "diger" (listede olmayan işaret) ise kelime yazılmaz.
#
# Kullanım (TIDL root ister):
#   sudo BIND=<kart-IP> python3 canli_tani.py                       IMX500 kamerası
#   sudo BIND=<kart-IP> python3 canli_tani.py --kaynak video.mp4    kamera yerine video dosyası (deneme)
#   sudo python3 canli_tani.py --yayin h264 [--host <PC-IP>] [--kayit demo.mp4]
#                                       görüntü VPU'da H.264'e sıkıştırılıp PC'ye UDP ile gider (h264_yayin.py)
#   python3 canli_tani.py --kaynak video.mp4 --cpu --arm --sure 20  root'suz duman testi (modeller A53'te float)

import argparse
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent
import ortak    # noqa: E402
import tanima   # noqa: E402
import kamera   # noqa: E402
from kart_tani import ArmOlcekleyici, VpacOlcekleyici, fark  # noqa: E402
from ortak import KELIMELER, N, EL_OZ  # noqa: E402

CUBUK = 5          # ekranda olasılığı gösterilen kelime sayısı (en olasılar)
DIGER = "diger"    # varsa: listede olmayan işaretler sınıfı (AUTSL), kelime olarak yazılmaz

KOL = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6))   # omuz-dirsek-bilek, omuz-omuz
SAKLA = 4 * N                                      # bellekte tutulan kare sayısı


# ------------------------------------------------------------------------------------------------
# Tarayıcı görüntüsü (MJPEG)
# ------------------------------------------------------------------------------------------------

class Yayin:
    def __init__(self, adres, port):
        self.jpeg, self.sayac = None, 0
        self.kosul = threading.Condition()
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def do_GET(s):
                if s.path == "/":
                    veri = (b"<!doctype html><meta charset=utf-8><title>Isaret dili</title>"
                            b"<body style='margin:0;background:#111'><img src='/akis' "
                            b"style='width:100%;max-height:100vh;object-fit:contain'>")
                    s.send_response(200)
                    s.send_header("Content-Type", "text/html")
                    s.send_header("Content-Length", str(len(veri)))
                    s.end_headers()
                    s.wfile.write(veri)
                    return
                if s.path == "/ham.nv12" and getattr(yayin.kaynak, "son_ham", None) is not None:
                    veri = yayin.kaynak.son_ham.tobytes()    # renk ayarı için ham kamera karesi (NV12)
                    s.send_response(200)
                    s.send_header("Content-Type", "application/octet-stream")
                    s.send_header("Content-Length", str(len(veri)))
                    s.end_headers()
                    s.wfile.write(veri)
                    return
                if s.path != "/akis":
                    s.send_error(404)
                    return
                s.send_response(200)
                s.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                s.send_header("Cache-Control", "no-store")
                s.end_headers()
                son = -1
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait_for(lambda: yayin.sayac != son, timeout=5)
                            son, veri = yayin.sayac, yayin.jpeg
                        if veri is None:
                            continue
                        s.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                      + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(*_):
                pass

        self.sunucu = ThreadingHTTPServer((adres, port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

        # Ekran tanımadan bağımsız: kameranın her yeni karesi, tanımanın son sonuçlarıyla çizilip sıkıştırılır
        # (görüntü kamera hızında akar; JPEG ~10-45 ms tanıma döngüsünü bekletmez).
        self.sonuc = (None, None, None, 0.0, 0.0, 0.0)   # noktalar, karar, p, el_orani, fps, ms
        self.kaynak, self.donustur = None, None

    def baslat(self, kaynak, donustur):
        self.kaynak, self.donustur = kaynak, donustur
        threading.Thread(target=self._ciz_sikistir, daemon=True).start()

    def kapat(self):
        self.sunucu.shutdown()

    def _ciz_sikistir(self):
        son = 0
        while True:
            try:
                sayac, _, rgb = self.kaynak.son()
            except RuntimeError:
                return
            if rgb is None or sayac == son:
                time.sleep(0.005)
                continue
            son = sayac
            ok, j = cv2.imencode(".jpg", ciz(self.donustur(rgb), *self.sonuc), [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.kosul:
                    self.jpeg, self.sayac = j.tobytes(), self.sayac + 1
                    self.kosul.notify_all()


def ciz(rgb, noktalar, karar, p, el_orani, fps, ms):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    k = max(1, w // 500)
    if noktalar is not None:
        for a, b in KOL:
            if noktalar[a, 2] > 0.3 and noktalar[b, 2] > 0.3:
                cv2.line(bgr, tuple(int(v) for v in noktalar[a, :2]), tuple(int(v) for v in noktalar[b, :2]),
                         (0, 200, 255), 2 * k)
        for x, y, g in noktalar:
            if g > 0.3:
                cv2.circle(bgr, (int(x), int(y)), 4 * k, (0, 255, 0), -1)
    cv2.rectangle(bgr, (0, 0), (w, 60 * k), (0, 0, 0), -1)
    metin = karar.upper() if karar else "-"
    cv2.putText(bgr, metin, (12 * k, 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.5 * k,
                (80, 255, 80) if karar else (160, 160, 160), 3 * k)
    cv2.putText(bgr, f"{fps:.1f} FPS  {ms:.0f} ms/kare  el %{100 * el_orani:.0f}", (w - 330 * k, 38 * k),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (220, 220, 220), 1 * k)
    if p is not None:                                # olasılık çubukları: en olası CUBUK kelime
        sira = np.argsort(-p)[:CUBUK]
        for i, (kel, q) in enumerate((KELIMELER[j], p[j]) for j in sira):
            y = h - (len(sira) - i) * 26 * k
            cv2.rectangle(bgr, (10 * k, y), (10 * k + int(200 * k * q), y + 18 * k), (0, 160, 255), -1)
            cv2.putText(bgr, f"{kel} {q:.2f}", (14 * k, y + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k,
                        (255, 255, 255), 1 * k)
    return bgr


# ------------------------------------------------------------------------------------------------

def kirp(tanici):
    """Canlıda listeler sınırsız büyümesin: son SAKLA kare tutulur (el özellikleri iskeletlerle hizalı kalır)."""
    fazla = len(tanici.iskeletler) - SAKLA
    if fazla > 0:
        del tanici.iskeletler[:fazla]
        del tanici.el_ozellikleri[:fazla]
        del tanici.vektorler[:fazla]
    if len(tanici.sureler) > SAKLA:
        del tanici.sureler[:len(tanici.sureler) - SAKLA]


def dondur(yuv, rgb, aci, ayna):
    k = (aci // 90) % 4
    if k:
        yuv = tuple(np.ascontiguousarray(np.rot90(a, k)) for a in yuv)
        rgb = np.ascontiguousarray(np.rot90(rgb, k))
    if ayna:
        yuv = tuple(np.ascontiguousarray(a[:, ::-1]) for a in yuv)
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    return yuv, rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="imx500-isp",
                    help="'imx500-isp' (donanım ISP + ölçekleyici, varsayılan), 'imx500' (CPU'da renk) ya da video dosyası")
    ap.add_argument("--uv-duz", action="store_true", help="imx500-isp: U, V düzeltmesini kapat (renkler ters çıkarsa)")
    ap.add_argument("--ccm-ozgun", action="store_true", help="IMX219'un renk matrisini olduğu gibi kullan (eski)")
    ap.add_argument("--wb-kapali", action="store_true", help="imx500-isp: yazılım beyaz dengesini kapat")
    ap.add_argument("--dcc", default="1920x1080", choices=("1920x1080", "1640x1232"), help="imx500-isp: ödünç DCC")
    ap.add_argument("--onnx", default=str(KOK / "onnx"))
    ap.add_argument("--artifacts", default=str(KOK / "artifacts_16"))
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--arm", action="store_true", help="ölçeklemeyi VPAC yerine A53'te yap")
    ap.add_argument("--esik", type=float, default=0.6, help="kelime yazmak için en düşük olasılık")
    ap.add_argument("--el-esik", type=float, default=0.25, help="pencerede elin görünmesi gereken kare oranı")
    ap.add_argument("--yumusat", type=int, default=3, help="ortalaması alınan son tahmin sayısı")
    ap.add_argument("--dondur", type=int, default=0, choices=(0, 90, 180, 270), help="görüntüyü döndür (derece)")
    ap.add_argument("--ayna", action="store_true", help="görüntüyü yatay çevir")
    ap.add_argument("--numpy-kirp", action="store_true",
                    help="el kırpmasını eğitimdeki numpy koduyla yap (yavaş, el başına ~60 ms; varsayılan OpenCV ~5 ms)")
    ap.add_argument("--port", type=int, default=8000, help="mjpeg: tarayıcı portu")
    ap.add_argument("--yayin", default="mjpeg", choices=("mjpeg", "h264"),
                    help="mjpeg: A53'te JPEG, tarayıcıda izlenir; h264: VPU'da H.264, PC'ye UDP (ffplay / view.ps1)")
    ap.add_argument("--host", default=None, help="h264: PC'nin adresi (varsayılan: SSH oturumunun geldiği adres)")
    ap.add_argument("--udp-port", type=int, default=5000, help="h264: PC'deki UDP portu")
    ap.add_argument("--mux", default="ts", choices=("ts", "rtp"), help="h264: MPEG-TS (SDP gerekmez) ya da RTP")
    ap.add_argument("--kayit", default=None, help="h264: yayını kartta bu .mp4'e de kaydet")
    ap.add_argument("--bitrate", type=int, default=4000, help="h264: kbit/s")
    ap.add_argument("--kodlayici", default="v4l2h264enc", help="h264: GStreamer kodlayıcı (PC denemesi: x264enc)")
    ap.add_argument("--kodlayici-ayar", default=None,
                    help="h264: kodlayıcı özellikleri, varsayılanın yerine (ör. 'extra-controls=\"controls,...\"')")
    ap.add_argument("--sure", type=float, default=0, help="saniye; 0 = Ctrl+C'ye kadar")
    a = ap.parse_args()
    if not a.numpy_kirp:
        ortak.el_kirp = ortak.el_kirp_cv2      # tanima.py ortak.el_kirp'i çağırır

    t = time.perf_counter()
    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts)
    print(f"Modeller yüklendi ({'A53 float' if a.cpu else 'C7x TIDL'}), {time.perf_counter() - t:.1f} s", flush=True)
    olcekleyici = ArmOlcekleyici(tanici.goruntu)
    if not a.arm:
        try:
            olcekleyici = VpacOlcekleyici(tanici.goruntu)
        except Exception as e:  # noqa: BLE001
            print(f"UYARI: VPAC kullanılamadı, ölçekleme A53'te: {e}", flush=True)

    if a.kaynak == "imx500-isp":
        try:
            kaynak = kamera.kaynak_ac(a.kaynak, uv_ters=not a.uv_duz, beyaz_dengesi=not a.wb_kapali, dcc=a.dcc,
                                       birim_ccm=not a.ccm_ozgun)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f"UYARI: donanım kamera hattı açılamadı ({e}); CPU'da renk işleyen yola geçiliyor", flush=True)
            kaynak = kamera.kaynak_ac("imx500")
    else:
        kaynak = kamera.kaynak_ac(a.kaynak)
    poz_hazir = getattr(kaynak, "poz_hazir", False)
    adres = os.environ.get("BIND", "127.0.0.1")
    if a.yayin == "h264":
        import h264_yayin
        host = a.host or h264_yayin.ssh_istemcisi()
        # Kaynağın gerçek hızı: anahtar kare aralığı (GOP) = 1 s olsun. Sabit 30 kare, CPU yolunda (~8 FPS) ~4 s
        # olurdu; PC'deki view.ps1 -Record ilk 1,5 s'de anahtar kare bekliyor.
        yayin_fps = getattr(kaynak, "fps", None) or (1.0 / getattr(kaynak, "min_aralik", 1 / 30))
        yayin_fps = max(1, round(yayin_fps))
        yayin = h264_yayin.H264Yayin(host, a.udp_port, a.mux, a.kayit, fps=yayin_fps, bitrate_kbps=a.bitrate,
                                     kodlayici=a.kodlayici, kodlayici_ayar=a.kodlayici_ayar)
        yayin.baslat(kaynak, lambda yuv: dondur(yuv, yuv[0], a.dondur, a.ayna)[0])
        goruntu = f"H.264 -> udp://{host}:{a.udp_port} (PC: ffplay -fflags nobuffer udp://@:{a.udp_port})"
    else:
        yayin = Yayin(adres, a.port)
        yayin.baslat(kaynak, lambda rgb: dondur((rgb[..., 0],), rgb, a.dondur, a.ayna)[1])
        goruntu = f"http://{adres}:{a.port}"
    print(f"Kaynak: {kaynak.ad}; ölçekleme: {'kamera hattında (VPAC MSC)' if poz_hazir else olcekleyici.ad}; "
          f"görüntü: {goruntu}", flush=True)
    if a.yayin == "mjpeg" and adres == "127.0.0.1":
        print("  (tarayıcıdan bakmak için BIND=<kartın IP'si> ver; sayfa şifresizdir, güvendiğin ağda aç)", flush=True)

    kontrol_kalan, kontrol_fark = 5, []
    aralik = 1.0 / ortak.HEDEF_FPS
    gecmis = deque(maxlen=max(1, a.yumusat))
    son_sayac, sonraki = 0, time.perf_counter()
    karar, onceki_karar, p, el_orani, noktalar, fps = None, None, None, 0.0, None, 0.0
    islenen, t_bas, t_rapor, kare_ms = 0, time.perf_counter(), time.perf_counter(), deque(maxlen=30)
    try:
        while not a.sure or time.perf_counter() - t_bas < a.sure:
            sayac, yuv, rgb = kaynak.son()
            simdi = time.perf_counter()
            if yuv is None or sayac == son_sayac:
                if getattr(kaynak, "bitti", False):
                    break
                time.sleep(0.003)
                continue
            son_sayac = sayac
            if simdi < sonraki:       # bu kare tanımaya girmez (ekran ayrı iş parçacığında kameradan beslenir)
                continue
            # kareler eğitimdeki gibi 7,5 FPS'te seçilir; geride kalınırsa beklenmez
            sonraki = max(sonraki + aralik, simdi - aralik)
            yuv, rgb = dondur(yuv, rgb, a.dondur, a.ayna)

            t1 = time.perf_counter()
            if poz_hazir:
                # kamera hattı (MSC) çıkışı zaten iskelet girişinin boyutunda: 640x640'a gri dolguyla yerleştir
                y_, u_, v_ = yuv
                ph, pw = y_.shape
                Y = np.full((ortak.POZ, ortak.POZ), ortak.POZ_DOLGU_Y, np.uint8)
                UV = np.full((ortak.POZ // 2, ortak.POZ // 2, 2), ortak.POZ_DOLGU_UV, np.uint8)
                Y[:ph, :pw] = y_
                UV[:ph // 2, :pw // 2, 0] = u_
                UV[:ph // 2, :pw // 2, 1] = v_
                g = (None, None, Y, UV, 1.0)
            else:
                try:
                    g = olcekleyici(yuv)
                except Exception as e:  # noqa: BLE001
                    print(f"UYARI: VPAC hatası, A53'e geçildi: {e}", flush=True)
                    olcekleyici.kapat()
                    olcekleyici = ArmOlcekleyici(tanici.goruntu)
                    g = olcekleyici(yuv)
            if kontrol_kalan > 0 and not poz_hazir and isinstance(olcekleyici, VpacOlcekleyici):
                # VPAC'ın çıktısı eğitimdeki taklitle aynı mı? (aynı anda iki program VPAC kullanırsa bozulabiliyor)
                kontrol_kalan -= 1
                e = tanima.kartin_girdileri(yuv, tanici.goruntu)
                kontrol_fark.append(max(fark(g[2], e[2])[0], fark(g[3], e[3])[0]))
                if kontrol_kalan == 0:
                    ort = float(np.mean(kontrol_fark))
                    print(f"VPAC kontrolü: eğitimdeki taklitle ortalama fark {ort:.2f}", flush=True)
                    if ort > 2.0:
                        print("UYARI: VPAC çıktısı beklenenden farklı (VPAC'ı kullanan başka program açık mı?); "
                              "ölçekleme A53'e geçiyor", flush=True)
                        olcekleyici.kapat()
                        olcekleyici = ArmOlcekleyici(tanici.goruntu)
            tanici.kare(*g)
            noktalar = None
            if tanici.eller and tanici.bekleyen is not None and tanici.bekleyen[2] is not None:
                noktalar = tanici.bekleyen[2].copy()
                noktalar[:, :2] /= g[4]                  # 640'lık girişten kamera karesine
            kirp(tanici)

            if len(tanici.el_ozellikleri) >= N:
                gecmis.append(tanici.son_pencere())
                p = np.mean(gecmis, axis=0)
                el = np.stack(tanici.el_ozellikleri[-N:])
                el_orani = float(((el[:, EL_OZ - 1] > 0) | (el[:, -1] > 0)).mean())
                karar = KELIMELER[int(p.argmax())] if p.max() >= a.esik and el_orani >= a.el_esik else None
                if karar == DIGER:                       # "başka işaret / işaret yok" sınıfı: kelime yazılmaz
                    karar = None
            kare_ms.append((time.perf_counter() - t1) * 1000)
            islenen += 1

            if karar != onceki_karar:
                if karar:
                    print(f"[{time.strftime('%H:%M:%S')}] {karar.upper()} ({p.max():.2f})", flush=True)
                onceki_karar = karar
            fps = islenen / max(time.perf_counter() - t_bas, 1e-6)
            yayin.sonuc = (noktalar, karar, None if p is None else p.copy(), el_orani, fps, float(np.mean(kare_ms)))

            if time.perf_counter() - t_rapor > 10:
                t_rapor = time.perf_counter()
                s = np.array(tanici.sureler)
                kam = getattr(kaynak, "olculen_fps", 0)
                print(f"  {fps:.1f} işlenen FPS (hedef {ortak.HEDEF_FPS:g}){f', kamera {kam:.1f} FPS' if kam else ''}; "
                      f"kare {np.mean(kare_ms):.0f} ms (iskelet {s[:, 1].mean():.0f}, el {s[:, 2].mean():.0f})",
                      flush=True)
                if fps < 0.9 * ortak.HEDEF_FPS:
                    print("  UYARI: hedef FPS'in altında; pencere 2,1 s'den uzun sürer, doğruluk düşebilir", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.kapat()
        olcekleyici.kapat()
        yayin.kapat()
        print(f"{islenen} kare işlendi", flush=True)


if __name__ == "__main__":
    main()
