# canli_mp.py — IMX500 kamerasından canlı işaret dili tanıma (MediaPipe Holistic zinciri, C7x, 8 bit).
#
# kart_calistir.py'nin kamera yolu OpenCV ile /dev/video0 okur; IMX500 ham RAW10 verir (OpenCV açamaz). Bu program aynı
# zinciri (kart_zincir.KartZinciri + isaret_v2) çalıştırır ama kareleri bizim donanım ISP hattından (kamera.py:
# ISP + 2A + MSC -> 640x480, birim renk matrisli DCC, yazılım beyaz dengesi) alır ve tarayıcıya iskelet + el
# noktalarıyla yayınlar.
#
#   sudo BIND=<kart-IP> python3 canli_mp.py                  tarayıcı: http://<kart-IP>:8000
#   sudo KART_CEKIRDEK=2 BIND=... python3 canli_mp.py         sağ el 2. C7x'te (iki el aynı anda)
#   KART_SAGLAYICI=cpu python3 canli_mp.py --kaynak video.mp4 --sure 30     root'suz duman testi (A53, yavaş)

import argparse
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import onnxruntime
onnxruntime.set_default_logger_severity(3)     # TIDL çıktı şekli uyarıları günlüğü dolduruyor (zararsız)

import kart_calistir as kc            # ortam ayarlarını (KART_MODEL_DIR, KART_TIDL_DIR) yapar; ardından kart_zincir
import kart_zincir
import kamera

CUBUK = 5
VUCUT_BAG = ((11, 13), (13, 15), (12, 14), (14, 16), (11, 12))     # omuz-dirsek-bilek, omuz-omuz
EL_BAG = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
EL_RENK = ((255, 80, 255), (255, 200, 0))        # BGR: sol macenta, sağ camgöbeği


# ------------------------------------------------------------------------------------------------
# Tarayıcı görüntüsü (MJPEG): canli_tani.py'deki sınıfın aynısı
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
        self.sonuc = (None, None, None, 0.0, 0.0, 0.0, None)   # noktalar, karar, p, el_orani, fps, ms, eller
        self.kaynak, self.donustur = None, None

    def baslat(self, kaynak, donustur):
        self.kaynak, self.donustur = kaynak, donustur
        threading.Thread(target=self._ciz_sikistir, daemon=True).start()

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


KELIMELER = []                                   # main doldurur (ciz global olarak okur)


def ciz(rgb, vucut, eller, karar, p, fps, ms, kare_adet):
    """vucut: [33,4] (x, y 0..1 kareye göre) ya da None; eller: [sol [21,3], sag [21,3]] ya da None."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    kare = min(h, w)                       # zincir ortadan kare kesit görür
    x0, y0 = (w - kare) // 2, (h - kare) // 2
    cv2.rectangle(bgr, (x0, y0), (x0 + kare - 1, y0 + kare - 1), (90, 90, 90), 1)

    def px(a):
        return int(a[0] * kare + x0), int(a[1] * kare + y0)
    if vucut is not None and not np.isnan(vucut[:, 0]).all():
        for a, b in VUCUT_BAG:
            if vucut[a, 3] > 0.3 and vucut[b, 3] > 0.3:
                cv2.line(bgr, px(vucut[a]), px(vucut[b]), (0, 200, 255), 2)
        for i in (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16):      # burun, gözler, kulaklar, omuz-dirsek-bilek
            if vucut[i, 3] > 0.3:
                cv2.circle(bgr, px(vucut[i]), 4, (0, 255, 0), -1)
    for i, el in enumerate(eller or ()):
        if el is None or np.isnan(el[:, 0]).all():
            continue
        n = [px(a) for a in el]
        for a, b in EL_BAG:
            cv2.line(bgr, n[a], n[b], EL_RENK[i], 1)
        for q in n:
            cv2.circle(bgr, q, 2, (255, 255, 255), -1)
    cv2.rectangle(bgr, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(bgr, karar.upper() if karar else "-", (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (80, 255, 80) if karar else (160, 160, 160), 3)
    cv2.putText(bgr, f"{fps:.1f} FPS  {ms:.0f} ms/kare  {kare_adet} kare", (w - 330, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (220, 220, 220), 1)
    if p is not None:
        sira = np.argsort(-p)[:CUBUK]
        for i, j in enumerate(sira):
            y = h - (len(sira) - i) * 26
            cv2.rectangle(bgr, (10, y), (10 + int(200 * p[j]), y + 18), (0, 160, 255), -1)
            cv2.putText(bgr, f"{KELIMELER[j]} {p[j]:.2f}", (14, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="imx500-isp", help="'imx500-isp' (donanım ISP, varsayılan), 'imx500' ya da video")
    ap.add_argument("--model", default="isaret_v2")
    ap.add_argument("--esik", type=float, default=kc.ESIK, help="kelime yazmak için en düşük olasılık")
    ap.add_argument("--pencere", type=float, default=3.0, help="işaret modelinin baktığı süre (saniye)")
    ap.add_argument("--aralik", type=float, default=0.25, help="tahmin aralığı (saniye)")
    ap.add_argument("--uv-duz", action="store_true", help="renkler ters çıkarsa")
    ap.add_argument("--ccm-ozgun", action="store_true", help="IMX219'un renk matrisini olduğu gibi kullan")
    ap.add_argument("--wb-kapali", action="store_true")
    ap.add_argument("--kamera-fps", type=float, default=40.0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--sure", type=float, default=0, help="saniye; 0 = Ctrl+C'ye kadar")
    a = ap.parse_args()

    kelimeler = (kc.KOK / f"kelimeler_{a.model}.txt").read_text(encoding="utf-8").split()
    KELIMELER[:] = kelimeler
    kc.yaz(f"ONNX Runtime sağlayıcıları: {kc.ort.get_available_providers()}")
    zincir = kart_zincir.KartZinciri()
    model = kc.IsaretModeli(a.model)
    for ad, m in (("pose_detector", zincir.bulucu.o), ("pose_landmarks_detector", zincir.vucut.o),
                  ("hand_roi_refinement", zincir.el.duzeltici), ("hand_landmarks_detector", zincir.el.el),
                  (a.model, model.o)):
        kc.yaz(f"  {ad:26s} -> {m.get_providers()[0]}")

    if a.kaynak == "imx500-isp":
        try:
            kaynak = kamera.kaynak_ac(a.kaynak, cikis=(640, 480), uv_ters=not a.uv_duz, beyaz_dengesi=not a.wb_kapali,
                                      birim_ccm=not a.ccm_ozgun, en_fazla_fps=a.kamera_fps)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f"UYARI: donanım kamera hattı açılamadı ({e}); CPU'da renk işleyen yola geçiliyor", flush=True)
            kaynak = kamera.kaynak_ac("imx500")
    else:
        kaynak = kamera.kaynak_ac(a.kaynak)
    adres = os.environ.get("BIND", "127.0.0.1")
    yayin = Yayin(adres, a.port)
    yayin.sonuc = (None, None, None, None, 0.0, 0.0, 0)
    yayin.baslat(kaynak, lambda rgb: rgb)
    print(f"Kaynak: {kaynak.ad}; görüntü: http://{adres}:{a.port}", flush=True)

    tampon = deque()
    t0 = time.perf_counter()
    son_tahmin, son_sayac, karar, onceki, p = 0.0, 0, None, None, None
    kare_say, zincir_ms, kare_ms = 0, 0.0, deque(maxlen=30)
    vucut = eller = None
    try:
        while not a.sure or time.perf_counter() - t0 < a.sure:
            sayac, yuv, rgb = kaynak.son()
            if rgb is None or sayac == son_sayac:
                if getattr(kaynak, "bitti", False):
                    break
                time.sleep(0.003)
                continue
            son_sayac = sayac
            h, w = rgb.shape[:2]
            k = min(h, w)                              # AUTSL gibi: ortadan kare kesit
            kare = np.ascontiguousarray(rgb[(h - k) // 2:(h - k) // 2 + k, (w - k) // 2:(w - k) // 2 + k])
            simdi = time.perf_counter() - t0
            t = time.perf_counter()
            vucut, sol, sag = zincir(kare, simdi)
            ms = (time.perf_counter() - t) * 1000
            zincir_ms += ms
            kare_ms.append(ms)
            kare_say += 1
            eller = [sol, sag]
            tampon.append((simdi, (vucut, sol, sag)))
            while tampon and simdi - tampon[0][0] > a.pencere:
                tampon.popleft()
            if simdi - son_tahmin > a.aralik and len(tampon) >= 8:
                son_tahmin = simdi
                p = model([x for _, x in tampon])
                i = int(p.argmax())
                karar = None if kelimeler[i] == kc.YOK or p[i] < a.esik else kelimeler[i]
                if karar != onceki:
                    if karar:
                        print(f"[{time.strftime('%H:%M:%S')}] {karar.upper()} ({p[i]:.2f})", flush=True)
                    onceki = karar
            fps = kare_say / max(simdi, 1e-6)
            yayin.sonuc = (vucut, eller, karar, None if p is None else p.copy(), fps, float(np.mean(kare_ms)),
                           len(tampon))
            if kare_say % 30 == 0:
                c = zincir.bulucu.o(cv2.resize(kare, (224, 224)), 1 / 127.5, -1.0)
                pz = 1 / (1 + np.exp(-np.clip(c[zincir.bulucu.o.cikislar[1]][0, :, 0], -50, 50)))
                print(f"  [bulucu] en yüksek puan {pz.max():.3f}  (eşik 0.5)", flush=True)
                if kare_say <= 90:
                    os.makedirs("canli_mp_kayit", exist_ok=True)
                    np.save(f"canli_mp_kayit/kare{kare_say:04d}.npy", kare)
            if kare_say % 30 == 0:
                gor = "yok" if np.isnan(vucut[:, 0]).all() else f"var (omuz {vucut[11,3]:.2f}/{vucut[12,3]:.2f}, bilek {vucut[15,3]:.2f}/{vucut[16,3]:.2f})"
                print(f"  [tani] vucut {gor}; bulucu çağrısı {zincir.sayac['bulucu']}/{zincir.sayac['kare']} kare; "
                      f"eller {{{', '.join(f'{k}: bilek {v[0]:.2f} el {v[1]:.2f}' for k, v in zincir.son_el.items())}}}", flush=True)
            if kare_say % 60 == 0:
                print(f"  {fps:.1f} FPS, kare {np.mean(kare_ms):.0f} ms, pencerede {len(tampon)} kare", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.kapat()
        yayin.sunucu.shutdown()
        kc.hiz_raporu(kare_say, zincir_ms)
        os._exit(0)          # yayın/kamera iş parçacıkları Ctrl+C'yi bekletmesin


if __name__ == "__main__":
    main()
