# h264_yayin.py — canlı görüntüyü kartın donanım H.264 kodlayıcısıyla (VPU, v4l2h264enc) PC'ye yollar.
#
#   kamera karesi (I420, A53'te hazır) -> NV12'ye dizme + çizim doğrudan Y/UV düzlemlerinde (A53)
#   -> appsrc -> v4l2h264enc (VPU) -> h264parse -> MPEG-TS (ya da RTP) -> UDP -> PC
#                                              \-> (isteğe bağlı) mp4mux -> dosya (kartta kayıt)
#
# MJPEG yayınından (canli_tani.Yayin) farkı: RGB -> BGR dönüşümü ve JPEG sıkıştırma A53'ten kalkar; sıkıştırma
# VPU'da yapılır. Çizim RGB yerine NV12 üzerinde yapılır, böylece kare için tek renk dönüşümü bile gerekmez.
#
# PC'de izleme (MPEG-TS, SDP dosyası gerekmez):
#   ffplay -fflags nobuffer -flags low_delay -framedrop udp://@:5000
#   ya da o1_tid_handoff/code/windows/view.ps1 (aynı port; -Record ile kayıt)
#
# Not: v4l2h264enc'in denetim adları sürücüye göre değişebilir. Kartta bir kez kontrol et:
#   v4l2-ctl --list-devices          (kodlayıcı aygıtı: "wave5" / "...enc")
#   v4l2-ctl -d /dev/videoN --list-ctrls | grep -iE 'gop|bitrate|rate_control|i_frame'
# Bilinmeyen bir denetim yalnızca uyarı verir; gerekirse --kodlayici-ayar ile tamamını değiştir.

import re
import subprocess
import threading
import time

import cv2
import numpy as np

from ortak import KELIMELER

CUBUK = 5
KOL = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6))   # canli_tani.KOL ile aynı


def ssh_istemcisi():
    """Bu SSH oturumunun geldiği PC'nin adresi ('' bilinmiyorsa). sudo SSH_CLIENT'ı sildiği için 'who am i' de denenir."""
    import os
    if os.environ.get("SSH_CLIENT"):
        return os.environ["SSH_CLIENT"].split()[0]
    try:
        cikti = subprocess.run(["who", "am", "i"], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r"\(([0-9a-fA-F:.]+)\)", cikti)
        return m.group(1) if m else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def yuv_renk(r, g, b):
    """RGB rengin (Y, U, V) karşılığı; kameranın I420'si ile aynı dönüşüm (cv2 RGB2YUV_I420, BT.601 sınırlı aralık)."""
    i420 = cv2.cvtColor(np.full((2, 2, 3), (r, g, b), np.uint8), cv2.COLOR_RGB2YUV_I420).ravel()
    return int(i420[0]), int(i420[4]), int(i420[5])


TURUNCU = yuv_renk(255, 200, 0)      # kol çizgileri (MJPEG'deki BGR (0,200,255))
YESIL = yuv_renk(0, 255, 0)          # noktalar
KARAR = yuv_renk(80, 255, 80)
GRI = yuv_renk(160, 160, 160)
BEYAZ = yuv_renk(235, 235, 235)
SIYAH = yuv_renk(0, 0, 0)
CUBUK_RENK = yuv_renk(255, 160, 0)


class Nv12Cizici:
    """NV12 karede (Y [h,w], UV [h/2,w/2,2]) cv2 çizimleri: Y tam çözünürlükte, UV yarı çözünürlükte."""

    def __init__(self, y, uv):
        self.y, self.uv = y, uv

    def cizgi(self, p, q, renk, kalin):
        cv2.line(self.y, p, q, renk[0], kalin)
        cv2.line(self.uv, (p[0] // 2, p[1] // 2), (q[0] // 2, q[1] // 2), renk[1:], max(1, kalin // 2))

    def daire(self, p, r, renk):
        cv2.circle(self.y, p, r, renk[0], -1)
        cv2.circle(self.uv, (p[0] // 2, p[1] // 2), max(1, r // 2), renk[1:], -1)

    def kutu(self, p, q, renk):
        cv2.rectangle(self.y, p, q, renk[0], -1)
        cv2.rectangle(self.uv, (p[0] // 2, p[1] // 2), (q[0] // 2, q[1] // 2), renk[1:], -1)

    def yazi(self, metin, org, olcek, renk, kalin):
        cv2.putText(self.y, metin, org, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk[0], kalin)
        # cv2.putText 2 kanallı resme yazamaz: yazı Y'de çizilen alanın maskesinden UV'ye boyanır (yalnız yazının kutusu)
        (tw, th), alt = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalin)
        x0, y0 = max(org[0] - kalin, 0), max(org[1] - th - kalin, 0)
        x1, y1 = min(org[0] + tw + kalin, self.y.shape[1]), min(org[1] + alt + kalin, self.y.shape[0])
        x0, y0, x1, y1 = x0 // 2 * 2, y0 // 2 * 2, -(-x1 // 2) * 2, -(-y1 // 2) * 2
        if x1 <= x0 or y1 <= y0:
            return
        maske = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.putText(maske, metin, (org[0] - x0, org[1] - y0), cv2.FONT_HERSHEY_SIMPLEX, olcek, 255, kalin)
        m = maske.reshape((y1 - y0) // 2, 2, (x1 - x0) // 2, 2).max((1, 3)) > 0     # 2x2 blok: yarı çözünürlük
        bolge = self.uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        bolge[m[:bolge.shape[0], :bolge.shape[1]]] = renk[1:]


def ciz_nv12(y, uv, w, h, noktalar, karar, p, el_orani, fps, ms):
    """canli_tani.ciz'in NV12 karşılığı (aynı yerleşim). y, uv yerinde değişir; w, h görüntünün dolgusuz boyutu."""
    c = Nv12Cizici(y, uv)
    k = max(1, w // 500)
    if noktalar is not None:
        for a, b in KOL:
            if noktalar[a, 2] > 0.3 and noktalar[b, 2] > 0.3:
                c.cizgi(tuple(int(v) for v in noktalar[a, :2]), tuple(int(v) for v in noktalar[b, :2]), TURUNCU, 2 * k)
        for x, yy, g in noktalar:
            if g > 0.3:
                c.daire((int(x), int(yy)), 4 * k, YESIL)
    c.kutu((0, 0), (w, 60 * k), SIYAH)
    c.yazi(karar.upper() if karar else "-", (12 * k, 45 * k), 1.5 * k, KARAR if karar else GRI, 3 * k)
    c.yazi(f"{fps:.1f} FPS  {ms:.0f} ms/kare  el %{100 * el_orani:.0f}", (w - 330 * k, 38 * k), 0.6 * k, BEYAZ, k)
    if p is not None:
        sira = np.argsort(-p)[:CUBUK]
        for i, j in enumerate(sira):
            yy = h - (len(sira) - i) * 26 * k
            c.kutu((10 * k, yy), (10 * k + int(200 * k * p[j]), yy + 18 * k), CUBUK_RENK)
            c.yazi(f"{KELIMELER[j]} {p[j]:.2f}", (14 * k, yy + 14 * k), 0.5 * k, BEYAZ, k)


class H264Yayin:
    """canli_tani.Yayin ile aynı arayüz: .sonuc (ana döngü yazar), baslat(kaynak, donustur), kapat().
    donustur: (Y, U, V) -> (Y, U, V) (döndürme / ayna). Boru hattı ilk karede, karenin boyutuyla kurulur.
    kodlayici: kartta 'v4l2h264enc' (VPU). Masaüstü Linux'ta denemek için 'x264enc tune=zerolatency' verilebilir."""

    def __init__(self, host, port=5000, mux="ts", kayit=None, fps=30, bitrate_kbps=4000,
                 kodlayici="v4l2h264enc", kodlayici_ayar=None):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        if not host:
            raise SystemExit("H.264 yayını için PC adresi gerekli: --host <PC-IP> (SSH ile bağlıysan otomatik bulunur)")
        self.host, self.port, self.mux, self.kayit, self.fps = host, port, mux, kayit, fps
        self.kodlayici = kodlayici
        if kodlayici_ayar is None and kodlayici == "v4l2h264enc":
            # V4L2 standart denetimleri: GOP = 1 s (PC'ye geç bağlanınca en geç 1 s'de görüntü), sabit bit hızı
            kodlayici_ayar = (f'extra-controls="controls,frame_level_rate_control_enable=1,'
                              f'video_bitrate={bitrate_kbps * 1000},video_gop_size={fps},h264_i_frame_period={fps}"')
        elif kodlayici_ayar is None and kodlayici == "x264enc":     # PC / masaüstü Linux denemesi (yazılım)
            kodlayici_ayar = f"tune=zerolatency speed-preset=ultrafast key-int-max={fps} bitrate={bitrate_kbps}"
        self.kodlayici_ayar = kodlayici_ayar or ""
        self.sonuc = (None, None, None, 0.0, 0.0, 0.0)   # noktalar, karar, p, el_orani, fps, ms
        self.boru = self.giris = None
        self.kaynak = self.donustur = None
        self.hata = None
        self.kodlanan = 0
        self._dur = threading.Event()
        self._is = None

    def _boru_kur(self, W, H):
        if self.mux == "rtp":
            ag = (f"t. ! queue ! h264parse ! rtph264pay pt=96 config-interval=1 ! "
                  f"udpsink host={self.host} port={self.port} sync=false async=false ")
        else:   # SPS/PPS her anahtar karede: PC istediği an bağlanabilir, SDP gerekmez
            ag = (f"t. ! queue ! h264parse config-interval=-1 ! mpegtsmux alignment=7 ! "
                  f"udpsink host={self.host} port={self.port} sync=false async=false ")
        kayit = (f"t. ! queue ! h264parse ! mp4mux ! filesink location={self.kayit} " if self.kayit else "")
        metin = (f"appsrc name=giris is-live=true format=time do-timestamp=true "
                 f"caps=video/x-raw,format=NV12,width={W},height={H},framerate={self.fps}/1 ! "
                 f"queue leaky=downstream max-size-buffers=2 ! {self.kodlayici} {self.kodlayici_ayar} ! "
                 f"video/x-h264,stream-format=byte-stream ! tee name=t " + ag + kayit)
        self.boru = self.Gst.parse_launch(metin)
        self.giris = self.boru.get_by_name("giris")
        if self.boru.set_state(self.Gst.State.PLAYING) == self.Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"H.264 boru hattı başlatılamadı: {metin}")

    def _hata_var_mi(self):
        m = self.boru.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
        if m is None:
            return False
        hata, ayrinti = m.parse_error()
        self.hata = f"{hata.message} ({ayrinti})"
        print(f"UYARI: H.264 yayını durdu: {self.hata}", flush=True)
        return True

    def baslat(self, kaynak, donustur=lambda yuv: yuv):
        self.kaynak, self.donustur = kaynak, donustur
        self._is = threading.Thread(target=self._dongu, daemon=True)
        self._is.start()

    def _dongu(self):
        son, tampon = 0, None
        while not self._dur.is_set():
            try:
                sayac, yuv, _ = self.kaynak.son()
            except RuntimeError:
                return
            if yuv is None or sayac == son:
                time.sleep(0.003)
                continue
            son = sayac
            Y, U, V = self.donustur(yuv)
            h, w = Y.shape
            # Kodlayıcı satır adımı 64'ün katı olmalı (dolgu yok); yükseklik 16'nın katı. Fazlası siyah dolgu.
            W, H = -(-w // 64) * 64, -(-h // 16) * 16
            if tampon is None or tampon.shape != (H * 3 // 2, W):
                if self.boru is not None:
                    print("UYARI: kare boyutu değişti, H.264 yayını yeniden kuruluyor", flush=True)
                    self.boru.set_state(self.Gst.State.NULL)
                tampon = np.empty((H * 3 // 2, W), np.uint8)
                tampon[:H] = SIYAH[0]
                tampon[H:] = 128
                self._boru_kur(W, H)
                print(f"H.264 yayını: {w}x{h} (kodlanan {W}x{H}) -> {self.host}:{self.port} "
                      f"[{self.mux}, {self.kodlayici}]" + (f", kayıt {self.kayit}" if self.kayit else ""), flush=True)
            y = tampon[:H]
            uv = tampon[H:].reshape(H // 2, W // 2, 2)
            y[:h, :w] = Y
            uv[:h // 2, :w // 2, 0] = U
            uv[:h // 2, :w // 2, 1] = V
            try:
                ciz_nv12(y, uv, w, h, *self.sonuc)
            except Exception as e:  # noqa: BLE001  çizim hatası yayını durdurmasın (kare çizimsiz gider)
                if not self.hata:
                    self.hata = f"çizim: {e}"
                    print(f"UYARI: H.264 kare çizimi başarısız: {e}", flush=True)
            if self.giris.emit("push-buffer", self.Gst.Buffer.new_wrapped(tampon.tobytes())) != self.Gst.FlowReturn.OK:
                self._hata_var_mi()
                return
            self.kodlanan += 1
            if self.kodlanan % 30 == 0 and self._hata_var_mi():
                return

    def kapat(self):
        """Akışı bitirir; kayıt varsa EOS ile MP4'ün sonlandırılmasını bekler (yoksa dosya oynatılamaz)."""
        self._dur.set()
        if self._is is not None:
            self._is.join(2)
        if self.boru is None:
            return
        self.giris.emit("end-of-stream")
        self.boru.get_bus().timed_pop_filtered(5 * self.Gst.SECOND,
                                               self.Gst.MessageType.EOS | self.Gst.MessageType.ERROR)
        self.boru.set_state(self.Gst.State.NULL)
