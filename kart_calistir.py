"""
KARTTA (T3 Gemstone O1) çalışan işaret dili tanıma programı.

Zincir:  görüntü -> [4 MediaPipe modeli] -> vücut + el noktaları -> [işaret modeli] -> kelime
  - Modeller TIDL derleme dosyası varsa C7x'te, yoksa A53 işlemcide (ONNX Runtime) çalışır.
    Hangisinde çalıştığı başta yazılır.
  - Noktalardan modelin girdisi eğitimdekiyle BİREBİR aynı kodla hesaplanır (ozellik.py).

İki kullanım:
  1) Videolar (doğruluk + hız):   python3 kart_calistir.py ornek_videolar
       Klasör düzeni <klasör>/<kelime>/<video>.mp4: klasör adı doğru cevaptır.
  2) Kamera (canlı):              python3 kart_calistir.py /dev/video0      (ya da 0)
       Son 3 saniyeye bakıp saniyede ~4 kez tahmin yazar. Ctrl+C ile durur.

Sonunda her modelin ortalama süresi (ms), kare başına süre ve FPS yazılır; hepsi
sonuc_kart.txt dosyasına da kaydedilir. Bu dosyayı geri gönder.
"""
import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

KOK = Path(__file__).parent
# Kart ayarları (kart_zincir import edilmeden ÖNCE): uint8 girişli kart modelleri, TIDL varsa TIDL
os.environ.setdefault("KART_MODEL_DIR", str(KOK / "modeller" / "kart_u8"))
os.environ.setdefault("KART_TIDL_DIR", str(KOK / "tidl_kart"))

import cv2                      # noqa: E402
import numpy as np              # noqa: E402
import onnxruntime as ort       # noqa: E402

TIDL_VAR = "TIDLExecutionProvider" in ort.get_available_providers()
os.environ.setdefault("KART_SAGLAYICI", "tidl" if TIDL_VAR else "cpu")

import kart_zincir              # noqa: E402
from kart_zincir import KartZinciri   # noqa: E402
from ozellik import KARE_SAYISI, duzenle, hazirla   # noqa: E402

ESIK = 0.5                       # bundan az eminse kelime yazma
YOK = "isaret_yok"
cikti_satirlari = []


def yaz(s=""):
    print(s, flush=True)
    cikti_satirlari.append(s)


class IsaretModeli:
    def __init__(self, ad):
        yol = str(KOK / "modeller" / f"{ad}.onnx")
        art = Path(os.environ["KART_TIDL_DIR"]) / ad
        if os.environ["KART_SAGLAYICI"] == "tidl" and art.is_dir():
            self.o = ort.InferenceSession(yol, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                          provider_options=[kart_zincir._tidl_ayar(art), {}])
        else:
            self.o = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
        self.giris = self.o.get_inputs()[0].name
        kart_zincir.SURELER.setdefault(ad, [0.0, 0])
        self.ad = ad

    def __call__(self, kareler):
        """kareler: [(vucut, sol, sag), ...] -> olasılıklar"""
        d = {"vucut": np.stack([k[0] for k in kareler]), "sol": np.stack([k[1] for k in kareler]),
             "sag": np.stack([k[2] for k in kareler])}
        x = hazirla(duzenle(d), False, None).reshape(1, -1, 1, KARE_SAYISI).astype(np.float32)
        t = time.perf_counter()
        p = self.o.run(None, {self.giris: x})[0].reshape(-1)
        s = kart_zincir.SURELER[self.ad]
        s[0] += (time.perf_counter() - t) * 1000
        s[1] += 1
        e = np.exp(p - p.max())
        return e / e.sum()


def kareye_kirp(bgr):
    """Ortadan kare kesit (AUTSL videoları kare; eğitimdekiyle aynı oran)."""
    h, w = bgr.shape[:2]
    k = min(h, w)
    return bgr[(h - k) // 2:(h - k) // 2 + k, (w - k) // 2:(w - k) // 2 + k]


def hiz_raporu(kare_sayisi, zincir_ms):
    yaz("\n---- HIZ ----")
    for ad, (top, n) in kart_zincir.SURELER.items():
        if n:
            yaz(f"  {ad:26s} {top / n:7.2f} ms  ({n} çağrı)")
    if kare_sayisi:
        ort_ms = zincir_ms / kare_sayisi
        yaz(f"  kare başına zincir (kırpma + modeller + hesap): {ort_ms:.1f} ms  ->  {1000 / ort_ms:.1f} FPS")


def videolar(klasor, kelimeler, model, zincir, sinir):
    yollar = [(k.name, v) for k in sorted(Path(klasor).iterdir()) if k.is_dir() for v in sorted(k.glob("*.mp4"))]
    yollar = yollar[:sinir] if sinir else yollar
    yaz(f"{len(yollar)} video")
    dogru = kare_say = 0
    zincir_ms = 0.0
    for gercek, v in yollar:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        zincir.sifirla()
        kareler = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = time.perf_counter()
            rgb = cv2.cvtColor(kareye_kirp(bgr), cv2.COLOR_BGR2RGB)
            kareler.append(zincir(rgb, len(kareler) / fps))
            zincir_ms += (time.perf_counter() - t) * 1000
        cap.release()
        kare_say += len(kareler)
        p = model(kareler)
        tahmin = kelimeler[int(p.argmax())]
        dogru += tahmin == gercek
        yaz(f"{'✓' if tahmin == gercek else '✗'} {gercek}/{v.name}: {tahmin} (%{100 * p.max():.0f})")
    yaz(f"\nDOĞRULUK: {dogru}/{len(yollar)}")
    hiz_raporu(kare_say, zincir_ms)


def kamera(kaynak, kelimeler, model, zincir, pencere):
    cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak)
    if not cap.isOpened():
        raise SystemExit(f"kamera açılamadı: {kaynak}")
    tampon = deque()
    t0 = time.perf_counter()
    son = 0.0
    kare_say = 0
    zincir_ms = 0.0
    yaz("Kamera açık. Durdurmak için Ctrl+C")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            simdi = time.perf_counter() - t0
            t = time.perf_counter()
            n = zincir(cv2.cvtColor(kareye_kirp(bgr), cv2.COLOR_BGR2RGB), simdi)
            zincir_ms += (time.perf_counter() - t) * 1000
            kare_say += 1
            tampon.append((simdi, n))
            while tampon and simdi - tampon[0][0] > pencere:
                tampon.popleft()
            if simdi - son > 0.25 and len(tampon) >= 8:
                son = simdi
                p = model([k for _, k in tampon])
                i = int(p.argmax())
                k = kelimeler[i]
                goster = "-" if k == YOK or p[i] < ESIK else k.upper()
                print(f"\r{simdi:6.1f} s  {goster:14s} ({k} %{100 * p[i]:3.0f})   "
                      f"{kare_say / simdi:4.1f} FPS   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    cap.release()
    hiz_raporu(kare_say, zincir_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak", help="video klasörü ya da kamera (/dev/video0 veya 0)")
    ap.add_argument("--model", default="isaret_v2")
    ap.add_argument("--kelimeler", default=None, help="varsayılan: kelimeler_<model>.txt ya da kelimeler.txt")
    ap.add_argument("--sinir", type=int, default=0, help="en fazla bu kadar video")
    ap.add_argument("--pencere", type=float, default=3.0)
    arg = ap.parse_args()

    kf = Path(arg.kelimeler) if arg.kelimeler else KOK / f"kelimeler_{arg.model}.txt"
    if not kf.exists():
        kf = KOK / "kelimeler.txt"
    kelimeler = kf.read_text(encoding="utf-8").split()

    yaz(f"ONNX Runtime sağlayıcıları: {ort.get_available_providers()}")
    zincir = KartZinciri()
    model = IsaretModeli(arg.model)
    for ad, m in (("pose_detector", zincir.bulucu.o), ("pose_landmarks_detector", zincir.vucut.o),
                  ("hand_roi_refinement", zincir.el.duzeltici), ("hand_landmarks_detector", zincir.el.el),
                  (arg.model, model.o)):
        yaz(f"  {ad:26s} -> {m.get_providers()[0]}")
    yaz(f"Kelimeler ({len(kelimeler)}): {' '.join(kelimeler)}\n")

    try:
        if Path(arg.kaynak).is_dir():
            videolar(arg.kaynak, kelimeler, model, zincir, arg.sinir)
        else:
            kamera(arg.kaynak, kelimeler, model, zincir, arg.pencere)
    finally:
        (KOK / "sonuc_kart.txt").write_text("\n".join(cikti_satirlari), encoding="utf-8")
        print(f"\nSonuç yazıldı: {KOK / 'sonuc_kart.txt'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
