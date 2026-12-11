# mp_cikar.py — el üst sınır deneyi, referans el noktaları: MediaPipe Hands (Python solutions, model_complexity=1,
# video kipi = kendi avuç bulucusu + takibi, tam çözünürlük RGB) ile her klibin aynı 15 FPS karelerindeki eller.
# Noktalar bizim özellik biçimimize çevrilir ve kaynak özellik dosyasının (ozellik_cikar.py çıktısı) bütün
# anahtarlarına "el_mp_*" olarak eklenip yeni klasöre yazılır; egit.py bunu el="mp" türü olarak okur:
#   el_mp_noktalar [T, 2, 21, 3]  224'lük kırpmanın pikselinde (q90 kırpması; ortak.el_ozelligi aynen uygulanır)
#   el_mp_var [T, 2] (el bulunduysa 1, yoksa 0), el_mp_fark [T, 2], el_mp_kutu [T, 2, 4]
# Kırpma: MediaPipe noktalarından el_bulucu.noktalardan_kutu (kartın takip kırpmasıyla aynı kural), yani
# ölçek ve yön normalizasyonu bizim yolumuzla aynı; sol/sağ: el_bulucu.eslestir (iskeletin bileklerine en yakın).
# Kullanım (mediapipe 0.10.21 ortamı):
#   python deneyler/el_ust_sinir/mp_cikar.py <kaynak özellik> <çıktı> [--video autsl] [--bozulma yok]
#          [--parca i/n] [--yalniz-test]
import argparse
import glob
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, KOK)
import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, egitim/, ...) içe aktarma yoluna ekler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bozulma            # noqa: E402
import el_bulucu          # noqa: E402
import ortak              # noqa: E402
from ortak import EL      # noqa: E402


def giriste_to_kirpma(kutu, xy):
    """ortak.el_noktalari_giriste'nin tersi: 640'lık girişteki noktalar -> q90 kırpmasının pikseli; ve fark."""
    cx, cy, kenar, aci = kutu
    adim = np.deg2rad(ortak.EL_DONUS)
    tq = np.round(aci / adim) * adim
    k = int(np.round(tq / (np.pi / 2))) % 4
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    R = np.array([[c, -s], [s, c]], np.float64) * (kenar / EL)
    t = np.array([cx, cy]) - R @ np.array([EL / 2 - 0.5, EL / 2 - 0.5])
    uv = (np.asarray(xy, np.float64) - t) @ np.linalg.inv(R).T
    return uv, float(aci - tq)


def klip_isle(hands, kareler, k640, var):
    T = len(kareler)
    d = dict(el_mp_noktalar=np.zeros((T, 2, 21, 3), np.float32), el_mp_var=np.zeros((T, 2), np.float32),
             el_mp_fark=np.zeros((T, 2), np.float32), el_mp_kutu=np.full((T, 2, 4), np.nan, np.float32),
             el_mp_sayi=np.zeros(T, np.int16))
    for t, (Y, U, V) in enumerate(kareler):
        gh, gw = Y.shape
        olcek = ortak.ICERIK / max(gw, gh)           # iskelet girişi: uzun kenar 512 (AUTSL'de 1)
        i420 = np.concatenate([Y.ravel(), U.ravel(), V.ravel()]).reshape(gh * 3 // 2, gw)
        rgb = cv2.cvtColor(i420, cv2.COLOR_YUV2RGB_I420)
        r = hands.process(rgb)
        if not r.multi_hand_landmarks:
            continue
        eller = []
        for lm, el_tur in zip(r.multi_hand_landmarks, r.multi_handedness):
            p = np.array([[q.x * gw * olcek, q.y * gh * olcek, q.z * gw * olcek] for q in lm.landmark])
            eller.append((el_tur.classification[0].score, p))
        eller.sort(key=lambda e: -e[0])
        d["el_mp_sayi"][t] = len(eller)
        kutular = [el_bulucu.noktalardan_kutu(p[:, :2]) for _, p in eller[:2]]
        if len(kutular) == 2 and el_bulucu._cakisir(kutular[0], kutular[1]):
            kutular, eller = kutular[:1], eller[:1]
        nok = k640[t] if var[t] else None
        atama = el_bulucu.eslestir(kutular, [p[0, :2] for _, p in eller], nok)
        for e, kutu in enumerate(atama):
            if kutu is None:
                continue
            p = eller[kutular.index(kutu)][1]
            uv, fark = giriste_to_kirpma(kutu, p[:, :2])
            d["el_mp_noktalar"][t, e, :, :2] = uv
            d["el_mp_noktalar"][t, e, :, 2] = p[:, 2] / (kutu[2] / EL)
            d["el_mp_var"][t, e] = 1.0
            d["el_mp_fark"][t, e] = fark
            d["el_mp_kutu"][t, e] = kutu
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak")
    ap.add_argument("cikti")
    ap.add_argument("--video", default=os.path.join(KOK, "autsl"))
    ap.add_argument("--bozulma", default="yok", choices=bozulma.TURLER)
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--yalniz-test", action="store_true")
    a = ap.parse_args()
    i, n = map(int, a.parca.split("/"))
    os.makedirs(a.cikti, exist_ok=True)
    dosyalar = sorted(f for f in glob.glob(os.path.join(a.kaynak, "*.npz")) if not f.endswith(".part.npz"))
    if a.yalniz_test:
        dosyalar = [f for f in dosyalar if os.path.basename(f).startswith("test__")]
    dosyalar = dosyalar[i::n]
    bas, kare_say = time.time(), 0
    for j, f in enumerate(dosyalar):
        hedef = os.path.join(a.cikti, os.path.basename(f))
        if os.path.exists(hedef):
            continue
        k = dict(np.load(f))
        bolum, klip = str(k["bolum"]), str(k["klip"])
        kareler, _ = bozulma.kareler(os.path.join(a.video, bolum, klip + "_color.mp4"), a.bozulma, klip)
        assert len(kareler) == len(k["var"]), (f, len(kareler), len(k["var"]))
        # her klip için yeni Hands: takip klipler arasında taşınmaz (bizim yolumuzda da klip başında sıfırlanır)
        with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
            k.update(klip_isle(hands, kareler, k["k640"], k["var"]))
        np.savez_compressed(hedef + ".part.npz", **k)
        os.replace(hedef + ".part.npz", hedef)
        kare_say += len(kareler)
        if (j + 1) % 50 == 0 or j + 1 == len(dosyalar):
            print(f"[{i}/{n}] {j + 1}/{len(dosyalar)}  {kare_say / (time.time() - bas):.1f} kare/s", flush=True)


if __name__ == "__main__":
    main()
