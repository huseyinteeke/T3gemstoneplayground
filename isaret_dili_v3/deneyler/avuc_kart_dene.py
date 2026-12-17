# avuc_kart_dene.py — avuç bulucunun bir derlemesini kartta tek başına dener: C7x_2'de açılıyor mu, ilk çağrı dönüyor
# mu, süresi ne kadar, çıktısı float modelle (A53'te, ONNX Runtime) ne kadar aynı. Canlı uygulamayı ve öbür modelleri
# yüklemez; böylece takılan bir derleme yalnız bu deneyi etkiler.
#
#   sudo python3 deneyler/avuc_kart_dene.py VIDEO [--artifacts artifacts_16/avuc_d] [--onnx onnx/avuc_d.onnx] [--kare 10]
#
# Birden çok derleme (ör. WSL'den gelen avuc_a, avuc_b, ...) tek tek, her biri ayrı çalıştırmada denenir. İlk çağrı
# 60 saniyede dönmezse betik uyarı yazar ama süreci öldürmez: takılan C7x yalnız kartı fişten çekip açınca düzelir
# (kill -9 durumu daha da kötüleştirebilir). O zaman Ctrl+C, kartı fişten çek, sonraki derlemeye geç.
# Video yüz içerebilir; yalnız sayılar yazılır, görüntü kaydedilmez.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass

import argparse
import os
import threading
import time

import numpy as np

import el_bulucu as eb
import ortak
from avuc_hazirla import avuc_ham
from tanima import AVUC_BOYUT, oturum


def sirala(cikti):
    return tuple(sorted(cikti, key=lambda x: AVUC_BOYUT[np.asarray(x).size]))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return k / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k, 1e-9)


def main():
    ap = argparse.ArgumentParser(description="avuç bulucunun bir derlemesini kartta tek başına dener")
    ap.add_argument("video")
    ap.add_argument("--artifacts", default="artifacts_16/avuc_d", help="denenecek derleme klasörü")
    ap.add_argument("--onnx", default="onnx/avuc_d.onnx", help="derlemenin ONNX'i (float karşılaştırma da bununla)")
    ap.add_argument("--kare", type=int, default=10, help="videodan eşit aralıklı kaç kare")
    ap.add_argument("--float-yok", action="store_true", help="float karşılaştırmayı atla (yalnız açılış ve süre)")
    ap.add_argument("--iz", metavar="KLASOR", help="UYARI: Edge AI 11.0 kartında C7x_2 bu kipte takıldı (11 Aralık; fişten çekmek gerekti), kullanmayın. Katman izi: yalnız ilk seçilen kareyi debug_level 3 ile çalıştırır; "
                    "girişi (giris.npz) ve TIDL'in katman çıktılarını (/tmp/tidl_trace*) KLASOR'e kopyalar. PC'deki "
                    "emülasyonla aynı karede katman katman karşılaştırıp ilk ayrışan katmanı bulmak için")
    a = ap.parse_args()
    if a.iz:
        a.kare, a.float_yok = 1, True

    kareler, _ = ortak.yuv_kareleri(a.video)
    if not kareler:
        raise SystemExit(f"{a.video}: kare okunamadı")
    sec = np.linspace(0, len(kareler) - 1, min(a.kare, len(kareler))).round().astype(int)
    if a.iz:   # en çok el içeren kare yerine videonun ortası: işaret çoğunlukla orada
        sec = np.array([len(kareler) // 2])
    girdiler = [ortak.poz_girisi(kareler[i])[:2] for i in sec]
    if a.iz:
        import glob
        import shutil
        for f in glob.glob("/tmp/tidl_trace*"):
            os.remove(f)

    ref = None if a.float_yok else oturum(a.onnx, None)
    if (ref or oturum(a.onnx, None)).get_inputs()[0].shape[-1] == 192:     # avuc_d: küçültme modelin dışında
        girdiler = [eb.avuc_girisi_192(Y, UV) for Y, UV in girdiler]
        print("Giriş 192x192: küçültme A53'te (el_bulucu.avuc_girisi_192)", flush=True)
    print(f"Derleme: {a.artifacts}  (net başlığı: ", end="")
    with open(os.path.join(a.artifacts, "subgraph_0_tidl_net.bin"), "rb") as f:
        print(f.read(4).hex(" "), "; 29 04 25 20 olmalı)", flush=True)
    t = time.perf_counter()
    s = oturum(a.onnx, a.artifacts, cekirdek=2, debug_level=3 if a.iz else 0)
    print(f"Açıldı: {time.perf_counter() - t:.1f} s. İlk çağrı...", flush=True)

    bekci = threading.Timer(60, lambda: print(
        "\nUYARI: ilk çağrı 60 s'dir dönmedi: bu derleme kartta TAKILIYOR. Ctrl+C, sonra kartı fişten çekip aç "
        "(kill -9 kullanma).", flush=True))
    bekci.daemon = True
    bekci.start()
    sureler, satirlar = [], []
    try:
        for j, (Y, UV) in enumerate(girdiler):
            t = time.perf_counter()
            c = sirala(s.run(None, {"y": Y, "uv": UV}))
            sureler.append((time.perf_counter() - t) * 1000)
            if j == 0:
                bekci.cancel()
                print(f"İlk çağrı döndü: {sureler[0]:.1f} ms", flush=True)
            kutu, skor = avuc_ham(c)
            tc = eb.coz(kutu, skor)
            if ref is None:
                satirlar.append(f"  kare {sec[j]:4d}: {len(tc)} avuç, en yüksek skor {eb.TANI['en_yuksek']:.2f}")
                continue
            r = sirala(ref.run(None, {"y": Y, "uv": UV}))
            rk, rs = avuc_ham(r)
            ilgili = rs > -2.2                    # float'ta skoru 0,1'in üstündeki çapalar (logit); gerisi önemsiz
            fark = float(np.abs(skor - rs)[ilgili].max()) if ilgili.any() else 0.0
            tr = eb.coz(rk, rs)
            eslesme = [max((iou(x[1], y[1]) for y in tc), default=0.0) for x in tr]
            satirlar.append(f"  kare {sec[j]:4d}: float {len(tr)} avuç, kart {len(tc)} avuç; float avuçlarının karttaki "
                            f"en iyi IoU'su {', '.join(f'{v:.2f}' for v in eslesme) or '-'}; skor > 0,1 olan çapalarda logit farkı en çok {fark:.2f}")
    except KeyboardInterrupt:
        print("\nDurduruldu.")
    finally:
        bekci.cancel()
    print("\n".join(satirlar))
    if len(sureler) > 1:
        print(f"Süre (ilk çağrı hariç): ortalama {np.mean(sureler[1:]):.1f} ms, en çok {np.max(sureler[1:]):.1f} ms "
              f"({len(sureler) - 1} kare, C7x_2, kopyalama dahil)")
    del s
    if a.iz:
        os.makedirs(a.iz, exist_ok=True)
        np.savez(os.path.join(a.iz, "giris.npz"), y=girdiler[0][0], uv=girdiler[0][1], kare=sec[0])
        izler = glob.glob("/tmp/tidl_trace*")
        for f in izler:
            shutil.move(f, a.iz)
        print(f"Katman izi: {len(izler)} dosya + giris.npz -> {a.iz} (kare {sec[0]})")


if __name__ == "__main__":
    main()
