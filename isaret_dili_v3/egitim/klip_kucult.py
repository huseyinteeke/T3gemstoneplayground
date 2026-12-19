# klip_kucult.py — test kliplerini modelin giriş boyutuna küçültür (uzun kenar 512: 16:9 -> 512x288), sessiz H.264 yazar.
# Kullanım:  python egitim/klip_kucult.py <giriş: <kelime>/<video>> <çıkış klasörü> [--crf 12]
# Küçültme, tanıyıcının kendi ölçeklemesiyle (ortak.nv12_olcekle: VPAC MSC taklidi) yapılır; küçülen klip tanırken
# yeniden ölçeklenmez. Her kare, zaman damgası ve renk bilgisi korunur. Zaten 512 olan klip olduğu gibi kopyalanır.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import yollar  # noqa: F401,E402
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor

import av
import numpy as np

import ortak


def kucult(is_):
    """Dönüş: (ad, kare sayısı, sıkıştırmanın Y düzlemindeki PSNR'ı, komşusu seçilen kare sayısı).
    Çıktı, girişle kare kare karşılaştırılır."""
    giris, cikis, crf = is_
    cikis.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(giris)) as g:
        a = g.streams.video[0]
        sure, kareler = {}, []
        for paket in g.demux(a):
            sure[paket.pts] = paket.duration           # değişken kare hızlı kliplerde ortalama FPS aynı kalsın
            kareler += [(k.pts, ortak._duzlemler(k)) for k in paket.decode()]
        gh, gw = kareler[0][1][0].shape
        pw, ph = ortak.poz_boyutu(gw, gh)
        if (pw, ph) == (gw, gh):
            shutil.copyfile(giris, cikis)
            return str(cikis), len(kareler), float("inf"), 0
        fps, taban, baglam = a.average_rate, a.time_base, a.codec_context
        renk = {n: getattr(baglam, n) for n in ("color_range", "colorspace", "color_primaries", "color_trc")}
    with av.open(str(cikis), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = pw, ph, "yuv420p"
        s.time_base = s.codec_context.time_base = taban
        for n, d in renk.items():
            setattr(s.codec_context, n, d)
        s.options = {"crf": str(crf), "preset": "slow", "bf": "0"}
        s.codec_context.thread_count = 1
        beklenen = []

        def yaz(paketler):
            for p in paketler:
                if sure.get(p.pts):
                    p.duration = sure[p.pts]
                c.mux(p)

        for pts, yuv in kareler:
            y, uv = ortak.nv12_olcekle(yuv, (0, 0, gw // 2 * 2, gh // 2 * 2), pw, ph)
            beklenen.append(y)
            k = av.VideoFrame(pw, ph, "yuv420p")
            for d, p in zip(k.planes, (y, uv[..., 0], uv[..., 1])):
                tampon = np.zeros((d.height, d.line_size), np.uint8)
                tampon[:p.shape[0], :p.shape[1]] = p
                d.update(tampon.tobytes())
            k.pts, k.time_base = pts, taban
            for n in ("color_range", "colorspace"):
                setattr(k, n, renk[n])
            yaz(s.encode(k))
        yaz(s.encode())
    with av.open(str(cikis)) as c:
        okunan = [ortak._duzlemler(k)[0] for k in c.decode(c.streams.video[0])]
        yeni_fps = c.streams.video[0].average_rate
    if len(okunan) != len(beklenen):
        raise RuntimeError(f"{cikis}: {len(beklenen)} kare yazıldı, {len(okunan)} okundu")
    sec = [ortak.secilecek_kareler(len(okunan), float(f)) for f in (fps, yeni_fps)]
    kayan = sum(x != z for x, z in zip(*sec))          # yuvarlama sınırında komşu kare seçilebilir; fazlası hata
    if len(sec[0]) != len(sec[1]) or max(abs(x - z) for x, z in zip(*sec)) > 1:
        raise RuntimeError(f"{cikis}: 15 FPS kare seçimi değişti (fps {float(fps):.3f} -> {float(yeni_fps):.3f})")
    hata = np.mean([np.mean((x.astype(np.float32) - z) ** 2) for x, z in zip(beklenen, okunan)])
    return str(cikis), len(okunan), float(10 * np.log10(255 ** 2 / max(hata, 1e-9))), kayan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("giris", type=_Path)
    ap.add_argument("cikis", type=_Path)
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--is", dest="isci", type=int, default=8)
    a = ap.parse_args()
    isler = [(f, (a.cikis / f.relative_to(a.giris)).with_suffix(".mp4"), a.crf)
             for f in sorted(a.giris.glob("*/*")) if f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm")]
    if not isler:
        raise SystemExit(f"{a.giris}: <kelime>/<video> bulunamadı")
    with ProcessPoolExecutor(a.isci) as e:
        r = list(e.map(kucult, isler))
    p = [x[2] for x in r]
    print(f"{len(r)} klip, {sum(x[1] for x in r)} kare; PSNR en düşük {min(p):.1f}, ortanca {np.median(p):.1f} dB; "
          f"komşu kare seçilen {sum(x[3] for x in r)}; "
          f"{sum(i[1].stat().st_size for i in isler) / 2**20:.0f} MB")
