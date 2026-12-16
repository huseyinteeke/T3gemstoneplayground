# bozulma.py — el üst sınır deneyi: klip kareleri (ozellik_cikar.py ile aynı 15 FPS seçimi) ve kartın loş odadaki
# kamerasına benzer bozulmalar. Kareler (Y, U, V) uint8 düzlemleri (ortak.yuv_kareleri biçimi).
#   yok       bozulmasız (ortak.yuv_kareleri ile birebir aynı kareler)
#   gurultu   sensör gürültüsü: Y'ye σ=10, U/V'ye σ=5 gri seviye Gauss (yüksek kazanç)
#   bulanik   ~33 ms hareket bulanıklığı: 30 FPS kaynakta seçilen kare ile bir sonrakinin ortalaması
#   karanlik  parlaklık %50 (Y 16 tabanına göre yarıya; renk doygunluğu da yarıya)
#   hepsi     karanlik + bulanik + gurultu (loş oda, yüksek kazanç, uzun pozlama)
#   karma     eğitim için klibe özgü rastgele karışım (tek ortama göre ayarlanmasın diye değişken şiddet): olasılık
#             0,6 gürültü σ ~ U(3, 12), 0,4 bulanıklık, 0,5 parlaklık ~ U(0,5, 1); hiçbiri seçilmezse gürültü σ ~ U(3, 8)
# Gürültü klibe özgü tohumludur (klip adının crc32'si): aynı klip her çıkarıcıda aynı bozulur.
import zlib

import numpy as np

import ortak

TURLER = ("yok", "gurultu", "bulanik", "karanlik", "hepsi", "karma")


def _tum_kareler(yol):
    """Videonun bütün kareleri (düzlemler) ve fps."""
    import av
    with av.open(str(yol)) as kap:
        akis = kap.streams.video[0]
        akis.thread_type = "AUTO"
        fps = float(akis.average_rate or akis.guessed_rate or 30)
        return [ortak._duzlemler(k) for k in kap.decode(akis)], fps


def kareler(yol, tur="yok", klip=""):
    """15 FPS (ortak.OZELLIK_FPS) kareler, istenen bozulmayla. Dönüş: (kareler, fps)."""
    if tur == "yok":
        return ortak.yuv_kareleri(yol, ortak.OZELLIK_FPS)
    assert tur in TURLER, tur
    hepsi, fps = _tum_kareler(yol)
    sec = ortak.secilecek_kareler(len(hepsi), fps, ortak.OZELLIK_FPS)
    rng = np.random.default_rng(zlib.crc32(klip.encode()))
    sigma, bul, parlak = 10.0, tur in ("bulanik", "hepsi"), 0.5 if tur in ("karanlik", "hepsi") else 1.0
    gur = tur in ("gurultu", "hepsi")
    if tur == "karma":
        gur, bul = rng.random() < 0.6, rng.random() < 0.4
        parlak = rng.uniform(0.5, 1.0) if rng.random() < 0.5 else 1.0
        sigma = rng.uniform(3, 12)
        if not (gur or bul or parlak < 1):
            gur, sigma = True, rng.uniform(3, 8)
    cikti = []
    for i in sec:
        d = [a.astype(np.float32) for a in hepsi[i]]
        if bul:
            j = min(i + 1, len(hepsi) - 1)
            d = [(a + b.astype(np.float32)) / 2 for a, b in zip(d, hepsi[j])]
        if parlak < 1:
            d[0] = 16 + parlak * (d[0] - 16)
            d[1] = 128 + parlak * (d[1] - 128)
            d[2] = 128 + parlak * (d[2] - 128)
        if gur:
            d[0] = d[0] + rng.normal(0, sigma, d[0].shape)
            d[1] = d[1] + rng.normal(0, sigma / 2, d[1].shape)
            d[2] = d[2] + rng.normal(0, sigma / 2, d[2].shape)
        cikti.append(tuple(np.clip(np.round(a), 0, 255).astype(np.uint8) for a in d))
    return cikti, fps
