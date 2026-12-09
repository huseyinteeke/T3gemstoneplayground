"""
Noktalardan modelin girdisini hesaplayan kod (SADECE numpy).

egit.py'den ayrıldı, çünkü kartta PyTorch yok: kartta çalışan program (kart_calistir.py)
eğitimdekiyle BİREBİR aynı hesabı bu dosyadan kullanır.
"""
import numpy as np

KARE_SAYISI = 32      # her video bu kadar kareye getirilir
BOSLUK_MAX = 10       # bu kadar kareye kadar el boşlukları doldurulur

# Kullanılan vücut noktaları (MediaPipe pose numaraları):
# 0 burun | 11,12 omuz | 13,14 dirsek | 15,16 bilek |
# 17,18 serçe | 19,20 işaret | 21,22 başparmak   (tek=sol, çift=sağ)
VUCUT = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
# Aynalamada sol ve sağ noktalar yer değiştirir:
AYNA = [VUCUT.index(i) for i in [0, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21]]
OZELLIK = len(VUCUT) * 2 + 2 * 21 * 3 + 2   # 26 + 126 + 2 = 154


# ----------------------------------------------------------------- düzenleme
def bosluk_doldur(el):
    """el: (T,21,3), boş kareler NaN. Kısa iç boşlukları doğrusal doldurur."""
    var = ~np.isnan(el[:, 0, 0])
    idx = np.where(var)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= BOSLUK_MAX + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                el[t] = (1 - w) * el[a] + w * el[b]
            var[a + 1:b] = True
    return el, var


def duzenle(d):
    """Bir .npz'yi (vucut (T,13,2), el (T,2,21,3), var (T,2)) haline getirir."""
    v = d["vucut"][:, :, :2].copy()
    bos = np.isnan(v[:, 0, 0])
    if bos.all():
        v[:] = 0
    elif bos.any():                      # vücut nadiren kaybolur: en yakın kareyle doldur
        idx = np.where(~bos)[0]
        for t in np.where(bos)[0]:
            v[t] = v[idx[np.abs(idx - t).argmin()]]

    orta = np.median((v[:, 11] + v[:, 12]) / 2, axis=0)
    olcek = np.median(np.linalg.norm(v[:, 11] - v[:, 12], axis=1))
    olcek = olcek if olcek > 1e-3 else 1.0
    vucut = (v[:, VUCUT] - orta) / olcek

    eller, varlar = [], []
    for ad in ("sol", "sag"):
        el, var = bosluk_doldur(d[ad].copy())
        el = el - el[:, :1]                                   # bilek (0,0,0)
        boy = np.linalg.norm(el[:, 9, :2], axis=1)            # bilek -> orta parmak kökü
        el = el / np.where(boy > 1e-4, boy, 1.0)[:, None, None]
        el[~var] = 0
        eller.append(np.nan_to_num(el))
        varlar.append(var)
    return (vucut.astype(np.float32),
            np.stack(eller, 1).astype(np.float32),
            np.stack(varlar, 1).astype(np.float32))


# ------------------------------------------------------- çeşitlendirme + paket
def dondur(xy, aci):
    c, s = np.cos(aci), np.sin(aci)
    return xy @ np.array([[c, -s], [s, c]], dtype=np.float32).T


def hazirla(ornek, egitim, rng):
    vucut, el, var = ornek
    T = len(vucut)

    if egitim:                                         # zamanda kırpma = hız farkı
        oran = rng.uniform(0.8, 1.0)
        uzun = max(2, int(T * oran))
        bas = rng.integers(0, T - uzun + 1)
        sec = bas + np.linspace(0, uzun - 1, KARE_SAYISI).round().astype(int)
    else:
        sec = np.linspace(0, T - 1, KARE_SAYISI).round().astype(int)
    vucut, el, var = vucut[sec].copy(), el[sec].copy(), var[sec].copy()

    if egitim:
        if rng.random() < 0.5:                         # ayna: sol el <-> sağ el
            vucut[..., 0] *= -1
            vucut = vucut[:, AYNA]
            el = el[:, ::-1].copy()
            el[..., 0] *= -1
            var = var[:, ::-1].copy()
        vucut = dondur(vucut, rng.uniform(-0.17, 0.17)) * rng.uniform(0.9, 1.1)
        vucut += rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
        vucut += rng.normal(0, 0.01, vucut.shape).astype(np.float32)
        for h in range(2):
            el[:, h, :, :2] = dondur(el[:, h, :, :2], rng.uniform(-0.17, 0.17))
        el += rng.normal(0, 0.02, el.shape).astype(np.float32) * var[:, :, None, None]

    x = np.concatenate([vucut.reshape(KARE_SAYISI, -1),
                        el.reshape(KARE_SAYISI, -1), var], axis=1)
    return x.T.astype(np.float32)                      # (OZELLIK, KARE_SAYISI)


