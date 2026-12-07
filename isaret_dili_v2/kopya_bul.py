# Klipler arasında aynı videodan gelenleri bulur: her örnek kare için 64 bit DCT özeti (pHash),
# A'nın karelerinin çoğu B'de çok yakın bir kare buluyorsa A ile B aynı kaynaktan.
# Kullanım:  python kopya_bul.py veri ../pilot/wlasl_pilot   -> kopyalar.json (egit.py bunu okur)
# Ayrılmış test kliplerinin eğitimdeki kopyaları haric.json'a yazıldı (eğitime de teste de alınmaz).
import sys, glob, csv, os, cv2, numpy as np, itertools, json
def ozetler(yol, adim=4):
    cap = cv2.VideoCapture(yol); h = []; i = 0
    while True:
        ok, k = cap.read()
        if not ok: break
        if i % adim == 0:
            g = cv2.cvtColor(k, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            d = cv2.dct(g)[:8, :8].ravel()
            h.append(np.packbits(d > np.median(d[1:])))
        i += 1
    return np.array(h, dtype=np.uint8)
yeni = sys.argv[1]; eski = sys.argv[2]
klipler = []
for s in csv.DictReader(open(f"{yeni}/etiketler.csv")):
    klipler.append((s["dosya"], s["kelime"], s["kaynak"] + ":" + s["bolum"], f"{yeni}/{s['dosya']}"))
for p in sorted(glob.glob(f"{eski}/*/*.mp4")):
    klipler.append(("eski72/" + "/".join(p.split("/")[-2:]), p.split("/")[-2], "eski72", p))
H = [ozetler(k[3]) for k in klipler]
bit = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
def mesafe(a, b):  # [na,8] [nb,8] -> [na,nb]
    return bit[a[:, None, :] ^ b[None, :, :]].sum(-1)
cift = []
for i, j in itertools.combinations(range(len(klipler)), 2):
    if klipler[i][1] != klipler[j][1]: continue          # yalnız aynı kelime
    if len(H[i]) == 0 or len(H[j]) == 0: continue
    m = mesafe(H[i], H[j])
    oran = max((m.min(1) <= 6).mean(), (m.min(0) <= 6).mean())
    if oran >= 0.5: cift.append((klipler[i][0], klipler[i][2], klipler[j][0], klipler[j][2], round(float(oran), 2)))
for c in cift: print(c)
json.dump(cift, open("kopyalar.json", "w"), indent=1)
print("cift sayisi", len(cift))
