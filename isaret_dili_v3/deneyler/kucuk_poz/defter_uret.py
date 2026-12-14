"""Colab defterini üretir: python3 defter_uret.py  ->  aynı klasörde isaret_dili_kucuk_poz_deneyi.ipynb."""
import json
from pathlib import Path

H = []


def md(s):
    H.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def kod(s):
    H.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": s.strip("\n").splitlines(True)})


md("""
# Küçük iskelet modeli deneyi (T3 Gemstone işaret dili)

**Soru:** kartta iskelet modeli kare başına ~43 ms sürüyor. TI'ın `yoloxpose_tiny_lite` (416×416) modeline geçersek
doğruluk ne olur?

**Yöntem:** iki iskelet modeliyle (bizimki `yolox_s_pose` 640 ve küçük 416) **aynı klipler, aynı yol**
(el kutusu: takip + iskelet, kartın varsayılanı `iskt`), aynı zaman modeli ayarı (S6b) ile ayrı ayrı özellik
çıkarılıp eğitilir. AUTSL'in test bölümü (6 işaretçi) eğitime girmez.

**Gizlilik:** AUTSL videoları yalnız bu oturumun diskinde durur; Drive'a ve git'e yazılmaz (yalnız akademik kullanım).

**Önceki eleme testi (CPU, 923 kare):** küçük model kişiyi her karede buldu; büyük modele göre fark (omuz
genişliğine oranla, ortanca): omuz 0,044, dirsek 0,061, bilek 0,076; bileklerin %6,7'sinde fark > 0,25.
CPU'da kare başına 639 ms yerine 179 ms.

**Çalıştırma:** *Çalışma zamanı > Tümünü çalıştır* (GPU: L4). Yarıda kalırsa aynı komut kaldığı yerden sürer.
""")

md("## 1. Kurulum\nDepo (herkese açık dal) ve paketler.")
kod("""
!nvidia-smi -L; nproc; df -h /content | tail -1
%cd /content
![ -d pg ] || git clone -q --depth 1 -b canli-v3-kart https://github.com/huseyinteeke/T3gemstoneplayground.git pg
!pip -q uninstall -y onnxruntime
!pip -q install av onnx onnxruntime-gpu
!wget -q -nc -O tiny.onnx https://software-dl.ti.com/jacinto7/esd/modelzoo/11_00_00/models/vision/keypoint/coco/edgeai-mmpose/yoloxpose_tiny_lite_416x416_20240808_model.onnx
!ls -l tiny.onnx
""")

md("""## 2. Veri
`egitim/autsl_indir.py` ile aynı klip seçimi (19 kelime + "işaret yok", tohum 0), kaynak HuggingFace
`aipieces/AUTSL`. Parçalar (zip) tek tek iner, seçilen videolar çıkarılır, parça silinir.""")
kod(r'''
%%writefile /content/veri.py
import concurrent.futures as cf, csv, io, json, os, random, subprocess, sys, urllib.request, zipfile
sys.path.insert(0, "/content/pg/isaret_dili_v3/egitim")
from autsl_indir import KELIMELER, OLUMSUZ, CIKARILAN
HF = "https://huggingface.co/datasets/aipieces/AUTSL"
OUT = "/content/autsl"

def metin(ad):
    return urllib.request.urlopen(f"{HF}/resolve/main/{ad}", timeout=120).read().decode("utf-8-sig")

siniflar = {int(r[0]): r[1] for r in list(csv.reader(io.StringIO(metin("SignList_ClassId_TR_EN.csv"))))[1:]}
kayit = {b: [(a, int(c)) for a, c in csv.reader(io.StringIO(metin(f"{d}_labels.csv")))]
         for b, d in [("train", "train"), ("val", "validation"), ("test", "test")]}
hedef = {k for k, v in siniflar.items() if v in KELIMELER}
rnd = random.Random(0)
secim = {b: [(k, c) for k, c in kayit[b] if c in hedef] for b in kayit}
diger = sorted(set(siniflar) - hedef); rnd.shuffle(diger)
egitim_sinif = set(diger[:156])
havuz = [(b, k, c) for b in ("train", "val") for k, c in kayit[b] if c in egitim_sinif]
gorulen = [("test", k, c) for k, c in kayit["test"] if c in egitim_sinif]
gorulmeyen = [("test", k, c) for k, c in kayit["test"] if c not in hedef and c not in egitim_sinif]
for b, k, c in (rnd.sample(havuz, OLUMSUZ["havuz"]) + rnd.sample(gorulen, OLUMSUZ["test"] // 2)
                + rnd.sample(gorulmeyen, OLUMSUZ["test"] // 2)):
    secim[b].append((k, c))
secim = {b: [(k, c) for k, c in v if siniflar[c] not in CIKARILAN] for b, v in secim.items()}
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/secim.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["bolum", "klip", "autsl_sinif", "etiket", "autsl_ad", "olumsuz_grup"])
    for b in secim:
        for k, c in secim[b]:
            w.writerow([b, k, c, siniflar[c] if c in hedef else "isaret_yok", siniflar[c],
                        "" if c in hedef else ("egitimde_var" if c in egitim_sinif else "hic_gorulmeyen")])
print("seçilen:", {b: len(v) for b, v in secim.items()}, flush=True)

def parca(b, yol, eksik):
    tmp = f"/content/{b}_{os.path.basename(yol)}"
    subprocess.run(["wget", "-q", "-c", "-O", tmp, f"{HF}/resolve/main/{yol}"], check=True)
    n = 0
    with zipfile.ZipFile(tmp) as z:
        for u in z.infolist():
            ad = os.path.basename(u.filename)
            if ad in eksik:
                veri = z.read(u)
                open(f"{OUT}/{b}/{ad}", "wb").write(veri); n += 1
    os.remove(tmp)
    open(f"{OUT}/{b}/.{os.path.basename(yol)}.tamam", "w").close()
    return n

for b in secim:
    os.makedirs(f"{OUT}/{b}", exist_ok=True)
    eksik = {f"{k}_color.mp4" for k, _ in secim[b]}
    eksik = {a for a in eksik if not os.path.exists(f"{OUT}/{b}/{a}")}
    liste = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/aipieces/AUTSL/tree/main/{b}"))
    yollar = [x["path"] for x in liste if x["path"].endswith(".zip")
              and not os.path.exists(f"{OUT}/{b}/.{os.path.basename(x['path'])}.tamam")]
    if not eksik:
        continue
    with cf.ThreadPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(lambda y: parca(b, y, eksik), yollar), 1):
            print(f"{b}: parça {i}/{len(yollar)}", flush=True)
for b in secim:
    yok = [k for k, _ in secim[b] if not os.path.exists(f"{OUT}/{b}/{k}_color.mp4")]
    print(b, "eksik:", len(yok))
    assert not yok, yok[:5]
''')
kod("!python3 /content/veri.py")

md("""## 3. Küçük modeli bizim hatta bağlama
`cikar.py`, `egitim/ozellik_cikar.py`'yi değiştirmeden çalıştırır; yalnız `onnx/poz.onnx` istendiğinde küçük
modeli, aynı girdi/çıktı biçimine uyduran bir sarmalayıcıyla verir:
- 640'lık NV12 tuvalinin içerik bölgesi (ilk 512×512) BGR'ye çevrilip 416'ya küçültülür (kartta A53'te yapılacak),
- çıktıda skor/sınıf sütun sırası ve nokta güveninin biçimi (olasılık → logit) bizimkine çevrilir,
- koordinatlar 640 tuvaline geri ölçeklenir.""")
kod(r'''
%%writefile /content/cikar.py
import sys
import numpy as np, cv2, onnxruntime as ort
sys.path[:0] = ["/content/pg/isaret_dili_v3", "/content/pg/isaret_dili_v3/egitim"]
import yollar  # noqa
POZ = sys.argv.pop(1)
_Oturum = ort.InferenceSession

class Kucuk:
    def __init__(self, s):
        self.s, self.ad = s, s.get_inputs()[0].name
    def run(self, _, g):
        bgr = cv2.cvtColorTwoPlane(g["y"][0, 0], g["uv"][0], cv2.COLOR_YUV2BGR_NV12)[:512, :512]
        x = cv2.resize(bgr, (416, 416), interpolation=cv2.INTER_LINEAR)
        t = np.array(self.s.run(None, {self.ad: x.transpose(2, 0, 1)[None].astype(np.float32)})[0],
                     np.float32).reshape(-1, 57)
        if len(t) and np.abs(t[:, 4] - np.round(t[:, 4])).max() < 1e-6:
            t = t[:, [0, 1, 2, 3, 5, 4] + list(range(6, 57))]
        g_ = t[:, 8::3]
        if g_.size and g_.min() >= 0 and g_.max() <= 1:
            p = np.clip(g_, 1e-6, 1 - 1e-6)
            t[:, 8::3] = np.log(p / (1 - p))
        for dilim in (slice(0, 4), slice(6, None, 3), slice(7, None, 3)):
            t[:, dilim] *= 512 / 416
        return [t]

def Oturum(yol, *a, **k):
    if POZ == "tiny" and str(yol).endswith("poz.onnx"):
        return Kucuk(_Oturum("/content/tiny.onnx", *a, **k))
    return _Oturum(yol, *a, **k)

ort.InferenceSession = Oturum
import ozellik_cikar
ozellik_cikar.main()
''')

md("""## 4. Deneme: her iki modelle 8'er klip
Hata var mı, klip başına kaç saniye?""")
kod("""
import time, subprocess, csv, numpy as np, glob
n_klip = sum(1 for _ in open('/content/autsl/secim.csv')) - 1
%cd /content/pg/isaret_dili_v3
for poz in ['eski', 'tiny']:
    t = time.time()
    r = subprocess.run(['python3', '/content/cikar.py', poz, '/content/autsl', f'/content/deneme_{poz}', '--turler', 'iskt',
                        '--gpu', '--el-gpu', '--parca', f'0/{n_klip // 8}'], capture_output=True, text=True)
    fs = glob.glob(f'/content/deneme_{poz}/*.npz')
    print(poz, r.returncode, len(fs), 'klip', f'{time.time()-t:.0f} s', r.stderr[-1500:] if r.returncode else '')
    assert r.returncode == 0
    d = [np.load(f) for f in fs]
    print('  kişi bulunan kare oranı', round(float(np.mean(np.concatenate([x['var'] for x in d]))), 3),
          ' el bulunan (el var>0.5)', round(float(np.mean(np.concatenate([x['el_iskt_var'] for x in d]) > 0.5)), 3))
""")

md("""## 5. Özellik çıkarma (en uzun adım)
4 küme: {bizim model, küçük model} × {tam kadraj, kart gibi kesilmiş `--kirp`}. Çekirdek sayısı kadar süreç.
Her 2 dakikada bir ilerleme yazılır.""")
kod("""
import os
N = min(os.cpu_count(), 10)
toplam_bas = time.time()
for poz in ['tiny', 'eski']:
    for ek, kirp in [('', []), ('_k', ['--kirp'])]:
        cikti = f'/content/oz_{poz}{ek}'; t = time.time()
        ps = [subprocess.Popen(['python3', '/content/cikar.py', poz, '/content/autsl', cikti, '--turler', 'iskt', '--gpu',
                                '--el-gpu', '--parca', f'{i}/{N}'] + kirp,
                               stdout=open(f'/content/cikar_{poz}{ek}_{i}.log', 'w'), stderr=subprocess.STDOUT) for i in range(N)]
        while any(p.poll() is None for p in ps):
            time.sleep(120)
            print(f'{poz}{ek}: {len(glob.glob(cikti + "/*.npz"))}/{n_klip}  ({(time.time()-t)/60:.0f} dk)', flush=True)
        kotu = [i for i, p in enumerate(ps) if p.returncode]
        if kotu:
            print(open(f'/content/cikar_{poz}{ek}_{kotu[0]}.log').read()[-3000:])
            raise SystemExit('özellik çıkarma hatası')
        print(f'{poz}{ek} bitti: {len(glob.glob(cikti + "/*.npz"))} klip, {(time.time()-t)/60:.1f} dk')
print(f'toplam {(time.time()-toplam_bas)/60:.0f} dk')
""")

md("""## 6. Eğitim ve karşılaştırma
`S6bi` = son modelin ayarı (S6b), el yolu `iskt`. Üç tohumun topluluğu. İki model aynı anda eğitilir.
Ölçüm: AUTSL ayrılmış test; tam kadraj ve kart kadrajı; 19 kelime doğruluğu ve "işaret yok" reddi.""")
kod(r'''
%%writefile /content/egit_iskt.py
import sys
sys.path[:0] = ["/content/pg/isaret_dili_v3", "/content/pg/isaret_dili_v3/egitim"]
import yollar  # noqa
import egit
egit.DENEYLER["S6bi"] = dict(egit.DENEYLER["S6b"], el="iskt")
egit.main()
''')
kod("""
os.makedirs('/content/sonuc', exist_ok=True)
t = time.time()
ps = {poz: subprocess.Popen(['python3', '/content/egit_iskt.py', f'/content/oz_{poz}', '--deney', 'S6bi', '--ek',
                             f'/content/oz_{poz}_k', '--cihaz', 'cuda', '--cikti', f'/content/sonuc/zaman_{poz}.pt'],
                            stdout=open(f'/content/sonuc/egitim_{poz}.log', 'w'), stderr=subprocess.STDOUT)
      for poz in ['eski', 'tiny']}
while any(p.poll() is None for p in ps.values()):
    time.sleep(120); print(f'eğitim sürüyor ({(time.time()-t)/60:.0f} dk)', flush=True)
for poz in ps:
    print(f'\\n===== {"bizim model (yolox_s 640)" if poz == "eski" else "küçük model (tiny 416)"} =====')
    s = open(f'/content/sonuc/egitim_{poz}.log').read()
    print(s[:s.find('karışıklık')] if 'karışıklık' in s else s[-3000:])
""")

md("""## 7. Modelleri defterin içine kaydet
Oturum kapanınca disk silinir. Zaman modellerinin ONNX'i ve eğitim kayıtları bu hücrenin **çıktısındaki
bağlantıda** durur (defterle birlikte Drive'a kaydedilir); tıklayınca `sonuc.zip` iner.""")
kod("""
import shutil, base64
from IPython.display import HTML, display
%cd /content/pg/isaret_dili_v3
os.makedirs('/content/paket', exist_ok=True)
for poz in ['eski', 'tiny']:
    shutil.copy(f'/content/sonuc/zaman_{poz}.pt', 'zaman_modeli.pt')
    r = subprocess.run(['python3', 'egitim/disari_aktar.py'], capture_output=True, text=True)
    print(poz, r.returncode, (r.stdout + r.stderr)[-600:])
    if r.returncode == 0:
        shutil.copy('onnx/zaman.onnx', f'/content/paket/zaman_{poz}.onnx')
    shutil.copy(f'/content/sonuc/egitim_{poz}.log', '/content/paket/')
shutil.make_archive('/content/sonuc_paketi', 'zip', '/content/paket')
b = open('/content/sonuc_paketi.zip', 'rb').read()
print(f'{len(b)/1e6:.1f} MB')
if len(b) < 7e6:
    display(HTML(f'<a download="sonuc.zip" href="data:application/zip;base64,{base64.b64encode(b).decode()}">sonuc.zip indir</a>'))
else:
    print('paket defter için büyük: /content/sonuc_paketi.zip (oturum açıkken Dosyalar panelinden indir)')
""")

md("""## 8. Sonraki adımlar (kartta)
1. Küçük modeli TIDL 11_00_06 ile derlemek (WSL; TI'ın hazır derlemesi bizim sürümde yüklenmiyor).
2. Kartta iskelet girişini 416'ya küçültmek (`cikar.py`'deki sarmalayıcının kart karşılığı).
3. Kartta süre ve 200 videoluk test.""")

nb = {"cells": H, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "name": "isaret_dili_kucuk_poz_deneyi.ipynb"},
                               "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
yol = Path(__file__).with_name("isaret_dili_kucuk_poz_deneyi.ipynb")
yol.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
# hücre sözdizimi denetimi (sihirli satırlar atlanır)
for i, h in enumerate(H):
    if h["cell_type"] == "code":
        src = "".join(h["source"])
        src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%")))
        compile(src, f"hucre{i}", "exec")
print(yol, len(H), "hücre")
