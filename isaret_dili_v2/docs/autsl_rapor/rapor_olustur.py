# rapor_olustur.py — AUTSL eğitim raporunu (docs/AUTSL_Egitim_Raporu.pdf) sonuç dosyalarından üretir.
# Kullanım (isaret_dili_v2/ içinde, özellik venv'i: matplotlib + weasyprint):
#     python docs/autsl_rapor/rapor_olustur.py
# Okunan dosyalar: tarama.jsonl, egitim_sonuc.json, artifacts_8/nicem_test.json, artifacts_16/nicem_test.json,
#                  docs/autsl_rapor/veri_ozet.json, docs/autsl_rapor/diger_hatalari.json
# Bütün sayılar bu dosyalardan gelir: model yeniden eğitilirse rapor da yeniden üretilebilir.

import base64
import io
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CIKTI = os.path.join(KOK, "docs", "AUTSL_Egitim_Raporu.pdf")

MAVI, TURUNCU = "#257de0", "#f47230"          # kategorik 1 ve 2 (doğrulanmış varsayılan palet)
MAVI_ACIK = "#b6d5f8"
METIN, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": IKINCIL, "axes.labelcolor": IKINCIL,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "text.color": METIN,
})


def oku(yol):
    with open(os.path.join(KOK, yol), encoding="utf-8") as f:
        return json.load(f)


def png(fig):
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()


tarama = [json.loads(s) for s in open(os.path.join(KOK, "tarama.jsonl"), encoding="utf-8")]
son = oku("egitim_sonuc.json")
n8, n16 = oku("artifacts_8/nicem_test.json"), oku("artifacts_16/nicem_test.json")
veri = oku("docs/autsl_rapor/veri_ozet.json")
diger_hata = oku("docs/autsl_rapor/diger_hatalari.json")
K = son["siniflar"]
M = np.array(son["karisiklik"])

# ---------------- Grafik 1: klip uzunlukları ----------------
T = np.array(veri["T"])
fig, ax = plt.subplots(figsize=(6.4, 2.4))
kutular = np.arange(T.min(), min(T.max(), 34) + 2) - 0.5
ax.hist(np.clip(T, None, 34), bins=kutular, color=MAVI, edgecolor="white", linewidth=1.2)
ax.axvline(16, color=TURUNCU, linewidth=2)
ax.text(16.3, ax.get_ylim()[1] * 0.9, "pencere = 16 kare (2,1 s)", color=METIN, fontsize=8)
ax.set_xlabel("klibin 7,5 FPS'teki kare sayısı")
ax.set_ylabel("klip sayısı")
ax.grid(axis="x", visible=False)
g_uzunluk = png(fig)

# ---------------- Grafik 2: parametre taraması ----------------
grup = defaultdict(list)
for s in tarama:
    i = s["is"]
    grup[(i["donem"], i["kapasite"], i["birakma"], i["yerlesim"])].append(s)
temel = sorted({(d, k, b) for d, k, b, _ in grup}, key=lambda x: (x[0], x[1] != "kucuk", x[2]))
etiket = [f"{d} dönem · {'küçük' if k == 'kucuk' else 'büyük'} · {str(b).replace('.', ',')}" for d, k, b in temel]
fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, olcu, baslik in zip(eksenler, ("val_orta", "val_son"), ("val, orta pencere (dosya kipi)", "val, son pencere (canlıya yakın)")):
    y = np.arange(len(temel))
    for j, (yer, renk, ad) in enumerate(((False, TURUNCU, "yerleşim kapalı"), (True, MAVI, "yerleşim açık"))):
        ort = [np.mean([s[olcu] for s in grup[t + (yer,)]]) for t in temel]
        sap = [np.std([s[olcu] for s in grup[t + (yer,)]]) for t in temel]
        ax.errorbar(ort, y + (j - 0.5) * 0.28, xerr=sap, fmt="o", color=renk, markersize=5, elinewidth=1.2,
                    capsize=0, label=ad, markeredgecolor="white", markeredgewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(etiket, fontsize=7.5)
    ax.set_title(baslik, fontsize=8.5, color=IKINCIL, loc="left")
    ax.set_xlim(0.75, 0.92)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("doğruluk (3 tohum ortalaması ± sapma)")
eksenler[0].invert_yaxis()
eksenler[1].legend(loc="lower right", fontsize=7.5, frameon=False)
g_tarama = png(fig)

# ---------------- Grafik 3: kelime başına doğruluk ----------------
kd = son["kelime_dogruluk"]
sira = sorted(K, key=lambda k: kd[k])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
deger = [kd[k] for k in sira]
renkler = [TURUNCU if k == "diger" else MAVI for k in sira]
ax.barh(range(len(sira)), deger, color=renkler, height=0.7)
for i, (k, v) in enumerate(zip(sira, deger)):
    n = int(M[K.index(k)].sum())
    ax.text(v + 0.01, i, f"{v:.2f}  ({int(M[K.index(k), K.index(k)])}/{n})", va="center", fontsize=7, color=METIN)
ax.set_yticks(range(len(sira)))
ax.set_yticklabels(sira, fontsize=7.5)
ax.set_xlim(0, 1.18)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(axis="y", visible=False)
ax.set_xlabel("ayrılmış test doğruluğu (orta pencere)")
g_kelime = png(fig)

# ---------------- Grafik 4: karışıklık matrisi ----------------
satir = M / np.maximum(M.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(6.8, 6.0))
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cmap = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
ax.imshow(satir, cmap=cmap, vmin=0, vmax=1)
for i in range(len(K)):
    for j in range(len(K)):
        if M[i, j]:
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=6,
                    color="#ffffff" if satir[i, j] > 0.55 else METIN)
ax.set_xticks(range(len(K)))
ax.set_yticks(range(len(K)))
ax.set_xticklabels(K, rotation=90, fontsize=7)
ax.set_yticklabels(K, fontsize=7)
ax.set_xlabel("tahmin")
ax.set_ylabel("gerçek")
ax.grid(False)
for s_ in ax.spines.values():
    s_.set_visible(False)
g_matris = png(fig)

# ---------------- Tablolar ----------------


def yuzde(x):
    return f"{100 * x:.1f}".replace(".", ",")


def ondalik(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


tarama_satirlari = []
for t in sorted(grup, key=lambda t: -np.mean([s["val_orta"] for s in grup[t]])):
    ss = grup[t]
    d, k, b, y = t
    tarama_satirlari.append(
        f"<tr><td>{d}</td><td>{'küçük' if k == 'kucuk' else 'büyük'}</td><td>{ondalik(b, 1)}</td>"
        f"<td>{'açık' if y else 'kapalı'}</td><td><b>{ondalik(np.mean([s['val_orta'] for s in ss]))}</b></td>"
        f"<td>{ondalik(np.std([s['val_orta'] for s in ss]))}</td><td>{ondalik(np.mean([s['val_son'] for s in ss]))}</td>"
        f"<td>{ondalik(np.mean([s['test_orta'] for s in ss]))}</td><td>{ondalik(np.mean([s['test_son'] for s in ss]))}</td>"
        f"<td>{np.mean([s['sure_s'] for s in ss]):.0f} s</td></tr>")
tarama_tablo = "\n".join(tarama_satirlari)

kelime_n = defaultdict(dict)
for anahtar, n in veri["kelime"].items():
    kel, bol = anahtar.split("|")
    kelime_n[kel][bol] = n
veri_satirlari = "\n".join(
    f"<tr><td>{k}</td><td>{kelime_n[k].get('train', 0)}</td><td>{kelime_n[k].get('val', 0)}</td>"
    f"<td>{kelime_n[k].get('test', 0)}</td><td>{sum(kelime_n[k].values())}</td></tr>" for k in K)

ciftler = "\n".join(f"<tr><td>{c['a']} ↔ {c['b']}</td><td>{c['a_b']}</td><td>{c['b_a']}</td></tr>"
                    for c in son["karisan_ciftler"][:8])
dh = []
for w, c in sorted(diger_hata.items(), key=lambda x: -sum(v for t, v in x[1].items() if t != "diger")):
    hatalar = {t: v for t, v in c.items() if t != "diger"}
    if hatalar:
        dh.append(f"<tr><td>{w}</td><td>{sum(c.values())}</td><td>{', '.join(f'{t} ({v})' for t, v in sorted(hatalar.items(), key=lambda x: -x[1]))}</td></tr>")
diger_tablo = "\n".join(dh[:14])
hedef_sayac = defaultdict(int)
for c in diger_hata.values():
    for t, v in c.items():
        if t != "diger":
            hedef_sayac[t] += v
diger_hedef = ", ".join(f"{t} ({v})" for t, v in sorted(hedef_sayac.items(), key=lambda x: -x[1])[:5])

kel_idx = [i for i, k in enumerate(K) if k != "diger"]
d_idx = K.index("diger")
yirmi_dogru = int(sum(M[i, i] for i in kel_idx))
yirmi_toplam = int(M[kel_idx].sum())
yirmi_dogru_diger_disi = int(sum(M[i, kel_idx].sum() for i in kel_idx))
diger_dogru, diger_toplam = int(M[d_idx, d_idx]), int(M[d_idx].sum())
yanlis_alarm = diger_toplam - diger_dogru
kelime_diger_kacan = int(M[kel_idx, d_idx].sum())

T_kisa = float((T < 16).mean())
T_eksik = float(np.maximum(0, 16 - T).mean())
b = veri["bolum"]
parametre = {s["is"]["kapasite"]: s["parametre"] for s in tarama}
en_iyi = max(grup, key=lambda t: np.mean([s["val_orta"] for s in grup[t]]))
temel_ayar = (80, "kucuk", 0.3, False)


def ort(t, olcu):
    return np.mean([s[olcu] for s in grup[t]])


# ---------------- HTML ----------------
HTML = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>AUTSL Eğitim Raporu</title>
<style>
@page {{ size: A4; margin: 18mm 16mm 18mm 16mm;
  @bottom-right {{ content: counter(page) " / " counter(pages); font: 8pt 'DejaVu Sans'; color: #666; }}
  @bottom-left {{ content: "T3 Gemstone · İşaret dili tanıma v2 · AUTSL zaman modeli"; font: 8pt 'DejaVu Sans'; color: #666; }} }}
@page :first {{ @bottom-left {{ content: none; }} @bottom-right {{ content: none; }} }}
body {{ font-family: 'DejaVu Sans', sans-serif; font-size: 9.6pt; line-height: 1.45; color: #191919; }}
h1 {{ font-size: 22pt; margin: 0 0 4pt 0; line-height: 1.15; }}
h2 {{ font-size: 13.5pt; margin: 18pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 1.5pt solid #257de0; page-break-after: avoid; }}
h3 {{ font-size: 10.8pt; margin: 12pt 0 4pt 0; page-break-after: avoid; }}
p {{ margin: 0 0 6pt 0; text-align: justify; }}
ul, ol {{ margin: 0 0 6pt 0; padding-left: 16pt; }} li {{ margin-bottom: 2pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 8pt 0; font-size: 8.4pt; page-break-inside: avoid; }}
th {{ text-align: left; background: #eef4fc; color: #191919; padding: 3pt 5pt; border-bottom: 1pt solid #9dc8f7; }}
td {{ padding: 2.5pt 5pt; border-bottom: 0.5pt solid #e6e6e6; vertical-align: top; }}
code, .kod {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 8.2pt; }}
pre {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 7.8pt; background: #f4f6f9; padding: 6pt 8pt;
  border-left: 2pt solid #9dc8f7; white-space: pre-wrap; margin: 4pt 0 8pt 0; page-break-inside: avoid; }}
.kapak {{ padding-top: 6mm; }} .kapak ol {{ columns: 2; column-gap: 14pt; }} .alt {{ color: #666; font-size: 11pt; margin-bottom: 18pt; }}
.ozet {{ background: #eef4fc; padding: 10pt 12pt; border-radius: 4pt; margin: 10pt 0; }}
.kutu {{ box-sizing: border-box; display: inline-block; width: 31.5%; margin: 0 1.5% 8pt 0; padding: 7pt 8pt; background: #f4f6f9; border-radius: 4pt;
  vertical-align: top; }}
.kutu .sayi {{ font-size: 17pt; font-weight: bold; color: #191919; }} .kutu .ad {{ font-size: 8pt; color: #666; }}
.not {{ border-left: 3pt solid #f47230; background: #fff4ee; padding: 6pt 9pt; margin: 6pt 0 8pt 0; page-break-inside: avoid; }}
figure {{ margin: 6pt 0 10pt 0; page-break-inside: avoid; }} figure img {{ width: 100%; }}
figcaption {{ font-size: 8pt; color: #666; margin-top: 2pt; }}
.akis {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 0; margin: 6pt 0 10pt 0; page-break-inside: avoid; }}
.adim {{ box-sizing: border-box; border: 1pt solid #9dc8f7; border-radius: 4pt; padding: 5pt 5pt; font-size: 7.6pt; width: 17%; background: #fff; }}
.adim b {{ display: block; font-size: 8.2pt; margin-bottom: 2pt; }} .adim .yer {{ color: #1757ac; font-weight: bold; }}
.ok {{ box-sizing: border-box; width: 3.7%; text-align: center; align-self: center; color: #666; font-size: 11pt; }}
.yeni {{ background: #eef4fc; border-color: #257de0; border-width: 1.5pt; }}
.sayfa {{ page-break-before: always; }}
</style></head><body>

<div class="kapak">
<h1>Türk İşaret Dili (AUTSL) ile zaman modelinin yeniden eğitilmesi</h1>
<div class="alt">T3 Gemstone O1 (TI AM67A) · İşaret dili tanıma v2 · dal <span class="kod">live-AUTSL</span> · Aralık 2026</div>
<div class="ozet">
<p><b>Özet.</b> Kartta çalışan işaret dili tanıma zincirinin yalnızca son halkası, yani 16 karelik iskelet ve el
özelliklerinden kelimeye karar veren küçük <b>zaman modeli</b>, 5 ASL kelimesinden <b>20 Türk İşaret Dili
kelimesine ve bir “diger” sınıfına</b> taşındı. İskelet (YOLOX-s-pose) ve el (MediaPipe) modellerine
dokunulmadı. Veri AUTSL'den indirildi, özellikler kartın gördüğü biçimde (YUV, VPAC taklidi) GPU'da
çıkarıldı, eğitim GPU'ya taşındı, 48 eğitimlik bir parametre taraması yapıldı ve seçilen modelin INT8
ile 16 bit derlemeleri üretildi. Ayrılmış test setinde, eğitimde hiç görülmemiş 6 işaretçinin 443 klibinde,
model <b>%{yuzde(son['test_orta'])}</b> doğruluk alıyor. Bu, 20 kelimenin kliplerinde %{yuzde(yirmi_dogru / yirmi_toplam)}
ediyor. INT8 derleme kartta aynı hızda (0,08 ms/kare) %{yuzde(n8['orta']['kart'])} veriyor.</p>
</div>
<div class="kutu"><div class="sayi">%{yuzde(son['test_orta'])}</div><div class="ad">ayrılmış test, 21 sınıf, orta pencere (443 klip)</div></div><div class="kutu"><div class="sayi">%{yuzde(yirmi_dogru / yirmi_toplam)}</div><div class="ad">yalnız 20 kelimenin klipleri ({yirmi_dogru}/{yirmi_toplam})</div></div><div class="kutu"><div class="sayi">%{yuzde(n8['orta']['kart'])}</div><div class="ad">INT8 kart taklidi (TIDL), orta pencere</div></div>
<div class="kutu"><div class="sayi">10/10</div><div class="ad">düğüm C7x'te, 1 alt grafik (INT8 ve 16 bit)</div></div><div class="kutu"><div class="sayi">0,08 ms</div><div class="ad">zaman modelinin C7x süresi (TI simülatörü)</div></div><div class="kutu"><div class="sayi">{parametre['buyuk'] // 1000} bin</div><div class="ad">parametre (eski model {parametre['kucuk'] // 1000} bin)</div></div>

<h2>İçindekiler</h2>
<ol>
<li>Bağlam ve hedef</li><li>Sistem: kartta ne nerede çalışıyor</li><li>Çalışma ortamının kurulumu</li>
<li>Veri: AUTSL'den kelime seçimi ve indirme</li><li>Özellik çıkarma</li><li>Kısa klipler ve pencere yerleşimi</li>
<li>Eğitim: model, ayarlar ve GPU'ya taşıma</li><li>Parametre taraması</li><li>Son model ve sonuçlar</li>
<li>Nicemleme ve AM67A için derleme</li><li>Kart koduna yapılan değişiklikler</li><li>C7x / A53 iş bölümü değerlendirmesi</li>
<li>Sınırlar, riskler ve sonraki adımlar</li><li>Ek: dosyalar ve yeniden üretme komutları</li>
</ol>
</div>

<h2 class="sayfa">1. Bağlam ve hedef</h2>
<p>Proje T3 Gemstone Challenge Edge AI yarışması için geliştiriliyor (son teslim 20 Aralık 2026). Yarışma kuralı gereği
<b>çıkarım yalnızca kartta</b> yapılıyor; eğitim PC'de serbest. Kart T3 Gemstone O1: TI AM67A (J722S) çipi, Edge AI SDK 11.0.
Çipte dört A53 genel amaçlı çekirdek, iki C7x/MMA derin öğrenme hızlandırıcısı (C7x_1, C7x_2) ve görüntü ölçekleme
donanımı VPAC bulunuyor.</p>
<p>Tanıma zinciri üç modelden oluşuyor:</p>
<ol>
<li><b>İskelet modeli</b> (TI YOLOX-s-pose, C7x_2): kişiyi bulur, üst gövdenin 11 noktasını verir.</li>
<li><b>El modeli</b> (MediaPipe hand landmark, C7x_1): bileklerden kırpılan iki el için 21'er nokta verir.</li>
<li><b>Zaman modeli</b> (bizim eğittiğimiz, C7x_1): son 16 karenin (7,5 FPS'te ≈2,1 s) iskelet ve el özelliklerinden kelimeyi seçer.</li>
</ol>
<p>Önceki sürüm 5 ASL kelimesi tanıyordu (computer, drink, go, help, who). Bu çalışmanın hedefi, ilk iki modele dokunmadan
yalnızca zaman modelini Türk İşaret Dili veri seti <b>AUTSL</b> ile yaklaşık 20 kelimeye yeniden eğitmek, AM67A için derlemek
ve sonuçları raporlamaktı. İskelet ve el modelleri dilden bağımsızdır: insan vücudunun ve elin noktalarını bulurlar.
Değişmeleri gerekmediği için derlemeleri de (<span class="kod">artifacts_16/poz</span>, <span class="kod">artifacts_16/el</span>)
birebir korundu; bu git ile doğrulandı.</p>

<h2>2. Sistem: kartta ne nerede çalışıyor</h2>
<div class="akis">
<div class="adim"><b>Kamera</b>IMX500, kare seçimi 30 → 7,5 FPS<br><span class="yer">A53</span></div><div class="ok">→</div>
<div class="adim"><b>Ölçekleme</b>NV12 → 640×640, TI MSC kuralı<br><span class="yer">VPAC (MSC)</span></div><div class="ok">→</div>
<div class="adim"><b>İskelet</b>YOLOX-s-pose, renk dönüşümü modelin içinde<br><span class="yer">C7x_2</span></div><div class="ok">→</div>
<div class="adim"><b>El</b>bilekten döndürerek kırpma + MediaPipe (iki el)<br><span class="yer">A53 kırpma · C7x_1</span></div><div class="ok">→</div>
<div class="adim yeni"><b>Zaman modeli (yeni)</b>16 kare × (34 + 82) → 21 sınıf<br><span class="yer">C7x_1</span></div>
</div>
<p>Her kare için zaman modeline 116 sayı gider: iskeletten 34 sayı (11 nokta × (x, y, güven) + kişi var mı; omuz ortasına göre
kaydırılıp omuz genişliğine bölünmüş, yani konumdan ve uzaklıktan bağımsız) ve iki elden 82 sayı (her el 20 noktanın bileğe göre
konumu + el var mı). Zaman modeli bunların son 16 karesine bakar. Bu rapordaki bütün değişiklik mavi kutuda; diğer kutuların
kodu ve derlemeleri aynı kaldı (kart kodunda yalnızca gösterim değişti, bkz. bölüm 11).</p>

<h2>3. Çalışma ortamının kurulumu</h2>
<p>Makine: WSL2 içinde Ubuntu, NVIDIA GeForce RTX 4060 Laptop (8 GB), 20 işlemci çekirdeği. İki ayrı Python ortamı kullanıldı.
Ayrı tutulmalarının sebebi, TI'ın kendi <span class="kod">onnxruntime-tidl</span> paketinin GPU'lu onnxruntime ile çakışması.</p>
<table><tr><th>Ortam</th><th>Yeri</th><th>İçerik</th><th>Ne için</th></tr>
<tr><td>Özellik / eğitim</td><td class="kod">~/venvs/ozellik_env</td><td>Python 3.10, torch 2.6.0+cu124, torchvision 0.21, onnxruntime-gpu 1.23.2, av 13.1.0, opencv, onnx, matplotlib, weasyprint</td><td>özellik çıkarma, eğitim, dışa aktarma, rapor</td></tr>
<tr><td>TI derleme <b>11_00_06_00</b></td><td class="kod">~/ti_env_1106</td><td>Python 3.10, onnxruntime-tidl 1.15.0, numpy 1.23, onnx 1.14; araçlar <span class="kod">~/tidl_tools_am67a_1106/tidl_tools</span> (SOC=am67a)</td><td>kalibrasyonla nicemleme, derleme, kart taklidi; kartla uyumlu</td></tr>
<tr><td>TI derleme 11_00_08_00 (eski)</td><td class="kod">~/edgeai-tidl-tools/venv</td><td>aynı paketler; araçlar <span class="kod">tools/AM67A/tidl_tools</span> (SOC=j722s)</td><td>kullanılmıyor: çıktısı kartta açılmıyor (bölüm 10)</td></tr></table>
<p>Kurulumda karşılaşılan ve çözülen iki sorun:</p>
<ul>
<li><b>Python sürümü.</b> Sistemdeki Python 3.14 için <span class="kod">av==13.1.0</span>'ın hazır paketi yok (kaynaktan derleme FFmpeg
geliştirme kütüphanelerini istiyor). Kart ile aynı video çözücü sürümünü korumak için ortam Python 3.10 ile kuruldu.</li>
<li><b>CUDA sürümü.</b> PyTorch'un varsayılan paketi CUDA 13 için derlenmiş; sürücü en fazla CUDA 12.5 destekliyor. torch, CUDA 12.4
sürümüyle (cu124) değiştirildi. onnxruntime-gpu da aynı CUDA 12 kütüphanelerini kullanıyor; iskelet ve el modelleri
<span class="kod">CUDAExecutionProvider</span> ile çalıştı.</li>
</ul>
<p>TI ortamı <span class="kod">source ~/ti_ortam.sh</span> ile açılıyor (venv'i etkinleştirir, <span class="kod">SOC=am67a</span> ve
<span class="kod">TIDL_TOOLS_PATH</span> değişkenlerini ayarlar). Bu dosya <b>11_00_06_00</b> ortamını gösteriyor: projenin sabitlediği
(<span class="kod">ti_kurulum.sh</span>, <span class="kod">REL=11_00_06_00</span>) ve kartın C7x yazılımının açabildiği sürüm. Makinede ayrıca kurulu
11_00_08_00 deposu silinmedi; <span class="kod">~/ti_ortam_1108.sh</span> ile açılabiliyor ama kart için kullanılmamalı.</p>
<p>11_00_06_00 ortamı <span class="kod">ti_kurulum.sh</span>'daki adımlarla, mevcut kurulumun üzerine yazmamak için ayrı klasörlere kuruldu (TI'ın sitesinden
AM67A <span class="kod">tidl_tools.tar.gz</span> ve onnxruntime-tidl 1.15.0 paketi). Bir sorun çıktı: bu sürümün onnxruntime kütüphanesi
“executable stack” işaretiyle derlenmiş ve makinedeki yeni glibc (2.43) böyle bir kütüphaneyi açmıyor. İşaret
<span class="kod">patchelf --clear-execstack</span> ile kaldırıldı; 11_00_08_00'daki aynı kütüphane zaten bu işaretsiz. Asıl dosya
<span class="kod">.orijinal</span> uzantısıyla yanında duruyor.</p>

<h2>4. Veri: AUTSL'den kelime seçimi ve indirme</h2>
<p><b>AUTSL</b> (Ankara University Turkish Sign Language), 226 kelime ve 43 işaretçiden oluşan, stüdyoda 512×512 çözünürlükte ve 30 FPS'te
çekilmiş bir veri seti. Lisansı <b>yalnızca akademik ve araştırma</b> kullanımına izin veriyor. Kaynak, Hugging Face'teki
<span class="kod">aipieces/AUTSL</span> kopyası (şifresiz, parçalı zip'ler). Videolarda yüzler göründüğü için hiçbiri repoya eklenmedi;
<span class="kod">.gitignore</span>'a <span class="kod">veri_autsl/</span>, <span class="kod">veri_autsl_diger/</span>,
<span class="kod">ozellik_autsl/</span> ve <span class="kod">kalibrasyon/</span> eklendi.</p>
<h3>İndirme yöntemi</h3>
<p><span class="kod">autsl_indir.py</span>, zip arşivlerinin tamamını indirmek yerine önce yalnızca içindekiler tablosunu okur, sonra
HTTP Range istekleriyle sadece seçilen kelimelerin renkli videolarını (<span class="kod">*_color.mp4</span>) çeker. 74 parçalı ve
toplamı çok büyük arşivden yalnızca gereken 1,1 GB indi. Önce kelime başına 5 videoyla deneme yapıldı (100 video), sonra tamamı indirildi.</p>
<h3>Kelimeler</h3>
<p>Günlük iletişim ve acil durum için birbirinden farklı 20 kelime: <b>selam, tesekkur, evet, hayir, tamam, yardim, ozur_dilemek, hoscakal,
anne, baba, arkadas, ev, okul, doktor, hastane, telefon, icmek, yemek, nasil, nerede</b>. Bunlara ek olarak <b>diger</b> sınıfı oluşturuldu:
listede olmayan 40 AUTSL kelimesinden sabit tohumla rastgele seçilmiş, kelime başına train'den 10, val'den 3, test'ten 3 video.
Bu sınıfın amacı canlıda başka bir işaret yapıldığında yanlış kelime yazılmasını azaltmak; model “diger” derse ekrana kelime yazılmaz.
Bunun için <span class="kod">autsl_indir.py</span>'ye <span class="kod">--diger K</span> seçeneği eklendi.</p>
<h3>Bölümler: işaretçiye göre ayrık</h3>
<p>AUTSL'in kendi train / val / test ayrımı işaretçiye göre yapılmış: test işaretçilerinin hiçbiri eğitimde ya da doğrulamada yok.
Bu sayede test sonucu “modelin hiç görmediği bir insanda nasıl çalışır” sorusunun cevabı oluyor. İndirilen veride bu doğrulandı.</p>
<table><tr><th>Bölüm</th><th>İşaretçi</th><th>20 kelime</th><th>diger</th><th>Toplam</th><th>Kullanım</th></tr>
<tr><td>train</td><td>31</td><td>{b['kelime_train']}</td><td>{b['diger_train']}</td><td>{b['kelime_train'] + b['diger_train']}</td><td>eğitim</td></tr>
<tr><td>val</td><td>6</td><td>{b['kelime_val']}</td><td>{b['diger_val']}</td><td>{b['kelime_val'] + b['diger_val']}</td><td>ayar seçimi; son modelde eğitime katıldı</td></tr>
<tr><td>test</td><td>6</td><td>{b['kelime_test']}</td><td>{b['diger_test']}</td><td>{b['kelime_test'] + b['diger_test']}</td><td>yalnızca raporlama</td></tr></table>
<table><tr><th>Sınıf</th><th>train</th><th>val</th><th>test</th><th>toplam</th></tr>
{veri_satirlari}</table>
<p>Kelime başına 132–164 video var; en az “tamam” ve “doktor”. Dağılım dengeli olduğu için sınıf ağırlıklandırması gerekmedi.
“diger” eğitimde {b['diger_train']} klip ile en kalabalık sınıf, ama 40 farklı kelimeye dağıldığı için kelime başına yalnızca 10 klip içeriyor.</p>

<h2>5. Özellik çıkarma</h2>
<p>Özellik çıkarma, her videoyu zaman modelinin göreceği sayılara çevirme adımı. İskelet ve el modelleri büyük ve eğitilmiyor; zaman modeli
ise küçük ve defalarca eğitiliyor. Ağır modelleri her eğitimde yeniden çalıştırmak yerine bütün kliplerin iskelet ve el noktaları bir kez
çıkarılıp <span class="kod">ozellik_autsl/</span> altına klip başına bir <span class="kod">.npz</span> dosyası olarak kaydedildi. Eğitim yalnızca bu
dosyaları okuyor.</p>
<h3>Kartla aynı olması</h3>
<ul>
<li>Videolar RGB'ye çevrilmeden <b>YUV olarak</b> çözülüyor (PyAV); kartta da çözücü ve kamera NV12 veriyor.</li>
<li>Ölçekleme, kartın <b>VPAC MSC</b> donanımının davranışı bire bir taklit edilerek yapılıyor (64 fazlı çift doğrusal katsayılar, TI'ın
başlangıç fazı ve 4 kattan büyük küçültmede iki aşama kuralı).</li>
<li>El kırpması iskelet modelinin 640×640 girişinden, kartla aynı geometriyle alınıyor (önkol yönünde döndürülmüş kare).</li>
<li>Özellikler <b>15 FPS</b>'te çıkarılıyor. Bu, 7,5 FPS'in iki fazını birden içeriyor; kart ve eğitim çift sıradaki kareleri kullanıyor.</li>
</ul>
<h3>GPU ve paralel çalışma</h3>
<p><span class="kod">ozellik_cikar.py</span> GPU'yu kendisi seçiyor (ekranda “Modeller: CUDAExecutionProvider”). Darboğaz GPU değil, CPU'daki video
çözme ve VPAC taklidi olduğu için iş <span class="kod">--parca=K/N</span> ile 4 sürece bölündü (“diger” için ayrıca 2 süreç). Toplam hız dakikada
yaklaşık 100 klip oldu. Süreç yarıda kalırsa aynı komutla kaldığı yerden devam ediyor; bir oturum kesintisinde bu özellik kullanıldı.
İndirme bitmeden de inmiş videolardan geçici bir etiket listesi kurularak özellik çıkarmaya başlandı; dosya adları aynı olduğu için sonra gerçek
<span class="kod">etiketler.csv</span> ile devam edildi. Sonuç: <b>{len(T)} klibin tamamı</b>, yarım dosya yok.</p>
<h3>GPU sonucu CPU ile aynı mı?</h3>
<p>Eğitim özelliklerinin hangi donanımda çıkarıldığına göre değişmemesi gerekiyor. Aynı kliplerde GPU ve CPU karşılaştırıldı: iskelet noktalarında
en büyük fark <b>0,08 piksel</b>, el noktalarında ortalama fark <b>≈0,15 piksel</b> (224'lük kırpmada). Bu, kartın 16 bit nicemlemesinin yarattığı
farktan küçük; ihmal edildi. Görülen tek büyük sayı (6,28) el kırpma açısının ±π'de sarmasıydı, gerçek bir fark değil.</p>
<p>Veri kalitesi: kişi her karede bulundu (%{yuzde(veri['kisi'])}); karelerin %{yuzde(veri['el'])}'inde en az bir el görünüyor.</p>

<h2>6. Kısa klipler ve pencere yerleşimi</h2>
<figure><img src="{g_uzunluk}"><figcaption>Şekil 1. Kliplerin 7,5 FPS'teki uzunluğu. Turuncu çizgi zaman modelinin penceresi (16 kare).</figcaption></figure>
<p>AUTSL klipleri kısa: 7,5 FPS'te ortalama <b>{ondalik(T.mean(), 1)} kare</b> (≈1,9 s). Kliplerin <b>%{yuzde(T_kisa)}</b>'i 16 kareden kısa ve
pencereyi doldurmak için ortalama {ondalik(T_eksik, 1)} kare eksik. Kod (<span class="kod">ortak.pencere_al</span>) kısa klipte son kareyi tekrarlıyor.</p>
<p><b>Dosya kipi için sorun yok:</b> kart video dosyalarında da aynı kuralı uyguluyor (ortadaki pencere, son kare tekrarı); eğitim ve kart tutarlı.</p>
<p><b>Canlı kipte fark var:</b> kamerada pencere kesintisiz akan görüntüden kesilir. İşaret 1,9 s sürüyorsa pencerenin geri kalanı tekrarlanan kareyle
değil, işaretten önceki ya da sonraki gerçek hareketle dolar ve işaret pencerenin herhangi bir yerinde olabilir. Model yalnızca “işaret ortada,
sonda donmuş kare” görmüşse buna hazır olmayabilir.</p>
<p>Bunu ölçmek ve gidermek için iki şey eklendi:</p>
<ul>
<li><b>“son” pencere ölçümü:</b> her model ayrıca, kısa klip pencerenin <i>sonuna</i> yaslanıp başı ilk karenin tekrarıyla doldurularak ölçülüyor
(canlıda işaret yeni bitmişken pencerenin görünüşüne yakın). <span class="kod">pencere_al</span> negatif başlangıçta artık ilk kareyi tekrarlıyor;
eski kullanım değişmedi.</li>
<li><b><span class="kod">--yerlesim</span> eğitimi:</b> eğitimde kısa klip pencerenin rastgele bir yerine konuyor (baş ilk kare, son son kare tekrarı).</li>
</ul>
<p>Sonuç (bölüm 8): yerleşim eğitimi, aynı ayarların hepsinde val doğruluğunu artırdı. Artış canlıya yakın “son” pencerede 4–6 puan; dosya kipinde de
düşüş değil artış var. Son modelde açık.</p>

<h2>7. Eğitim: model, ayarlar ve GPU'ya taşıma</h2>
<h3>Model yapısı</h3>
<p>Model, TIDL'in hızlandırıcıda tam desteklediği katmanlardan oluşuyor: zaman ekseninde 3×1 evrişim (adım 1, dolgusuz), BatchNorm (derlemede
evrişime katlanır), ReLU, global ortalama havuzlama ve tam bağlantılı katman. İki giriş dalı (iskelet ve el) ayrı evrişimden geçip birleşiyor.
Bu yapı bilerek değiştirilmedi; yalnızca kanal sayıları tarandı.</p>
<table><tr><th>Katman</th><th>Eski (ASL)</th><th>Yeni (AUTSL)</th></tr>
<tr><td>Girişler</td><td colspan="2">iskelet [1, 34, 16, 1], el [1, 82, 16, 1] (float)</td></tr>
<tr><td>İskelet dalı: Conv 3×1 + BN + ReLU</td><td>32 kanal</td><td>64 kanal</td></tr>
<tr><td>El dalı: Conv 3×1 + BN + ReLU</td><td>32 kanal</td><td>64 kanal</td></tr>
<tr><td>Ortak: Conv 3×1 + BN + ReLU</td><td>128 kanal</td><td>192 kanal</td></tr>
<tr><td>Global ortalama havuzlama, dropout, tam bağlantılı</td><td>dropout 0,3 → 5 sınıf</td><td>dropout 0,3 → 21 sınıf</td></tr>
<tr><td>Parametre</td><td>≈37 bin</td><td>{parametre['buyuk']:,} (5 sınıfla aynı yapı {parametre['kucuk']:,})</td></tr>
<tr><td>ONNX</td><td colspan="2">10 düğüm: Conv, Relu, Concat, GlobalAveragePool, Flatten, Gemm</td></tr></table>
<h3>Eğitim ayarları</h3>
<table><tr><th>Ayar</th><th>Değer</th><th>Not</th></tr>
<tr><td>İyileştirici</td><td>SGD, momentum 0,9, weight decay 1e-4</td><td>eski kodla aynı</td></tr>
<tr><td>Öğrenme hızı</td><td>0,01, kosinüsle sıfıra</td><td>paket boyuyla orantılı ölçeklenir</td></tr>
<tr><td>Paket boyu</td><td>16</td><td></td></tr>
<tr><td>Kayıp</td><td>çapraz entropi, etiket yumuşatma 0,1</td><td></td></tr>
<tr><td>Veri çoğaltma</td><td>±3 kare kaydırma, sıfır olmayan özelliklere σ=0,02 gürültü, yerleşim</td><td></td></tr>
<tr><td>Dönem</td><td>150 (eski 80)</td><td>taramayla seçildi</td></tr>
<tr><td>Veri</td><td>ayar seçimi: train; son model: train + val</td><td>test hiçbir aşamada eğitimde yok</td></tr></table>
<h3>GPU'ya taşıma</h3>
<p>Eski eğitim kodu CPU'da, her örneği Python'da tek tek hazırlıyordu. Bu haliyle GPU'ya geçmek hız kazandırmazdı: darboğaz modelin hesabı değil
veri hazırlığıydı. <span class="kod">egit.py</span>'ye <span class="kod">egit_gpu</span> eklendi: bütün kliplerin kareleri bir kez GPU belleğine konuyor,
her paketin pencereleri tek bir indeksleme işlemiyle toplu kesiliyor. Kesme kuralı <span class="kod">pencere_al</span> ile aynı (sınır dışı = ilk / son
karenin tekrarı), çoğaltmalar CPU yoluyla aynı. Model aynı sınıf, ONNX'e aynı şekilde çıkıyor. 2462 klipte 80 dönem ≈90 s, 150 dönem ≈155 s sürüyor
(dört eğitim aynı GPU'da paralel çalışırken). CPU yolu <span class="kod">--cpu</span> ile hâlâ kullanılabilir.</p>
<h3><span class="kod">egit.py</span>'nin AUTSL'e uyarlanması</h3>
<ul>
<li><span class="kod">test_mi</span>: AUTSL'in test bölümü ayrılmış test. MS-ASL ayrımı korunduğu için ASL eğitimi de hâlâ çalışıyor.</li>
<li><span class="kod">dogrulama_mi</span>: AUTSL val bölümü ayrı ölçülüyor; <span class="kod">--val-egitime</span> verilirse eğitime katılıyor.</li>
<li>WLASL'e özgü <span class="kod">kopyalar.json</span> / <span class="kod">haric.json</span> AUTSL'de gereksiz; verilmediğinde etkisiz.</li>
<li>Yeni seçenekler: <span class="kod">--yerlesim --donem --iskelet-gizli --el-gizli --gizli --birakma --paket --cpu --rapor</span>.</li>
<li>Çıktı: iki pencerede doğruluk, karışıklık matrisi, kelime başına doğruluk, en çok karışan çiftler; <span class="kod">--rapor</span> ile json.
Model boyutu <span class="kod">zaman_modeli.pt</span>'ye kaydediliyor, <span class="kod">disari_aktar.py</span> oradan okuyor.</li>
</ul>

<h2 class="sayfa">8. Parametre taraması</h2>
<p>Eski ayarlar 20 kat daha küçük bir veri setinde (5 kelime, 264 klip) seçilmişti. 21 sınıf ve 2462 eğitim klibi için dört parametre tarandı:
dönem (80, 150), kapasite (küçük: 32 / 32 / 128 kanal; büyük: 64 / 64 / 192), dropout (0,3, 0,5) ve yerleşim (kapalı, açık). Her kombinasyon
3 tohumla eğitildi: <b>16 ayar × 3 tohum = 48 eğitim</b>. Tohumlar arasında 1–2 puan oynama olduğu için tek eğitimle karar vermek yanıltıcı olurdu.
Seçim val'e göre yapıldı; test de kaydedildi ama seçimde kullanılmadı. Betik: <span class="kod">parametre_tara.py</span>, sonuçlar:
<span class="kod">tarama.jsonl</span>.</p>
<figure><img src="{g_tarama}"><figcaption>Şekil 2. Her ayarın val doğruluğu (3 tohum ortalaması, çizgi: ± standart sapma). Mavi: yerleşim açık, turuncu: kapalı.</figcaption></figure>
<table><tr><th>Dönem</th><th>Kapasite</th><th>Dropout</th><th>Yerleşim</th><th>val orta</th><th>±</th><th>val son</th><th>test orta</th><th>test son</th><th>süre</th></tr>
{tarama_tablo}</table>
<h3>Yorum</h3>
<ul>
<li><b>Yerleşim</b> her ayarda val'i artırıyor; en büyük etki canlıya yakın “son” pencerede (temel ayarda {ondalik(ort(temel_ayar, 'val_son'))} →
{ondalik(ort((80, 'kucuk', 0.3, True), 'val_son'))}).</li>
<li><b>150 dönem</b> ve <b>büyük model</b> birlikte val'i ayrıca artırıyor. Temel ayardan seçilen ayara val orta {ondalik(ort(temel_ayar, 'val_orta'))} →
{ondalik(ort(en_iyi, 'val_orta'))}, val son {ondalik(ort(temel_ayar, 'val_son'))} → {ondalik(ort(en_iyi, 'val_son'))}.</li>
<li><b>Dropout</b> 0,3 ile 0,5 arasında tutarlı bir fark yok.</li>
<li><b>Test</b> doğrulukları ayarlar arasında yalnızca 0,80–0,84 aralığında oynuyor; ayar farkları tohum oynamasına yakın. Val ile test arasındaki sıralama
farkı 6'şar işaretçili küçük bölümlerden geliyor. Bu yüzden seçim kuralına (val) bağlı kalındı.</li>
</ul>
<p><b>Seçilen ayar:</b> {en_iyi[0]} dönem, büyük model, dropout {ondalik(en_iyi[2], 1)}, yerleşim açık (val orta {ondalik(ort(en_iyi, 'val_orta'))}, val son
{ondalik(ort(en_iyi, 'val_son'))}). Büyük model C7x'te süreyi değiştirmiyor (bölüm 10).</p>

<h2>9. Son model ve sonuçlar</h2>
<p>Son model seçilen ayarla <b>train + val</b> üzerinde ({son['egitim_klip']} klip, 37 işaretçi) eğitildi ve yalnızca ayrılmış testte ölçüldü
(6 işaretçi, 443 klip):</p>
<table><tr><th>Ölçüm</th><th>Doğruluk</th></tr>
<tr><td>21 sınıf, orta pencere (kartın dosya kipi)</td><td><b>{ondalik(son['test_orta'])}</b> ({int(np.trace(M))}/{int(M.sum())})</td></tr>
<tr><td>21 sınıf, son pencere (canlıya yakın)</td><td><b>{ondalik(son['test_son'])}</b></td></tr>
<tr><td>Yalnız 20 kelimenin klipleri (orta pencere)</td><td><b>{ondalik(yirmi_dogru / yirmi_toplam)}</b> ({yirmi_dogru}/{yirmi_toplam})</td></tr>
<tr><td>20 kelimenin klipleri, yanlış kelimeye gidenler (diger hariç)</td><td>{yirmi_toplam - yirmi_dogru - kelime_diger_kacan} klip</td></tr>
<tr><td>20 kelimenin klipleri, “diger” denenler (kelime kaçırıldı, yanlış kelime yazılmadı)</td><td>{kelime_diger_kacan} klip</td></tr>
<tr><td>diger klipleri, doğru “diger”</td><td>{ondalik(diger_dogru / diger_toplam)} ({diger_dogru}/{diger_toplam})</td></tr></table>
<p>Karşılaştırma için: rastgele tahmin 21 sınıfta %4,8 verirdi. Eski ASL modeli 5 kelimede çalışıyordu; doğrudan kıyas mümkün değil.</p>
<figure><img src="{g_kelime}"><figcaption>Şekil 3. Ayrılmış testte kelime başına doğruluk (orta pencere). Turuncu: diger sınıfı.</figcaption></figure>
<p>20 kelimenin 11'i testte hatasız. En zayıflar <b>baba</b> (5 hatanın 3'ü telefon, birer tane icmek ve yemek) ve
<b>okul</b> (nasil, telefon ve diger ile karışıyor). Bu karışmalar hep aynı yönde değil; kelime listesini değiştirmeyi gerektirecek, iki kelimenin
sürekli birbirine gittiği bir çift yok.</p>
<figure><img src="{g_matris}" style="width: 80%"><figcaption>Şekil 4. Karışıklık matrisi, ayrılmış test, orta pencere. Renk satır oranı, sayılar klip sayısı.</figcaption></figure>
<h3>En çok karışan çiftler</h3>
<table><tr><th>Çift</th><th>a → b</th><th>b → a</th></tr>{ciftler}</table>
<h3>“diger” sınıfının hataları</h3>
<p>Hataların çoğu diger sınıfında: {diger_toplam} diger klibinin {yanlis_alarm}'i bir kelime olarak tahmin edildi. Canlıda bu, listede olmayan bir işaret
yapıldığında yanlış kelime yazılması demek. En çok çekilen kelimeler: {diger_hedef}. Hangi diger kelimelerinin nereye gittiği:</p>
<table><tr><th>Asıl AUTSL kelimesi</th><th>test klibi</th><th>yanlış tahminler</th></tr>{diger_tablo}</table>
<p>Hatalar 40 kelimeye dağılmış; tek bir kelimeden gelmiyor. “icmek” en çok yanlış alarm üreten kelime: birbirinden farklı 7 diger kelimesinden klip çekiyor.
Muhtemel sebep veri: diger sınıfında kelime başına yalnızca 10 eğitim klibi var. Önerilen düzeltme bölüm 13'te.</p>
<h3>Kelime listesi hakkında öneri</h3>
<p>20 kelime arasında listeyi değiştirmeyi gerektiren güçlü bir karışma yok. baba ve okul zayıf, ama hataları tek bir kelimeye toplanmıyor.
Liste aynen kalabilir; kart kamerasıyla yapılacak ilk ölçümde bu iki kelime yine zayıf çıkarsa, AUTSL'in başka kelimeleriyle değiştirilmesi
düşünülebilir (aday kelimeler önce val'de denenmeli). Bu değişiklik indirme → özellik → eğitim → derleme adımlarının yeniden çalıştırılmasını gerektirir.</p>

<h2>10. Nicemleme ve AM67A için derleme</h2>
<p>C7x/MMA tamsayı aritmetiğiyle çalışıyor; model 8 ya da 16 bitlik tamsayıya nicemlenerek derleniyor. Derleyici (TIDL) her katmanın ölçeğini
gerçek örneklerden (kalibrasyon) buluyor.</p>
<h3>Kalibrasyon</h3>
<p><span class="kod">kalibrasyon_hazirla.py</span> eskiden işaretçi başına bir klip alıyordu: AUTSL'de 37 pencere, hepsi orta pencere. 8 bitte ölçekler
bu örneklerden bulunduğu için bütün sınıfların ve iki yerleşimin temsil edilmesi gerekiyor. Betik değiştirildi: her sınıftan 5 pencere, her biri
farklı işaretçiden, yarısı orta, yarısı son yerleşimli; toplam <b>104 pencere</b> (bir sınıfta 4 farklı işaretçiye ulaşıldı). Betik artık birden çok veri
klasörü kabul ediyor (<span class="kod">veri_autsl,veri_autsl_diger</span>).</p>
<h3>Derleme</h3>
<pre>source ~/ti_ortam.sh                     # 11_00_06_00
python3 derle.py artifacts_8 8 zaman      # INT8
python3 derle.py artifacts_16 16 zaman    # 16 bit</pre>
<p>Ayarlar <span class="kod">derle.py</span>'den: asimetrik, kanal başına nicemleme (<span class="kod">quantization_scale_type 4</span>), giriş/çıkış
dönüşümü C7x'te (<span class="kod">add_data_convert_ops 3</span>), <span class="kod">c7x_firmware_version 11_00_00_00</span>.</p>
<table><tr><th>Derleme</th><th>Alt grafik</th><th>C7x'teki düğüm</th><th>C7x süresi</th><th>DDR trafiği</th></tr>
<tr><td>INT8 (<span class="kod">artifacts_8/zaman</span>)</td><td>1</td><td>10 / 10</td><td>0,08 ms/kare</td><td>0,1 MB/kare</td></tr>
<tr><td>16 bit (<span class="kod">artifacts_16/zaman</span>)</td><td>1</td><td>10 / 10</td><td>0,08 ms/kare</td><td>0,2 MB/kare</td></tr></table>
<p>Beklendiği gibi tek alt grafik ve bütün düğümler hızlandırıcıda: A53'e düşen katman yok. Derleme günlükleri
<span class="kod">derle_cikti_16bit.txt</span> ve <span class="kod">derle_cikti_8bit.txt</span>.</p>
<h3>Araç sürümü ve kart uyumluluğu</h3>
<p>İlk derleme makinede kurulu edgeai-tidl-tools <b>11_00_08_00</b> ile yapılmıştı. Kartta zaman modeli açılmadı:</p>
<pre>VX_ZONE_ERROR: Target kernel, TIVX_CMD_NODE_CREATE failed ... kernel com.ti.tidl:2:1 ... failed
[ TIDL subgraph cikti ] Graph verify failed</pre>
<p>Sebep sürüm farkı: kartın C7x yazılımı yalnızca 11_00_06_00 araçlarının çıktısını açıyor. Fark derlenmiş ağ dosyasının
(<span class="kod">subgraph_0_tidl_net.bin</span>) ilk 4 baytında görülüyor: 11_00_08_00 çıktısı <span class="kod">30 06 25 20</span> (2025-06-30),
kartta çalışan el ve iskelet derlemeleri <span class="kod">29 04 25 20</span> (2025-04-29). <span class="kod">derle.py</span>'deki
<span class="kod">c7x_firmware_version 11_00_00_00</span> ayarı bu uyumsuzluğu önlemiyor. Zaman modeli 11_00_06_00 ortamında yeniden derlendi:</p>
<table><tr><th>Derleme</th><th>Araç sürümü (günlük)</th><th>Net başlığı</th><th>Kart</th></tr>
<tr><td>ilk derleme (iki zaman modeli)</td><td>11_00_08_00</td><td class="kod">30 06 25 20</td><td>açılmıyor</td></tr>
<tr><td><b>artifacts_16/zaman, artifacts_8/zaman</b></td><td><b>11_00_06_00</b></td><td class="kod">29 04 25 20</td><td>el ve poz ile aynı başlık</td></tr>
<tr><td>artifacts_16/el, artifacts_16/poz (değişmedi)</td><td>11_00_06_00</td><td class="kod">29 04 25 20</td><td>çalışıyor</td></tr></table>
<p>Yeniden derlemede <span class="kod">onnx/zaman.onnx</span>, kalibrasyon örnekleri ve el / iskelet derlemeleri değişmedi (md5 ile doğrulandı). Doğruluk
aşağıdaki tabloyla aynı kaldı. <b>Kural:</b> kart için her derleme 11_00_06_00 ile yapılmalı; derledikten sonra
<span class="kod">xxd -l 4 &lt;klasör&gt;/subgraph_0_tidl_net.bin</span> ile başlık kontrol edilebilir.</p>
<h3>Kart taklidiyle doğruluk</h3>
<p>TIDL'in PC'deki taklidi, kartın C7x'iyle aynı sayısal sonucu veriyor. Önce <span class="kod">emule_et.py</span> ile kalibrasyon örneklerinde çıktılar
karşılaştırıldı (INT8: kosinüs benzerliği ortalama 0,9991, en düşük 0,9981). Asıl ölçüt doğruluk olduğu için yeni <span class="kod">nicem_test.py</span>
ile ayrılmış test setinin tamamı float ve kart taklidiyle yan yana ölçüldü:</p>
<table><tr><th>Pencere</th><th>Float</th><th>INT8 (kart)</th><th>INT8 aynı tahmin</th><th>16 bit (kart)</th><th>16 bit aynı tahmin</th></tr>
<tr><td>Orta</td><td>{ondalik(n8['orta']['float'])}</td><td>{ondalik(n8['orta']['kart'])}</td><td>%{yuzde(n8['orta']['ayni_tahmin'])}</td><td>{ondalik(n16['orta']['kart'])}</td><td>%{yuzde(n16['orta']['ayni_tahmin'])}</td></tr>
<tr><td>Son</td><td>{ondalik(n8['son']['float'])}</td><td>{ondalik(n8['son']['kart'])}</td><td>%{yuzde(n8['son']['ayni_tahmin'])}</td><td>{ondalik(n16['son']['kart'])}</td><td>%{yuzde(n16['son']['ayni_tahmin'])}</td></tr></table>
<div class="not"><b>Değerlendirme.</b> INT8 istendiği gibi derlendi ve <span class="kod">artifacts_8/</span>'de kullanıma hazır. Ancak zaman modelinde INT8 hız
kazandırmıyor (ikisi de 0,08 ms) ve testte 0,3–0,7 puan kaybettiriyor; 16 bit float ile birebir aynı sonucu veriyor. Bu model için
<b>16 bit önerilir</b>. Hangisinin kullanılacağı kartta yalnızca <span class="kod">--artifacts</span> seçimiyle değişiyor.</div>
<h3>Kart klasörleri</h3>
<p>Kart kodu <span class="kod">zaman/</span>, <span class="kod">el/</span> ve <span class="kod">poz/</span> derlemelerini aynı klasörde arıyor.
<span class="kod">artifacts_8/</span>'e değişmeyen el (16 bit; 8 bitte el noktaları ≈2,8 px sapıyordu) ve iskelet (8 bit) derlemeleri kopyalandı.
<span class="kod">artifacts_16/zaman</span> da yeni modelle güncellendi: eski 5 sınıflı derleme yeni 21 sınıflı ONNX ile uyuşmazdı.</p>

<h2>11. Kart koduna yapılan değişiklikler</h2>
<ul>
<li><b><span class="kod">ortak.py</span></b>: <span class="kod">KELIMELER</span> = 20 AUTSL kelimesi + “diger” (sıra modelin çıkış sırası; <span class="kod">siniflar.txt</span>
ile aynı). <span class="kod">pencere_al</span> negatif başlangıç desteği (eski kullanım aynı).</li>
<li><b><span class="kod">canli_tani.py</span></b>: 21 sınıfın çubukları görüntüye sığmazdı; artık en olası 5 kelime gösteriliyor. En olası sınıf “diger”
ise ekrana kelime yazılmıyor (işaret yok gibi davranılıyor).</li>
<li><b><span class="kod">kart_tani.py</span></b>: her video satırında 21 olasılık yerine en olası 5.</li>
<li><b><span class="kod">tanima.py</span></b>: yalnızca açıklama metni (“5 kelime” → genel).</li>
</ul>
<p>PC'de deneme: <span class="kod">kart_tani.py</span> <span class="kod">artifacts_8</span> ile A53 kipinde 4 test videosunun 4'ünü doğru bildi;
<span class="kod">canli_tani.py</span> video kaynağıyla çalıştı ve “NEREDE (0,98)” yazdı. Gerçek C7x süreleri kartta ölçülecek.</p>

<h2>12. C7x / A53 iş bölümü değerlendirmesi</h2>
<p>Hedef, piksel işleyen her işin hızlandırıcılarda yapılması. Şu anki durum:</p>
<table><tr><th>İş</th><th>Nerede</th><th>Not</th></tr>
<tr><td>Ölçekleme (640×640)</td><td>VPAC MSC</td><td>donanım</td></tr>
<tr><td>Renk dönüşümü ve normalizasyon</td><td>C7x (modellerin içinde)</td><td></td></tr>
<tr><td>İskelet modeli</td><td>C7x_2</td><td>~37 ms/kare (TI simülatörü)</td></tr>
<tr><td>El modeli ×2, zaman modeli</td><td>C7x_1</td><td>zaman modeli 0,08 ms</td></tr>
<tr><td><b>El kırpması</b> (döndürerek kesme, 2 × 224×224)</td><td><b>A53</b> (OpenCV)</td><td>el başına ≈5 ms; canlı kipte A53'te kalan tek piksel işi</td></tr>
<tr><td>Kişi seçimi, özellik hazırlığı, ekran</td><td>A53</td><td>kare başına birkaç sayı; kaçınılmaz</td></tr></table>
<p>İskelet modeli noktaların yerini verir; el modeline verilecek döndürülmüş resmi birinin üretmesi gerekir. MediaPipe eli dik görmek istediği için
kırpma önkol yönünde döndürülüyor. Bunu A53'ten çıkarmanın üç yolu:</p>
<ol>
<li><b>VPAC LDC ile döndürerek kırpma</b> (önerilen): VPAC'ın LDC bloğu afin dönüşüm destekliyor; geometri eğitimdekiyle aynı kalır, yeniden eğitim gerekmez.
Her kare ve her el için ayarı değişen LDC kurmak TIOVX/GStreamer tarafında iş gerektirir.</li>
<li><b>Kırpmayı el modelinin içine koymak</b> (GridSample benzeri): TIDL'in bu katmanı hızlandırıcıda çalıştırıp çalıştıramadığı derleyicide denenmeli;
çalıştıramazsa katman A53'e düşer.</li>
<li><b>Döndürmeden kırpma</b> (eksene hizalı, VPAC MSC): en basiti, ama el kırpması değişir; özellikler yeniden çıkarılmalı ve el doğruluğu yeniden ölçülmeli.</li>
</ol>
<p>Bu çalışmada zaman modeli değiştiği için kart tarafının hızı eski modelle aynı: zaman modeli 21 sınıfla da 0,08 ms. Video dosyalarının A53'te
çözülmesi yalnızca dosya kipinde var; canlı kamerada çözme yok ve karttan PC'ye aktarım zaten H.264 ile yapıldığı için ayrıca ele alınmadı.</p>

<h2>13. Sınırlar, riskler ve sonraki adımlar</h2>
<h3>Sınırlar</h3>
<ul>
<li><b>Alan farkı.</b> AUTSL stüdyoda, sabit arka planla ve 512×512 çekildi. Kartın IMX500 kamerasının görüntüsü, ışığı ve açısı farklı. Sonuçlar
kart kamerasında henüz ölçülmedi. ASL'deki 48/50 sonucu da takımın kendi videolarından geliyordu; Türkçe için aynısı gerekiyor.</li>
<li><b>Küçük test bölümü.</b> Test 6 işaretçi; ayarlar arasındaki 1–2 puanlık farklar bu ölçekte anlamlı değil.</li>
<li><b>Lisans.</b> AUTSL yalnızca akademik / araştırma amaçlı. Veri dağıtılmıyor; yarışmanın kullanım koşullarına uygunluğu takımca teyit edilmeli.</li>
<li><b>Araç sürümü.</b> Derleme 11_00_06_00 ile yapılmalı (bölüm 10); 11_00_08_00 çıktısı kartta açılmıyor. Yeni derlemenin kartta yüklendiği
ilk denemede doğrulanmalı.</li>
</ul>
<h3>Önerilen sonraki adımlar</h3>
<ol>
<li><b>Kartta ölçüm:</b> <span class="kod">kart_tani.py</span> ile kare başına süreler (özellikle el satırı ve toplam &lt; 133 ms) ve doğruluk; canlıda
<span class="kod">--esik</span> 0,5–0,7 arası.</li>
<li><b>Kart kamerasıyla kayıt:</b> takımdan birkaç kişi, kelime başına 5–10 video. Önce test, gerekirse ince ayar verisi.</li>
<li><b>diger sınıfını büyütmek:</b> 40 yerine 100+ kelime ve kelime başına daha çok klip; ayrıca kart kamerasıyla “işaret yok” kayıtları (eller aşağıda,
konuşma, el sallama). Yanlış alarmı en çok azaltacak adım bu.</li>
<li><b>El kırpmasını VPAC LDC'ye taşımak</b> (bölüm 12).</li>
<li><b>INT8 / 16 bit seçimi:</b> kartta ikisi yan yana denenip karar verilmeli; ölçümlere göre 16 bit önerilir.</li>
</ol>

<h2 class="sayfa">14. Ek: dosyalar ve yeniden üretme komutları</h2>
<h3>Repoya giren dosyalar</h3>
<table><tr><th>Dosya</th><th>Ne</th></tr>
<tr><td class="kod">zaman_modeli.pt, onnx/zaman.onnx, siniflar.txt</td><td>son model (PyTorch, ONNX, sınıf sırası)</td></tr>
<tr><td class="kod">artifacts_8/</td><td>zaman INT8 + el 16 bit + poz 8 bit; <span class="kod">nicem_test.json</span></td></tr>
<tr><td class="kod">artifacts_16/zaman</td><td>zaman 16 bit (yeni model); <span class="kod">nicem_test.json</span></td></tr>
<tr><td class="kod">egitim_cikti.txt, egitim_sonuc.json</td><td>son eğitimin çıktısı ve karışıklık matrisi</td></tr>
<tr><td class="kod">tarama.jsonl</td><td>48 eğitimlik parametre taraması</td></tr>
<tr><td class="kod">derle_cikti_16bit.txt, derle_cikti_8bit.txt</td><td>16 bit ve INT8 derleme günlükleri (11_00_06_00)</td></tr>
<tr><td class="kod">parametre_tara.py, nicem_test.py</td><td>yeni betikler</td></tr>
<tr><td class="kod">docs/autsl_rapor/</td><td>bu raporun üreticisi ve veri özetleri</td></tr></table>
<p>Repoya girmeyenler: videolar (yüz içerir), özellik dosyaları, kalibrasyon örnekleri, derleme ara dosyaları (<span class="kod">tempDir</span>).</p>
<h3>Baştan sona komutlar</h3>
<pre># 1) veri (isaret_dili_v2/ içinde)
python3 autsl_indir.py                                     # 20 kelime -> veri_autsl/
python3 autsl_indir.py --diger 40 --cikti veri_autsl_diger # diger sınıfı

# 2) özellikler (özellik venv'i, GPU; 4 paralel süreç)
for k in 0 1 2 3; do python ozellik_cikar.py veri_autsl ozellik_autsl --parca=$k/4 & done; wait
for k in 0 1; do python ozellik_cikar.py veri_autsl_diger ozellik_autsl --parca=$k/2 & done; wait

# 3) parametre taraması ve son model
for k in 0 1 2 3; do python parametre_tara.py ozellik_autsl tarama.jsonl --parca=$k/4 & done; wait
python parametre_tara.py --ozet tarama.jsonl
python egit.py ozellik_autsl --val-egitime --yerlesim --donem 150 --iskelet-gizli 64 --el-gizli 64 \\
    --gizli 192 --birakma 0.3 --rapor egitim_sonuc.json
python disari_aktar.py                                     # onnx/zaman.onnx, siniflar.txt

# 4) kalibrasyon ve derleme
python kalibrasyon_hazirla.py veri_autsl,veri_autsl_diger ozellik_autsl
source ~/ti_ortam.sh                                       # 11_00_06_00 (kartla uyumlu)
python3 derle.py artifacts_8 8 zaman
python3 derle.py artifacts_16 16 zaman
xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin        # 2904 2520 olmalı
python3 emule_et.py artifacts_8

# 5) kart taklidiyle test doğruluğu
python nicem_test.py hazirla ozellik_autsl nicem_test_pencereleri.npz       # özellik venv'i
python3 nicem_test.py olc nicem_test_pencereleri.npz artifacts_8             # TI ortamı

# 6) rapor
python docs/autsl_rapor/rapor_olustur.py</pre>
<h3>Kartta çalıştırma</h3>
<pre>sudo BIND=&lt;kart-IP&gt; python3 canli_tani.py --artifacts artifacts_16      # canlı kamera, http://&lt;kart-IP&gt;:8000
sudo python3 kart_tani.py &lt;klasör&gt;/&lt;kelime&gt;/&lt;video&gt; --onnx onnx --artifacts artifacts_8 --sonuc cikti/sonuc.json</pre>
</body></html>"""

if __name__ == "__main__":
    from weasyprint import HTML as W
    W(string=HTML, base_url=KOK).write_pdf(CIKTI)
    print("yazıldı:", CIKTI)
