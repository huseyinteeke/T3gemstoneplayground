# İskeletten bağımsız el bulucu (avuç bulucu)

Sorun ([SORUNLAR.md](SORUNLAR.md)): kartın kamerası yakın ve alçakken dirsekler kadraj dışında kalıyor. Eski yol
(`ortak.el_kutulari`) el kutusunu dirsek -> bilek yönünden kurduğu için dirsek yokken kutu yanlış yere, çoğunlukla
avucun altına düşüyor ve el modeli eli kaybediyor. 8 bit nicemleme ya da iskelet modeli sorunun nedeni değil.

## Ne yapıldı

| Parça | Dosya | Nerede çalışır |
|---|---|---|
| MediaPipe palm detection (full, 192x192, Apache 2.0) + önünde küçültme ve renk dönüşümü | `avuc_hazirla.py` -> `onnx/avuc.onnx` | C7x_2, iskeletten hemen sonra |
| Çapa çözme, ağırlıklı NMS, el kırpması (ROI), sol/sağ, takip | `el_bulucu.py` | A53 (numpy, < 1 ms) |
| Ölçüm: eski ve yeni yol aynı karelerde | `el_bulucu_olc.py` | PC |

- Giriş, iskelet modelinin girişiyle aynı tampondur (640x640 NV12, görüntü sol üstteki 512x512'de). Sol üstteki 512x512
  sabit ağırlık matrisleriyle 192x192'ye küçültülür (alan ortalaması, `Y = A · Y · Aᵀ`). Ek bir VPAC çıkışı gerekmez.
- Sondaki Transpose/Reshape/Concat çıkarıldı: model 4 ham evrişim çıkışı verir, A53'te `avuc_ham()` birleştirir.
- Kanal ekseninde sıfır dolgu (Pad) TIDL'de desteklenmediği için eşdeğer 1x1 evrişimle değiştirildi; bu yapılmadan
  model 4 alt grafiğe bölünüyordu. Şimdi 1 alt grafik, 144/144 düğüm C7x'te.
- Derleme: `python3 derleme/derle.py artifacts_16 8 avuc` (TIDL 11_00_06_00, ağ başlığı `29 04 25 20`). Gövde 8 bit, ön kısım
  ve çıkış evrişimleri 16 bit. TI'ın başarım simülatörüne göre C7x'te **4,7 ms/kare** (bütçe 10-15 ms).
  Kalibrasyon: `python derleme/kalibrasyon_hazirla.py autsl --avuc` (24 kare, yarısı kırpılmış kadraj).
- Kırpmanın biçimi `ortak.el_kutulari` ile aynıdır: `[sol, sağ]`, her biri `(cx, cy, kenar, açı)` ya da `None`.

### Kırpmanın seçimi (her el için sırayla)

1. **Takip**: önceki karede el bulunduysa (el modeli "el var" >= 0,5), kırpma o karenin el noktalarından kurulur
   (MediaPipe'ın yolu: ölçek 2,0, parmaklar yönünde 0,1 kaydırma).
2. **Avuç bulucu**: el kaybolduysa avuç tespitinden (ölçek 2,6, kayma 0,5; dönüş bilekten orta parmak tabanına).
   Kişi kutusunun dışındaki avuçlar atılır. En çok 2 avuç; sol/sağ en yakın iskelet bileğine göre, bilek görünmüyorsa
   gövde ortasına göre (kamera aynalı değil: kişinin solu görüntünün sağında).
3. **İskelet yedeği**: ikisi de yoksa ve o kolun dirseği görünüyorsa (güven >= 0,3) eski yolun kutusu. Dirseksiz
   yedekler (omuz -> bilek) kullanılmaz, çünkü sorun tam olarak onlardı.

Aynı el iki tarafa birden atanmaz. Zaman modeli bu yolla eğitildi; kartta takıldığı için (aşağıda) kart betiklerinde
varsayılan şimdilik `--el-bulucu iskelet_takip` (avuç bulucusuz: takip, sonra iskelet). `--el-bulucu avuc` bu yolu seçer, `--takipsiz` yalnız avuç bulucuyu, `--el-bulucu iskelet`
eski yolu kullanır (`kart_tani.py`, `canli_tani.py`, `canli.py`, `test_et.py`).

## Ölçümler (AUTSL test, eğitimde olmayan 6 işaretçi; PC, float)

"El bulma": iskeletin bileği görünen (güven >= 0,2) el-karelerde el modelinin eli bulduğu oran ("el var" >= 0,5).
Bölgeler: *yüze yakın* (bilek burna 0,9 omuz genişliğinden yakın ya da omuz çizgisinin üstünde), *yüz önü* (bilek
burna 0,5 omuzdan yakın: el yüzü örtüyor), *baş üstü* (bilek burun hizasının üstünde). Bulunan elin doğru el olma oranı
(el noktalarının bileği iskeletin bileğine yarım omuzdan yakın) bütün yöntemlerde 0,96-1,00.

Kartın koşulu taklit edildi: görüntünün yalnız üstteki %62'si (omuzlar görüntünün alt %20'sinde, kartla aynı) ve
dirsek güvenleri sıfır. Yalnız kırpmak yetmiyor: iskelet modeli dirsekleri gri dolgu alanında uydurmaya devam
ediyor (güven ortalaması 0,41; kartta 0,01-0,14).

102 klip (`el_bulucu_olc.py ... --sinir 102`):

| Koşul | Yöntem | tümü | yüze yakın | yüz önü | baş üstü |
|---|---|:---:|:---:|:---:|:---:|
| Kart gibi (kırpık, dirseksiz) | iskelet (eski) | 0,282 | 0,410 | 0,531 | 0,409 |
| | avuç | 0,489 | 0,516 | 0,551 | 0,273 |
| | **takip + avuç (+ iskelet yedeği)** | **0,521** | **0,596** | **0,673** | **0,591** |
| Kırpık, dirsek uyduruluyor | iskelet (eski) | 0,521 | 0,631 | 0,612 | 0,409 |
| | **takip + avuç + iskelet yedeği** | **0,605** | **0,739** | **0,918** | **0,591** |
| Tam kare (AUTSL) | iskelet (eski) | 0,769 | 0,694 | 0,550 | 0,500 |
| | **takip + avuç + iskelet yedeği** | **0,811** | **0,816** | **0,700** | **0,500** |

Seçilen birleşim üç koşulun hepsinde en iyi ya da en iyiye yakın. Kart gibi koşulda iskelet yedeği hiç devreye
girmez ve sonuç takip + avuç'a iner. Takipsiz avuç bulucu yüze yakın ellerde zayıf: avuç yüzün önündeyken
kaçırılıyor, takip bunu kapatıyor.

Denenip bırakılan: avuç modelini daha büyük girişle çalıştırmak (256, 320, 384). Eller büyüyünce bulma oranı arttı
sanılıyordu, ölçümde düştü (yüze yakın: 192'de 0,77, 384'te 0,53).

## Zaman modelinin yeniden eğitimi (10 Aralık 2026)

El özellikleri kırpma kenarına bölündüğü için yeni kırpmayla özellikler yeniden çıkarıldı (3658 klip, üç tür: q90,
avuc, avuct) ve zaman modeli yeniden eğitildi. Önceki v3 modeli yeni kırpmanın özellikleriyle 0,882 -> 0,781'e
düşüyordu: yeniden eğitim şart.

| Model (AUTSL test: 306 kelime + 120 işaret olmayan) | 19 kelime | İşaret olmayana "işaret yok" | Genel |
|---|:---:|:---:|:---:|
| **S5: takip + avuç + iskelet yedeği (son model)** | **0,925** | **0,792** | **0,887** |
| S4: aynı veri, eski kırpma | 0,954 | 0,692 | 0,880 |
| Önceki v3 modeli | 0,882 | 0,775 | 0,852 |

Gruplu çapraz doğrulama (37 işaretçi, 5 kat, 2 tohum, 60 dönem): S4 0,851; S5 0,855; S5a (yalnız avuç) 0,853;
"el var" eşiği 0,4: 0,850; 0,3: 0,849. Farklar tohumlar arası farktan (~1,3 puan) küçük: AUTSL doğruluğu düşmedi,
eşik 0,5'te kaldı. Zaman modeli derlemesi: 30/31 düğüm C7x'te (son Gemm bilerek A53'te), kart taklidinde 50/50 aynı karar.

## Açık iş: avuç bulucu kartta takılıyor (11 Aralık 2026)

> Güncel (11 Aralık akşam): çözüldü; aşağıdaki "Kartta sonuç: `avuc_d`" bölümüne bak. Bu bölüm geçmiş için duruyor.

Avuç bulucu 1 alt grafikte, 144/144 düğüm C7x'te derlendi (8 bit, ön kısım ve çıkışlar 16 bit; başlık 29 04 25 20).
TIDL derlerken her PReLU için "bias cannot be found ... Random bias" uyarısı veriyor; PC'deki TIDL taklidi bu modelde
kare başına dakikalar sürdüğü için etkisi ölçülemedi.

Kartta denendi: `--el-bulucu avuc` ile **ilk karede C7x çağrısı geri dönmüyor** (0 FPS). Bu yüzden kart betiklerinde
varsayılan iskelet yolu. Yapılacak: PReLU'yu Relu + Mul (eğim) + Add ile yeniden yazıp derlemek
(`derleme/avuc_hazirla.py`, `mediapipe()`) ya da avucu 16 bit derlemek; sonra kartta
`sudo python3 kart/kart_tani.py <videolar> --el-bulucu avuc` ile el bulma oranı ve `kare_basina_avuc_ms`,
`--el-bulucu iskelet` ile karşılaştırma. Taklit betikleri PC'de, git dışında (~/isaret_v3_calisma/betikler/).

### Denemeler: takılmaya karşı derlemeler (11 Aralık 2026)

Kart TIDL 11_00_06_00'a kilitli. TI'ın bu sürümde açık bilinen hataları: TIDL-8902/4271 (asimetrik ya da standart
dışı dolgulu Conv yalnız kartta takılır; 11_02_20'de düzeldi), TIDL-2990 (PReLU eğimi yanlış okunur, "Random bias";
11_01_05'te düzeldi). `onnx/avuc.onnx`'te Pad düğümü yok (kanal dolgusu `avuc_hazirla.py`'de 1x1 Conv'a çevrili);
**5 asimetrik dolgulu Conv** (5x5, adım 2, pads [1,1,2,2]: ilk evrişim ve depthwise_conv2d_4/9/14/19) ve **31 PRelu**
(eğim [C,1,1]; 13x256, 8x128, 5x64, 5x32 kanal) var.

`avuc_c` = `python derleme/avuc_hazirla.py --yeniden-yaz` -> `onnx/avuc_c.onnx`, matematiksel olarak eşdeğer:
asimetrik 5x5 adım 2 -> 7x7 çekirdek (başa 2 sıfır satır/sütun) + simetrik dolgu 3 (adım 2'de simetrik dolgu +
dilimleme ızgarayı kaydırır; 7x7 pencereyi birebir korur); PRelu -> Add(Mul(Relu(x), 1-a), Mul(x, a)), a sabit
[1,C,1,1] (Sub yok). Float karşılaştırma, 24 kalibrasyon karesi: ham çıktı farkı ≤ 1,2e-4, çözülmüş avuçlar aynı
(skor/kutu farkı ≤ 7e-7).

Derlemeler (`python3 derleme/derle.py artifacts_16 8 avuc_a,avuc_c` ve `... 16 avuc_c16`; hepsi başlık
`29 04 25 20`). Taklit: `python3 derleme/avuc_emule.py <derleme> --kare 0` (24 kalibrasyon karesi, float'ın 31 avucu,
kutu kenarının yarısı içinde en yakın eşleşme):

| Klasör | ONNX | Ne | Alt grafik | C7x'te düğüm | C7x süresi (simülatör) | "Random bias" | Taklit: bulunan avuç | Merkez farkı ort / en çok | Skor düşüşü |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `avuc` | avuc.onnx | bugünkü (kartta takılan) | 1 | 144/144 | — | var (her PRelu) | taklit kare başına dakikalar | — | — |
| `avuc_a` | avuc.onnx | bugünkü, `deny_list:layer_type` PRelu | 16 (sınır) | 63/144 | 6,0 ms + A53 | yok | 24/31 (+2 fazla) | 3,6 / 12,0 px | 0,062 |
| `avuc_c` | avuc_c.onnx | yeniden yazım, 8 bit (ön kısım + çıkışlar 16 bit) | 1 | 237/237 | 17,4 ms | yok | **19/31** (+2 fazla) | 7,9 / 17,4 px | 0,108 |
| `avuc_c16` | avuc_c.onnx | yeniden yazım, 16 bit | 1 | 237/237 | simülatör veremedi | yok | **30/31** | **0,6 / 2,4 px** | 0,004 |

- `avuc_b` (Pad'ler CPU'da) üretilmedi: modelde Pad düğümü yok.
- Yeniden yazılmış modelin taklidi kare başına < 0,5 s; bugünkü modelinki dakikalar. Taklitteki bu yavaşlık kartta
  "ilk C7x çağrısı geri dönmüyor" belirtisiyle tutarlı (asimetrik dolgu yolu).
- `avuc_c` 8 bitte avuçların üçte birini kaybediyor: 8 bit nicemleme bu modele yetmiyor (yeniden yazım float'ta
  birebir). `avuc_c16` float'a çok yakın; kartta önce bu denenmeli, süresi kartta ölçülmeli (C7x_2'de iskeletle
  aynı çekirdek: iskelet 43 ms + avuç).
- `avuc_a` kartta takılmayı ayırmak için (PRelu mu, dolgu mu): 81 düğüm A53'te, yavaş olur.
- 8 bitte "Invalid Layer Name on_/renk/Conv_output_0, on_/Transpose_output_0": 16 bit listesindeki iki ön kısım
  adı TIDL'in birleştirdiği katmanlarda yok (bugünkü derlemede de var).
- Kart tarafı: `iskelet_takip_avuc` için `onnx/avuc_d.onnx` + `artifacts_16/avuc_d` (aşağıdaki bölüm).

### Kartta sonuç (11 Aralık 2026): `avuc_d` ve `iskelet_takip_avuc`

`avuc_c`/`avuc_c16` kartta yanlış sonuç veriyordu (183 avuçtan 21 ve 3). Kesit deneyi (`onnx/avuc_kes/`,
`deneyler/ara_karsilastir.py`) bozulmanın ilk kesitte, giriş hazırlığındaki `A·Y·Aᵀ` MatMul küçültmesinde
başladığını gösterdi (taklitte doğru, kartta yanlış). Küçültme modelden çıkarıldı: A53'te `cv2.resize(INTER_AREA)`
(`el_bulucu.avuc_girisi_192`, ~0,3 ms), yeni model `onnx/avuc_d.onnx` (`avuc_hazirla.py --dis-kucultme`; kesitleri
`onnx/avuc_kes_d/`). Kartta bütün kesitler float ile aynı (korelasyon ≥ 0,998).

`sudo python3 deneyler/avuc_kart_dene.py <video> --artifacts artifacts_16/avuc_d --onnx onnx/avuc_d.onnx --kare 20`,
5 AUTSL klibi, float'ın 185 avucuna göre:

| Derleme | Kartın bulduğu | Ort. IoU | Süre (C7x_2, kopyalama dahil) |
|---|---|---|---|
| `artifacts_16/avuc_d` (16 bit) | **183/185** | 0,96 | 48 ms |
| `artifacts/avuc_d` (8 bit) | 120/185 | 0,49 | 20 ms |

PC taklidi aynı sırayı veriyordu (`derleme/avuc_emule.py avuc_d --kare 0`, 24 kalibrasyon karesi): 16 bit 30/30 avuç
(merkez farkı ort 0,5 px), 8 bit 17/30. `avuc_kes_d` kesitleri taklitte de korelasyon ≥ 0,995. `avuc_d` ile `avuc_c`
float'ta: korelasyon ≥ 0,9988, kutu merkezi ≤ 1,4 px (fark yalnız girişin uint8'e yuvarlanmasından;
`cv2.INTER_AREA` ile matris küçültmesi arasında en çok 0,5 gri seviye).

8 bit kullanılamıyor. 16 bit tam doğrulukta ama iskeletle aynı çekirdekte (C7x_2) art arda: avuçlu kare ~114 ms.
Bu yüzden yalnız kayıpta çalışıyor: **`--el-bulucu iskelet_takip_avuc`** (takip → avuç → iskelet kutusu; avuç bulucu
yalnız takibi kaybolmuş bir elin bileği iskelette görünüyorsa; avuç bulamazsa sonraki 5 karede susar,
`tanima.AVUC_BEKLE`).

| Kartta, 5 AUTSL klibi | `iskelet_takip` | `iskelet_takip_avuc` |
|---|---|---|
| Doğru | 4/5 | **5/5** |
| El başına bulma | %86,3 | %88,7 |
| Hız (kart_tani, çevrimdışı) | ~18,5 FPS | ~14,3 FPS (avuç karelerin %20–30'unda) |

Canlı kamera, 15 dakika (12 954 kare): median **14,4 FPS**, avuç bulucu karelerin **%6**'sında, takılma yok.
Varsayılan hâlâ `iskelet_takip`: canlı doğruluk ölçülmedi (kendi kameramızla 19 kelimenin 18'i tanındı, TAMAM kaçtı;
bkz. SORUNLAR.md), 5 klip küçük örnek. `kart_tani.py` ve `canli_tani.py` "Avuç bulucu (yalnız kayıpta): X/Y karede"
satırı yazar.

## Yeniden üretme

```
python3 egitim/v2_veri_bagla.py ../isaret_dili_v2 autsl          # v2'nin şifresi açılmış klipleri (hastane hariç)
python derleme/avuc_hazirla.py --indir && python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite \
    --output onnx/ti/palm_detection_full.onnx --opset 13 && python derleme/avuc_hazirla.py
python deneyler/el_bulucu_olc.py <test videoları: kelime/video> --kirp 0.62 --dirseksiz --sinir 102 --surec 10
```

## Temizlik: denemeler arşivde (17 Aralık 2026)

Güncel: kart yalnız `avuc_d`'yi (16 bit) kullanır. Yukarıdaki denemelerin dosyaları depodan kaldırıldı; sonuç tabloları
burada duruyor. Dosya gerekirse: `git checkout arsiv/deneme-dosyalari -- isaret_dili_v3/<yol>`.

| Kaldırılan | Neden |
|---|---|
| `artifacts_16/avuc` | kartta ilk C7x çağrısında takılıyor; `--el-bulucu avuc` yalnız PC'de (float) kullanılır |
| `avuc_a`, `avuc_c`, `avuc_c16` | takılmayı ayırma denemeleri; `avuc_c` kartta yanlış sonuç verdi (MatMul küçültmesi) |
| `avuc_kes`, `avuc_kes_d`, `avuc_kes.py`, `kesit_emule.py`, `ara_karsilastir.py` | hatalı katmanı bulan kesit deneyi; sorun çözüldü, yöntem [SORUNLAR.md](SORUNLAR.md)'de |
| `artifacts/avuc_d` (8 bit) | 16 bitten kötü (120/185 avuç) |
| `poz_avuc_dene.py` | iskelet ile avuç bulucunun art arda çalışma denemesi |

`onnx/avuc_c.onnx` bir ara dosyadır: `avuc_d`'yi yeniden üretmek için önce `avuc_hazirla.py --yeniden-yaz` onu yazar.

## Seyrek iskelet denemesi (dal `iskelet-39-kelime`)

Fikir: iskelet modeli iki karede bir çalışır (`--iskelet-her 2`), avuç bulucu iskeletsiz karede C7x_2'de çalışır. İskelet
~48 ms ile en uzun iş; 15 FPS'te kare bütçesi 66,7 ms. Ara karede iskelet özelliği öncekinin aynısıdır, zaman modeli
yeniden eğitilmez.

| İskelet (AUTSL testi, S6b, benzetim) | Tam kadraj | Kart kadrajı | İşaret yok reddi |
|---|---|---|---|
| Her karede | 0,971 | 0,974 | 0,650 |
| Bir öncekini tut | 0,967 | 0,971 | 0,643 |
| Ara değer | 0,974 | 0,971 | 0,652 |

Kartta ölçülmedi; 16-18 FPS beklentisi yalnız hesap. Ana dalda yok.

Güncel (17 Aralık 2026): ekip kliplerinde denendi (PC, float, yeni S7, `iskelet_takip_avuc`, `--yok-kayma 1`; `nasil` ve
`tesekkur` Bünyamin ile Oğuzhan'da hariç, farklı yapıyorlar):

| Kişi | Her karede: kelime / yok | İki karede bir: kelime / yok |
|---|---|---|
| Bünyamin | 70/73, 10/20 | 70/73, 10/20 |
| Oğuzhan | 78/85, 17/20 | 79/85, 18/20 |
| Hüseyin (ayrılmış klipler) | 36/38, 8/8 | 36/38, 8/8 |

331 klibin 3'ünde karar değişti; doğruluk kaybı görülmedi. PC'de toplam süre ~%40 kısa. Karttaki hızı hâlâ ölçülmedi.

Güncel (19 Aralık 2026): Mert'in 136 klibinde (512x288, aynı ayarlar) her karede 102/113 kelime, 10/23 işaret yok; iki karede
bir 103/113, 9/23. PC'de süre ~%27 kısa. Karttaki hızı hâlâ ölçülmedi.
