# İşaret Dili Tanıma: Final Model (v2)

Beş ASL kelimesi (computer, drink, go, help, who) · T3 Gemstone O1 (TI AM67A) · Aralık 2026

| Takımın kendi videoları | Yabancı işaretçiler (kart taklidi) | Çapraz doğrulama | Hızlandırıcıda çalışan |
|:---:|:---:|:---:|:---:|
| **48/50** | **34/41** | **0,84** | **397/397 düğüm** |
| eski model: 32/50 | eski model: 22/41 | eski zincir: 0,52 | iskelet 287, el 100, zaman 10 |

## 1. Ne yapıyor

Videodaki tek işareti tanır. Son 2,1 saniyeyi (16 kare, saniyede 7,5) okur ve beş kelimenin olasılığını verir.
Görüntünün kendisine değil, **vücut iskeletine ve el şekline** bakar: bu yüzden kıyafetten, arka plandan ve
kameranın uzaklığından büyük ölçüde bağımsızdır.

## 2. Kartta zincir

![Kartta zincir](docs/img/zincir.png)

| Birim | İş | Süre |
|---|---|---|
| A53 | Video çözme (PyAV); kişi seçimi, nokta normalizasyonu; iki el kırpması | El kırpması PC'de 3,8 ms/el |
| VPAC (MSC) | Ölçekleme: tam kare → 640 NV12 | Donanım |
| C7x_2 | NV12 → BGR + iskelet modeli (bütün düğümler) | 37 ms/kare (TI simülatörü) |
| C7x_1 | NV12 → RGB + el modeli (iki el) ve zaman modeli (bütün düğümler) | El: kartta ölçülecek · zaman: 0,08 ms |

Renk dönüşümü ve normalizasyon modellerin ilk katmanıdır, C7x'te çalışır. İki C7x ardışık düzendedir: el işlemesi
iskeletin süresine eklenmez (PC'de denendi: üç model birlikte 178 ms, iskelet tek başına 176 ms).

## 3. Model neye bakıyor

![İskelet ve el kırpmaları](docs/img/iskelet_el.png)

| Model | Kaynak | Giriş → çıkış | Hassasiyet |
|---|---|---|---|
| İskelet | TI YOLOX-s-pose-ti-lite, yeniden eğitilmedi | 640×640 NV12 → 17 nokta; üst gövdenin 11'i, omuza göre normalize | 8 bit (TI'ın karışık ayarları) |
| El | MediaPipe hand_landmark_full, yeniden eğitilmedi | 224×224 NV12 → 21 nokta + "el var" | 16 bit (8 bitte ~2,8 px sapma, 16 bitte ~0,8) |
| Zaman | Bu proje için eğitildi, ~37 bin parametre | 16 kare × (34 iskelet + 82 el değeri) → 5 olasılık | 16 bit |

El kırpmasının yerini iskeletin dirsek ve bilek noktaları verir (ayrı bir el bulucu yok). Kırpma önkol yönünde
döndürülür, böylece el şekli kolun duruşundan bağımsız okunur.

## 4. Sonuçlar

![Eski ve final model](docs/img/sonuclar.png)

- **Takımın kendi videoları:** kelime başına 10, eğitimde yok. İki model aynı videolarda (float, PC). Final model
  kart taklidinde de 48/50.
- **Yabancı işaretçiler:** MS-ASL'den 41 klip; işaretçileri eğitimde yok. Modeller kartta çalışacakları nicemlenmiş
  halleriyle (TI TIDL emülasyonu), ham videodan başlayarak.
- **Çapraz doğrulama:** 264 klip, 76 işaretçi; her klip kendi işaretçisini hiç görmemiş bir modelle tahmin edilir.
- p: McNemar kesin testi (aynı videolarda eşleştirilmiş). Üç ölçümde de fark anlamlı.

### Takımın kendi videoları

![Karışıklık matrisleri](docs/img/karisiklik.png)

- Eski modelin computer'daki 10/10'u bir **yanlılık**: kararsız kaldığında computer diyordu, 15 başka videoyu
  computer sandı.
- Final modelin tek hatası **computer → go** (2 video, güven 0,47 ve 0,49). computer'ın doğrularında da güven düşük
  (0,49–0,79); diğer kelimelerde neredeyse hep 0,85'in üstünde.
- **Kart taklidinde de 48/50:** üç model kartta çalışacakları nicemlenmiş halleriyle (TIDL emülasyonu, WSL),
  karışıklık matrisi float'la birebir aynı. Nicemleme bu videolarda hiçbir tahmini değiştirmedi.
- Videolar az sayıda kişiden: hiç görmediği işaretçilerde beklenen doğruluk ~0,83.

## 5. Neyin işe yaradığı

![Kararların etkisi](docs/img/kararlar.png)

| İşe yaradı | İşe yaramadı |
|---|---|
| **Vücut iskeleti** (görüntünün yerine): +22 puan | **Görüntü vektörleri** (MobileNetV2): kişiye özgü ipuçlarını ezberledi, zararlı |
| **El şekli** (ikinci C7x): +10 puan | **15 FPS**: +0,7 puan, anlamlı değil; kart 7,5 FPS'te kaldı |
| **VPAC + model içi normalizasyon**: doğruluk aynı, iş A53'ten hızlandırıcılara geçti | **Kırpma ve renk çeşitlemeleri**: kötüleştirdi |

Veri: WLASL ve MS-ASL'den bu 5 kelimenin 317 klibi, 93 işaretçi (eski model: 72 klip). El şekliyle öğrenme eğrisi
düzleşti; aynı türden ek veri birkaç puandan fazla getirmez.

## 6. Bilinen sınırlar ve sıradaki işler

1. **Kartta henüz çalıştırılmadı.** Gerçek FPS, gecikme, el modelinin 16 bit süresi ve A53'te el kırpmasının süresi
   ölçülecek ([README](README.md)).
2. **"İşaret yok" durumu yok.** Model hep beş kelimeden birini seçer; kimse işaret yapmazken de bir kelime söyler.
   Çözüm: güven eşiği + el ve hareket kapısı (el görünmüyorsa ya da bilekler hareketsizse tahmin yok). İskelet ve
   el çıktıları zaten var; ek model ve kart maliyeti yok. Canlı kamera kipiyle birlikte yapılacak.
3. **computer ↔ go.** En zayıf çift. Birkaç tohumun ortalaması (topluluk) çapraz doğrulamada +1–1,5 puan getiriyor,
   kartta maliyeti yok denecek kadar az.
4. **Tek kişi varsayımı.** Birden çok kişide en büyük kutudaki seçilir; bilek kadraj dışındaysa o el yok sayılır.

## Lisanslar

İskelet modeli TI edgeai-modelzoo'dan (YOLOX türevi: Apache 2.0; TI kodu: BSD-3-Clause; model zoo bu modelleri
"deneme ve geliştirme için" sunar). El modeli MediaPipe Hands (Apache 2.0, Google). Eğitim verisi WLASL ve MS-ASL
(C-UDA; videolar dağıtılmaz). Ayrıntı: [UCUNCU_TARAF.md](UCUNCU_TARAF.md).
