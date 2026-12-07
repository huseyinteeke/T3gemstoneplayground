# Kararların etkisi: v1 → v2

Kararlar (`model_kararlar.txt`): normalizasyon modele, ölçekleme VPAC'a; vücut iskeleti noktaları; aynı 5 kelimeyle
çok daha fazla veri. Sonra: ikinci C7x çekirdeğinde el şekli (MediaPipe el noktaları) ve kare hızının etkisi.
Bu belge her kararın doğruluğa etkisini eski modelle aynı kliplerde ölçer.

**Özet:** son model (B1: iskelet + el noktaları, 7,5 FPS) kart taklidinde ayrılmış testin 41 videosundan 34'ünü
bildi; eski model (v1) 22'sini (p = 0,008). Çapraz doğrulamada (eski zincir, aynı veri) 0,515 → 0,841. El şekli tek başına ÇD'de
+10,6 puan getirdi (p < 0,001). 15 FPS anlamlı fark getirmedi; kart 7,5 FPS'te kaldı.

## Nasıl ölçüldü

- **Veri:** WLASL ve MS-ASL'den bu 5 kelimenin 317 klibi (v1: 72). Aynı videonun iki veri setindeki kopyaları
  görüntü özetiyle bulunup aynı gruba kondu ya da çıkarıldı (`kopya_bul.py`, `haric.json`).
- **Ayrılmış test (41 klip):** MS-ASL'in val ve test bölümleri. Hiçbir modelin eğitiminde yok, işaretçileri eğitim
  havuzunda yok. Eski model (v1) de bu kliplerin hiçbirini görmedi.
- **Çapraz doğrulama (ÇD, 264 klip):** eğitim havuzunda işaretçiye (ve kopyalara) göre gruplu 5 kat: her klip,
  kendi işaretçisini hiç görmemiş bir modelle tahmin edilir. 41 klipten çok daha güvenilir.
- Her deney 3 tohumla eğitildi; tablodaki doğruluk tohum ortalaması. Anlamlılık: McNemar kesin testi
  (klip başına 3 tohumun çoğunluğu), p < 0,05 anlamlı.
- Komut: `python karsilastir.py ozellik ../pilot/onnx/zaman.onnx --haric haric.json` (+ `--deneyler A4i,A5 --ekle`);
  B deneyleri: `--deneyler B0,B1,B2 --ekle --klasor-v3 ozellik_v3`.

## Deney merdiveni

| Deney | Ne değişti | Ayrılmış test (41) | ÇD (264) |
|---|---|---|---|
| A0 | Eski model (v1): 72 klip, A53'te OpenCV ölçekleme ve normalizasyon, yalnız görüntü | 0,537 | — |
| A1 | + 4 kat veri (ön işleme hâlâ eski) | 0,488 | 0,500 |
| A2 | + VPAC ölçekleme taklidi, renk dönüşümü ve normalizasyon modelin içinde | 0,439 | 0,497 |
| A3 | + iskelet noktaları (görüntü + iskelet) | 0,528 | 0,607 |
| A3i | Yalnız iskelet noktaları (önceki son model) | 0,683 | 0,729 |
| A4 | A3 + işaretçiyi ortalayan kırpma ve çeşitlemeler (ölçek, kaydırma, renk, ayna) | 0,504 | 0,558 |
| A4c | A2 + aynı kırpma ve çeşitlemeler | 0,455 | 0,468 |
| A4i | A3i + ayna çeşitlemeleri | 0,675 | 0,712 |
| A5 | A3 + kip bırakma (eğitimde örneklerin yarısında görüntü dalı kapalı) | 0,610 | 0,692 |
| B0 | A3i, yeni özellik dosyalarıyla (15 FPS çıkarıldı, yalnız çift kareler: kartın gördüğü 7,5 FPS) | 0,650 | 0,718 |
| **B1** | **B0 + el şekli: iki elin 21 noktası (MediaPipe, ikinci C7x) (son model)** | **0,821** | **0,842** |
| B2 | B1 + 15 FPS: çift ve tek kareler iki faz, tahminlerin ortalaması | 0,837 | 0,837 |

Ayrılmış testin %95 güven aralığı geniş (A0: 0,39–0,68; A3i: 0,54–0,81; B1: 0,71–0,93): 41 klip küçük farkları
ayırt etmeye yetmez. Kararlar bu yüzden ÇD'ye göre verildi, ayrılmış test yalnızca doğrulama için kullanıldı.

## Kararlar tek tek

| Karar | Etki | Anlamlı mı |
|---|---|---|
| Daha çok veri (A0 → A1) | Tek başına yok: 0,537 → 0,512 (test) | Hayır (p = 1,0) |
| VPAC + model içi normalizasyon (A1 → A2) | Doğruluk değişmedi: ÇD 0,515 → 0,511 | Hayır (p = 1,0); beklenen |
| İskelet noktaları (A2 → A3) | ÇD 0,511 → 0,621 | Evet (p < 0,001) |
| Görüntü vektörlerini çıkarmak (A3 → A3i) | ÇD 0,621 → 0,739 | Evet (p < 0,001) |
| Kırpma ve çeşitlemeler (A3 → A4) | Kötüleştirdi: ÇD 0,621 → 0,549 | Evet (p = 0,011) |
| Kip bırakma (A3 → A5) | Görüntünün zararını büyük ölçüde giderdi: ÇD 0,621 → 0,720, ama A3i'yi geçmedi | Evet (p < 0,001); A3i'ye göre fark yok (p = 0,58) |
| El şekli (B0 → B1) | ÇD 0,735 → 0,841 (yalnız B0'ın bildiği 14, yalnız B1'in bildiği 42 klip); test 0,683 → 0,805 | Evet (ÇD p < 0,001); testte 2'ye 7 (p = 0,18) |
| 15 FPS (B1 → B2) | ÇD 0,841 → 0,848 (6'ya 8 klip); 10 tohumla +0,6 puan, %95 GA [−0,5, +1,7] | Hayır (p = 0,79; 10 tohumda işaret testi p = 0,51) |

(ÇD satırlarındaki değerler 3 tohumun çoğunluk oyu; tablodaki tohum ortalamalarından biraz farklıdır.)

- **VPAC ve model içi normalizasyon bir hız kararıdır, doğruluk kararı değil.** Ölçekleme, renk dönüşümü ve
  normalizasyon A53'ten VPAC'a ve C7x'e taşındı; doğruluk kaybı olmadı. Eğitimde VPAC'ın birebir taklidi
  kullanıldığı için kartın gördüğü kareler eğitimdekilerle aynıdır.
- **İskelet noktaları en büyük kazanç.** Hareket bilgisi (eller, dirsekler, omuza göre konum) işaretçiden, arka
  plandan ve kameranın uzaklığından büyük ölçüde bağımsız: yeni işaretçilere genelliyor.
- **Görüntü vektörleri zararlı.** ImageNet'le eğitilmiş, dondurulmuş MobileNetV2 vektörleri kıyafet, arka plan ve
  ışık gibi işaretçiye özgü ipuçları taşıyor; 264 klipte model bunları ezberliyor ve yeni işaretçide yanılıyor.
  Kip bırakma bunu büyük ölçüde giderse de yalnız iskeleti geçmedi. Son model bu yüzden görüntü kullanmıyor.
- **Daha çok veri** görüntü modelinde tek başına işe yaramadı; iskelet modeli ise bu veriyle eğitildi
  (264 klip, 76 işaretçi).
- **El şekli, iskeletten sonraki en büyük kazanç.** Vücut iskeleti bileği bilir ama parmakları bilmez; bu 5 kelimeden
  computer ve help gibi ikisi el biçimiyle ayrılır. Ayrıntı aşağıda.

## El şekli: ikinci C7x çekirdeği

- **Model:** MediaPipe Hands'in el noktaları modeli (`hand_landmark_full`, Apache 2.0), `el_hazirla.py` ile ONNX'e
  çevrildi; girişi NV12 (uint8), renk dönüşümü modelin ilk katmanı. Avuç bulucu modeli kullanılmıyor: el kırpmasının
  yerini iskelet modelinin dirsek ve bilek noktaları veriyor.
- **Kırpma (A53):** iskelet modelinin 640×640 NV12 girişinden, her bilek için önkol yönünde döndürülmüş
  224×224 kare (merkez, bileğin 0,35 önkol ilerisi; kenar, 1,3 önkol ile 0,9 omuz genişliğinin büyüğü). Numpy ile
  çift doğrusal örnekleme (`ortak.el_kirp`); kartta OpenCV gerekmez. PC'de el başına 3,8 ms.
- **Özellik:** her el için 20 noktanın bileğe göre konumu (224'e bölünmüş) ve "el var" bayrağı (model güveni < 0,5
  ise sıfır): iki el 82 değer. Zaman modelinde iskelet ve el ayrı küçük dallardan geçip birleşiyor.
- **Nicemleme:** el modeli 8 bitte noktaları float'tan ortalama 2,83 piksel (224'lük kırpmada) saptırıyor ve el
  var/yok kararında %1 ayrılıyor; 16 bitte 0,79 piksel ve %100 aynı karar (200 test kırpması). 16 bit seçildi.
- **Kart:** iskelet modeli C7x_2'de, el modeli (iki el) ve zaman modeli C7x_1'de. Ardışık düzen: kare t'nin
  iskeleti C7x_2'de hesaplanırken kare t−1'in elleri A53'te kırpılıp C7x_1'de işlenir; el süresi iskelet
  modelinin 37 ms'sinin içine saklanır.

| | Yalnız iskelet (B0) | İskelet + el (B1) | Fark |
|---|---|---|---|
| ÇD (264 klip, 3 tohum çoğunluğu) | 0,735 | 0,841 | 14'e 42 klip, p < 0,001 |
| ÇD, 5 tohum ortalaması (ayrı ölçüm) | 0,718 | 0,836 | +11,8 puan |
| Ayrılmış test (41, 3 tohum çoğunluğu) | 0,683 | 0,805 | 2'ye 7 klip, p = 0,18 |

## Kare hızı: 7,5 FPS mi, 15 FPS mi

Kart şu an saniyede 7,5 kare işliyor (16 kare = 2,1 s pencere). Özellikler 15 FPS'te çıkarıldı ve üç yol denendi:

| Deneme (ÇD, 5 tohum ortalaması) | Yalnız iskelet | İskelet + el |
|---|---|---|
| 7,5 FPS, 16 kare (son model) | 0,718 | 0,836 |
| 15 FPS, 32 kare (aynı süre, iki kat kare) | 0,731 | 0,849 |
| 15 FPS iki faz: çift ve tek kareler ayrı 16'lık pencereler, olasılık ortalaması (B2) | 0,735 | 0,843 |

İki faz en ucuz yol (aynı zaman modeli, iki kat iskelet ve el çağrısı). En iyi aday B2, B1'e karşı 10 tohumla
ölçüldü: 0,841 → 0,847, +0,6 puan, %95 GA [−0,5, +1,7], tohumların 6'sında önde 3'ünde geride (p = 0,51).
**Anlamlı değil:** kartta kare hızı iki katına çıkarılmadı (iskelet + el süresi iki katına çıkardı). Kod hazır:
`ortak.FAZ = 2` yapılıp B2 ile eğitilirse kart 15 FPS'te iki fazı çalıştırır.

## Veri miktarı: öğrenme eğrisi

ÇD'nin her katında model, eğitim işaretçilerinin yalnız bir kısmıyla eğitildi (3 tohum ortalaması):

| Eğitim klibi (ortalama) | ~52 | ~106 | ~166 | 211 (hepsi) |
|---|---|---|---|---|
| Yalnız iskelet (B0) | 0,571 | 0,634 | 0,687 | 0,718 |
| İskelet + el (B1, son model) | 0,707 | 0,801 | 0,832 | 0,842 |

- Yalnız iskeletle eğri hâlâ yükseliyor (son çeyrekte +3,1 puan); el şekliyle düzleşiyor (son çeyrekte +1,0).
- El şekli, verinin dört katından daha değerli: verinin çeyreğiyle eğitilmiş B1 (0,707), hepsiyle eğitilmiş B0'a
  (0,718) yetişiyor.
- Aynı türden (WLASL, MS-ASL) ek veri son modele en fazla birkaç puan getirir. Daha değerli olan farklı türden veri:
  ASL Citizen gibi web kamerasıyla, evde kaydedilmiş videolar yarışmanın test videolarına daha çok benziyor.

## Eski model → son model

| | Eski (A0 / A1) | Son (B1) | Yalnız eskinin bildiği | Yalnız yeninin bildiği | p |
|---|---|---|---|---|---|
| Ayrılmış test (41 klip, float) | 0,537 | 0,805 | 4 | 15 | 0,019 |
| Ayrılmış test (41 klip, kart taklidi) | 0,537 | 0,829 | 3 | 15 | 0,008 |
| ÇD (264 klip; eski zincir A1; 3 tohum çoğunluğu) | 0,515 | 0,841 | — | — | — |

Ayrılmış testte +27–29 puan; bu kez 41 klipte de anlamlı.

Son modelin ayrılmış testteki karışıklığı (satır: gerçek, sütun: tahmin; kart taklidi, tohum 0, 34/41):

| | computer | drink | go | help | who |
|---|---|---|---|---|---|
| computer | **8** | 0 | 0 | 0 | 0 |
| drink | 0 | **4** | 0 | 0 | 0 |
| go | 0 | 0 | **8** | 1 | 1 |
| help | 3 | 0 | 0 | **7** | 0 |
| who | 0 | 1 | 1 | 0 | **7** |

Önceki son modelde (A3i) en sık karışan çift computer ↔ help idi (5 video); el şekliyle computer'ın hepsi doğru,
help'in 3'ü hâlâ computer sanılıyor.

## Takımın kendi videoları

Takımın kendi çektiği 50 video (kelime başına 10; eğitimde yok), `test_et.py`:

| | Eski model (v1) | Son model (B1) | Yalnız eskinin / yeninin bildiği | p |
|---|---|---|---|---|
| Doğru (float) | 32/50 = 0,64 | **48/50 = 0,96** | 2 / 18 | 0,0004 |

Kart taklidi (üç model TIDL emülasyonuyla; WSL'de `poz_doldur.py`, sonra `--poz-onbellek poz_tidl.pkl`): son model
yine **48/50**, karışıklık matrisi float'la birebir aynı (computer'dan 2 video go, diğerleri 10/10). Nicemleme bu
videolarda hiçbir tahmini değiştirmedi (ayrılmış testte 41 videonun 5'inde değiştirmişti). İskelet modelinin
taklidi 1100 karede 4 çekirdekle 76,5 dk, tanıma 563 s sürdü.

- İki hata da computer'da: computer_07 ve computer_09 go sanıldı (güven 0,47 ve 0,49). computer'ın doğru
  tahminlerinde de güven düşük (0,49–0,79); diğer kelimelerde neredeyse hep 0,85'in üstünde.
- Fark anlamlı (McNemar kesin testi, eski modelle aynı videolarda). Eski modelin computer'daki 10/10'u yanlılık:
  15 başka videoyu computer sandı (6 go, 5 drink, 3 who, 1 help); go'da 1/10. Son modelin iki hatası aynı çiftte,
  ters yönde.
- Videolar az sayıda kişiden; yabancı işaretçilerde (ayrılmış test) doğruluk 0,83.

**Yapılacak iyileştirme: "işaret yok" durumu.** Model her pencerede 5 kelimeden birini seçer; kamera karşısında işaret
yapılmazken de bir kelime söyler. Videolarla testte görünmez, canlı kullanımda ve demoda görünür. Seçenekler:
(1) güven eşiği (eşik kendi videolarla ayarlanmalı: computer'ın bazı doğruları da 0,5 civarında); (2) el ve hareket
kapısı: el görünmüyorsa ya da bilekler hareketsizse tahmin yok (ek model ve kart maliyeti yok); (3) işaret olmayan
kayıtlarla eğitilen altıncı sınıf (en sağlamı, veri gerekir). Önerilen: önce 1 ve 2, canlı kamera kipiyle.

## Ham videodan uçtan uca (test_et.py)

Yukarıdaki ölçümler önceden çıkarılmış özelliklerle yapıldı. `test_et.py` ise kartın zincirini ham videodan
baştan sona çalıştırır: PyAV ile YUV çözme, VPAC ölçekleme taklidi, iskelet modeli, izleyici, el kırpması,
el modeli, zaman modeli. Eski model kendi (v1) zinciriyle çalışır.

| Ayrılmış test (41 klip) | Eski (v1) | A3i (yalnız iskelet) | B1 (son model) | v1 → B1: yalnız eskinin / yeninin bildiği | p |
|---|---|---|---|---|---|
| Float (PC) | 22/41 = 0,537 | 29/41 = 0,707 | 33/41 = 0,805 | 4 / 15 | 0,019 |
| Kart taklidi (TIDL, C7x) | 22/41 = 0,537 | 28/41 = 0,683 | 34/41 = 0,829 | 3 / 15 | 0,008 |

- Float sonuç, özelliklerden yapılan ölçümle birebir aynı (41 videonun 41'inde aynı tahmin): kartın zinciri
  eğitimdeki iskelet ve el özelliklerini tam olarak üretiyor.
- Kart taklidinde B1'in 41 tahmininin 36'sı float'la aynı. İskelet modelinin 8 bit nicemlemesi (nokta konumlarında
  ortalama ~9 px fark, 640 px girişte) el kırpmasının yerini de kaydırıyor; 5 videoda tahmin değişti: 2 yanlış
  düzeldi, 1 doğru kayboldu, 2 yanlış başka yanlışa döndü. Net etki +1 video (33 → 34); şans içinde (p = 1,0).
- Kart taklidinde A3i → B1: 28 → 34 (yalnız A3i'nin bildiği 1, yalnız B1'in bildiği 7; p = 0,07).
- Önceki son modelde (A3i) kart taklidinde eski modelin 41 tahmini float'la aynıydı (16 bit CNN); A3i'ninkilerin
  33'ü aynıydı (29 → 28).
- Bu farkı kapatmak için denenebilecek yol: eğitim kliplerinin iskeletini kartın kendisinde, C7x'teki derlenmiş modelle çıkarıp
  (kare başına ~37 ms, 5184 kare birkaç dakika) zaman modelini kartın gerçek çıktılarıyla eğitmek.
- Komutlar: `python3 poz_doldur.py <klasör> artifacts_16 poz.pkl 4`, sonra
  `python3 test_et.py <klasör> --artifacts artifacts_16 --poz-onbellek poz.pkl --eski ../pilot --eski-artifacts ../pilot/artifacts_16`.
  El modelinin taklidi kırpma başına ~0,4 s sürer; sonuçları aynı önbelleğe yazılır.

## Aynı veriyle ek eğitim denemeleri (son modele alınmadı)

Ayrılmış testin 41 klibinde kartın (TIDL) iskeletiyle float iskelet arasındaki fark ölçüldü (795 kare,
normalize birimde): medyan |fark| 0,011, %90'lık dilim 0,074; en büyük sapma bileklerde. Eğitimdeki iskelet
gürültüsü (0,02) bu dağılımın altında kaldığı için kartın hatasına dayanıklılık için iki şey denendi:

| Deneme | ÇD (3 tohum) | Test float (3 tohum) | Test kart taklidi (3 tohum) | Float/kart aynı tahmin |
|---|---|---|---|---|
| Gürültü 0,02 (son model) | 0,729 | 29 / 28 / 27 | 28 / 28 / 27 | 33–36 / 41 |
| Gürültü 0,05 | 0,737 | 28 / 29 / 27 | 29 / 28 / 27 | 33 / 41 |
| Gürültü 0,08 | 0,716 | 28 / 30 / 27 | 29 / 29 / 27 | 32–36 / 41 |
| Gürültü 0,05 + %10 nokta düşürme | 0,721 | 28 / 27 / 28 | 27 / 26 / 27 | 32–36 / 41 |

Aynı katlarla 5 tohumun olasılık ortalaması (topluluk), 3 kat tohumunda:

| | Tek model (ortalama; en kötü–en iyi tohum) | 5'li topluluk | Test float / kart |
|---|---|---|---|
| Gürültü 0,02 | 0,720 (0,697–0,754) | 0,735 (McNemar p = 0,016, tohum 0 modeline karşı) | 29 / 28 |
| Gürültü 0,05 | 0,732 (0,708–0,758) | 0,739 (p = 0,53) | 28 / 28 |

- Gürültüyü artırmak kartta ölçülebilir bir fark yaratmadı: farklar tohumdan tohuma oynamanın (±3 puan) içinde.
- Topluluk ÇD'de 1–1,5 puan getiriyor ve en önemlisi tohum şansını ortadan kaldırıyor. Kartta maliyeti yok denecek
  kadar az (5 × 0,05 ms); tek bir ONNX grafiği olarak derlenebilir. Yeni veriyle yapılacak son eğitimde kullanılmalı.
- Sonuç: bu veriyle eğitim hilelerinden gelecek kazanç küçük; büyük kazanç ancak yeni veri ya da yeni bilgi
  (ör. el şekli) ile gelir. El şekli sonradan eklendi (B1, yukarıda).

## Kartta hız (TI'ın başarım simülatörü, C7x)

| Model | C7x süresi | DDR trafiği |
|---|---|---|
| İskelet (YOLOX-s-pose, 8 bit karışık), C7x_2 | 37,3 ms/kare | 53,8 MB/kare |
| El (MediaPipe, 16 bit), C7x_1 | ölçülemedi (simülatörün ayrıntılı kipi 16 bit gruplu evrişimlerde sınıra takılıyor); 8 bit: 2,5 ms/el | 8 bit: 2,6 MB/el |
| Zaman modeli (16 bit, iskelet + el), C7x_1 | 0,08 ms/pencere | 0,1 MB |

Kare başına: C7x_2'de iskelet (37 ms); aynı anda A53'te iki el kırpması ve C7x_1'de iki el. 7,5 FPS'in kare
bütçesi 133 ms. Kartta gerçek süreler `kart_tani.py`'nin `sonuc.json`'ında ölçülür (kare başına el süresi ve
işlenen FPS dahil).
