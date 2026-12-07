# İşaret tanıma v2

Aynı 5 kelime (computer, drink, go, help, who). Komutları bu klasörün içinde, terminalde çalıştır.
Windows'ta çalışan adımlar v1'deki gibi `(venv)` içinde, derleme ve emülasyon WSL'deki Ubuntu'da yapılır.
Bu kılavuzdaki komutlar `isaret_dili_v2/` klasöründe çalıştırılır. Modelin özeti: [../FINAL_MODEL.md](../FINAL_MODEL.md); bütün ölçümler: [SONUCLAR.md](SONUCLAR.md).

## Hızlı test: model hazır

Eğitilmiş model (`zaman_modeli.pt`), ONNX dosyaları (`onnx/`: zaman, iskelet, el) ve kart için derlenmiş
modeller (`artifacts_16/`) bu klasörde hazır: eğitim ve derleme gerekmez, yalnız test videolarını koy.

1. Videoları `benim_testlerim/<kelime>/` klasörlerine koy: `computer`, `drink`, `go`, `help`, `who`
   (.mp4, .mov, .avi, .mkv, .webm, .m4v). Klasör adı videonun gerçek kelimesidir.
2. Windows'ta, v1'in venv'iyle (eksikse: `pip install av==13.1.0 onnxruntime numpy`):
   `python test_et.py benim_testlerim --poz-onbellek poz_float.pkl --json sonuc_float.json`
   Her video için tahmin, sonunda doğruluk ve karışıklık matrisi. Video başına ~5–10 s. İskelet ve el modelinin
   çıktıları `poz_float.pkl`'e yazılır: aynı videolarla ikinci çalıştırma hızlıdır.
3. Eski modelle (v1) yan yana ve farkın anlamlı olup olmadığı (McNemar testi): v1 klasörün bu klasörün yanında
   `pilot` adıyla duruyorsa (içinde `onnx/cnn.onnx` ve `onnx/zaman.onnx`; v1 için `opencv-python` gerekir):
   `python test_et.py benim_testlerim --eski ../pilot --poz-onbellek poz_float.pkl --json sonuc_float.json`
4. Kartta çıkacak sonucun tahmini (WSL / Ubuntu, TI ortamı: `source ~/ti_ortam.sh`; kurulum aşağıda F2):
   `python3 poz_doldur.py benim_testlerim artifacts_16 poz_tidl.pkl 4` (iskelet modelinin kart taklidi, kare başına
   ~18 s; 4 çekirdekte paralel), sonra
   `python3 test_et.py benim_testlerim --artifacts artifacts_16 --poz-onbellek poz_tidl.pkl --json sonuc_tidl.json`
   (+ `--eski ../pilot --eski-artifacts ../pilot/artifacts_16` ile eski modelin kart sürümü yan yana).
   Hızlı tahmin: `--poz-float` (iskelet float, el ve zaman modeli kart taklidi; poz_doldur gerekmez).
5. Kartta: aşağıda G.

## v1'den farkı (model_kararlar.txt)

| Karar | v1 | v2 |
|---|---|---|
| Ölçekleme | A53'te OpenCV (INTER_AREA) | Kartta VPAC'ın MSC donanımı (`tiovxmultiscaler`). Eğitimde bu donanımın birebir taklidi kullanılır (`ortak.py`) |
| Renk dönüşümü ve normalizasyon | A53'te, modelin dışında | Modellerin ilk katmanları, C7x'te: modeller çözücünün verdiği NV12'yi (uint8) doğrudan alır. İskelet modelinde NV12 → BGR; CNN'de NV12 → RGB + ImageNet normalizasyonu |
| Vücut iskeleti | yok | TI'ın YOLOX-s-pose modeli C7x'te; 11 üst gövde noktası (omuz ortasına göre, omuz genişliğine bölünmüş) |
| El şekli | yok | MediaPipe'ın el noktaları modeli (Apache 2.0) ikinci C7x'te, 16 bit; iki elin 21 noktası |
| Veri | 72 klip (WLASL) | 317 klip (WLASL + MS-ASL), 93 işaretçi |
| Zaman modelinin girişi | CNN vektörleri (görüntü) | **İskelet + el noktaları** (ölçüm sonucu; aşağıda C) |
| Kare hızı | 7,5 FPS, 16 kare | Aynı (15 FPS denendi, anlamlı fark getirmedi; `ortak.FAZ = 2` ile açılır) |

Son model görüntü vektörlerini kullanmaz: ölçümde iskeletle birlikte verildiklerinde modeli kötüleştirdiler
(yeni işaretçilere genellemeyen arka plan ve kıyafet ipuçları). CNN ve model içi normalizasyonu hâlâ kodda
duruyor (`--deney A3` ya da `A5` ile eğitilen model onları kullanır). Son modelde kartta çalışan zincir:

    VPAC (ölçekleme, 640x640 NV12) → C7x_2 (renk dönüşümü + iskelet modeli)
        → A53 (nokta normalizasyonu, bileklerden önkol yönünde 224x224 el kırpmaları)
        → C7x_1 (renk dönüşümü + el modeli, iki el; zaman modeli)

Kare t'nin iskeleti C7x_2'de hesaplanırken kare t−1'in elleri C7x_1'de işlenir: el süresi iskeletin içine saklanır.

## Dosyalar

| Dosya | Ne yapar | Nerede |
|---|---|---|
| ortak.py | Ayarlar, video okuma (YUV), VPAC taklidi, iskelet özellikleri, modeller | — |
| tanima.py | Tanıyıcı: zaman modelinin okuduğu modelleri çalıştırır (PC, emülasyon ve kart aynı kod) | — |
| eski.py | v1'in ön işlemesi; yalnızca karşılaştırma için | — |
| veri_indir.py | 5 kelimenin WLASL ve MS-ASL videolarını indirir | Windows |
| kopya_bul.py | Veri setlerinde aynı videodan gelen klipleri bulur | Windows |
| poz_hazirla.py | TI'ın iskelet modelini indirir, girişini NV12'ye çevirir | Windows |
| el_hazirla.py | MediaPipe'ın el noktaları modelini indirir, ONNX'e çevirir, girişini NV12'ye çevirir | Windows |
| ozellik_cikar.py | Her klibin iskelet ve el noktalarını (deneylerde CNN vektörlerini) çıkarır | Windows |
| karsilastir.py | Kararların etkisini eski modelle aynı kliplerde ölçer | Windows |
| egit.py | Zaman modelini eğitir | Windows |
| disari_aktar.py | CNN'i ve zaman modelini ONNX'e çevirir | Windows |
| test_et.py | Videoları tanır; eski modelle karşılaştırır | Windows ya da Ubuntu |
| kalibrasyon_hazirla.py | Derleyici için gerçek örnekler hazırlar | Windows |
| ti_kurulum.sh | TI derleme araçlarını kurar | Ubuntu |
| derle.py | Modelleri AM67A için derler | Ubuntu |
| emule_et.py | Derlenmiş modelleri kartsız dener, float ile karşılaştırır | Ubuntu |
| poz_doldur.py | İskelet modelinin kart taklidini (yavaş) videolarda önceden, paralel hesaplar | Ubuntu |
| SONUCLAR.md | Kararların ölçülen etkisi, eski ve yeni modelin karşılaştırması | — |
| FINAL_MODEL.md | Final modelin özeti: zincir, modeller, sonuçlar, sınırlar | — |
| paketle.py | Yarışma reposundaki takım klasörünü kurar (src/, model/, training/, test-seti/) | Windows ya da Ubuntu |
| kart_tani.py | Kartta tanıma: VPAC + C7x; doğruluk, FPS, gecikme ve sonuc.json | Kart |

## A. Kurulum (bir kez)

v1'deki venv kullanılabilir. Yeni kütüphane PyAV (videoyu kartın gördüğü gibi YUV olarak okur):

`pip install av==13.1.0`

Hepsi birden: `pip install torch torchvision av==13.1.0 opencv-python numpy onnx onnxruntime`

El modelini TFLite'tan ONNX'e çevirmek için bir kez (ayrı bir venv önerilir, TensorFlow büyük):
`pip install tensorflow-cpu tf2onnx`

## B. Veri ve özellikler

1. `python veri_indir.py` → `veri/` (317 klip, ~100 MB). Videolar C-UDA lisanslıdır: eğitimde kullanılır, paylaşılmaz.
2. `python kopya_bul.py veri ../pilot/wlasl_pilot` → `kopyalar.json`. `haric.json` hazırdır: ayrılmış
   test kliplerinin kopyaları ve bozuk klipler.
3. `python poz_hazirla.py` → `onnx/poz.onnx`, `onnx/poz.prototxt`
4. El modeli:
   `python el_hazirla.py --indir` → `onnx/ti/hand_landmark_full.tflite`
   `python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite --output onnx/ti/hand_landmark_full.onnx --opset 13`
   `python el_hazirla.py` → `onnx/el.onnx` (girişi NV12; son satırda float farkını yazar, ~0,0001 olmalı)
5. `python ozellik_cikar.py veri ozellik_v3` → `ozellik_v3/` (son model: iskelet + el, 15 FPS; 4 çekirdekte ~1 saat).
   Yarıda kalırsa aynı komutla kaldığı yerden devam eder.
6. Yalnız görüntü deneyleri (A merdiveni) için: `python ozellik_cikar.py veri ozellik --cnn --eski` → `ozellik/`
   (4 çekirdekte ~50 dk). Son model için gerekmez.

## C. Kararların etkisi

`python karsilastir.py ozellik ../pilot/onnx/zaman.onnx --haric haric.json`
`python karsilastir.py ozellik ../pilot/onnx/zaman.onnx --haric haric.json --deneyler B0,B1,B2 --ekle --klasor-v3 ozellik_v3`

Eski modeli (A0) ve her kararı tek tek ekleyen deneyleri (A1–A5; el şekli ve 15 FPS için B0–B2) aynı kliplerde ölçer:
ayrılmış test seti (MS-ASL val+test, 41 klip, hiçbir modelin eğitiminde yok) ve eğitim havuzunda işaretçiye
göre gruplu 5 katlı çapraz doğrulama (264 klip). Sonuç ekrana ve `sonuclar.json`'a yazılır (4 çekirdekte ~12 dk).
Sonuçlar ve yorumu: `SONUCLAR.md`. Özet: iskelet noktaları ve el şekli anlamlı iyileştirdi, VPAC ve model içi
normalizasyon doğruluğu değiştirmedi (hız kararı), görüntü vektörleri ve kırpma çeşitlemeleri kötüleştirdi,
15 FPS anlamlı fark getirmedi.

## D. Eğitim

1. `python egit.py ozellik_v3 --haric haric.json` → `zaman_modeli.pt` (son model: B1, iskelet + el; ~1 dk)
2. `python disari_aktar.py` → `onnx/zaman.onnx` (girişleri `iskelet` ve `el`), `siniflar.txt`.
   "(tamam)" görmelisin. (CNN yalnız görüntü okuyan deneylerde dışarı aktarılır.)

## E. Kendi videolarınla test

`python test_et.py benim_testlerim --eski ../pilot`

Yeni ve eski modeli aynı videolarda çalıştırır; iki doğruluğu ve farkın anlamlı olup olmadığını
(McNemar testi) yazar. `benim_testlerim/` düzeni v1'deki gibi: `benim_testlerim/<kelime>/<video>`.
İskelet modeli CPU'da kare başına ~0,3 s sürer; `--poz-onbellek poz_float.pkl` verilirse iskelet ve el modelinin
çıktıları saklanır ve ikinci çalıştırma hızlı olur.

## F. Derleme (Ubuntu / WSL)

1. Windows'ta: `python kalibrasyon_hazirla.py veri ozellik_v3` → `kalibrasyon/zaman`, `kalibrasyon/el`, `kalibrasyon/poz`
2. Ubuntu'da araçlar. v1 kurulumu varsa yalnızca: `source ~/ti_ortam.sh && pip install av==13.1.0`
   (yoksa `bash ti_kurulum.sh`). Her yeni terminalde: `source ~/ti_ortam.sh`
3. Derle:
   `python3 -u derle.py 2>&1 | tee derle_cikti.txt` → `artifacts_16/zaman` ve `artifacts_16/el` (16 bit) ve
   `artifacts_16/poz` (8 bit, TI'ın karışık hassasiyet ayarları; PC'de ~15 dk). İskelet modeli derliyse yalnız
   zaman ve el modeli: `python3 derle.py artifacts_16 16 zaman,el`. Beklenen: her modelde "1 alt grafik", bütün
   düğümler C7x'te (zaman modeli 10/10, el modeli 100/100, iskelet modeli 287/287). El modelinde başarım
   simülatörü süre veremez (16 bit gruplu evrişimlerde sınırı); kartta `kart_tani.py` ölçer.
4. Kartsız dene:
   `python3 emule_et.py artifacts_16` — model çıktıları kart ile float arasında karşılaştırılır
   İskelet modelinin taklidi yavaştır (~18 s/kare), önce paralel hesapla, sonra ölç:
   `python3 poz_doldur.py benim_testlerim artifacts_16 poz_onbellek.pkl 4`
   `python3 test_et.py benim_testlerim --artifacts artifacts_16 --poz-onbellek poz_onbellek.pkl --eski ../pilot --eski-artifacts ../pilot/artifacts_16`
   — kartta çıkacak doğruluğun tahmini, eski modelin kart sürümüyle yan yana. El modelinin taklidi kırpma başına
   ~0,4 s sürer (41 video, 3 paralel işte ~5 dk). Hızlı bir tahmin için `--poz-float` (iskelet modeli float,
   el ve zaman modeli kart taklidi) kullanılabilir.

## G. Kartta

Karta kopyala: `kart_tani.py`, `ortak.py`, `tanima.py`, `onnx/` (zaman, poz, el) ve `artifacts_16/`.
Yarışma klasörü için hepsini `paketle.py` kurar. Kartta bir kez: `pip3 install av==13.1.0`

`sudo python3 kart_tani.py benim_testlerim --onnx onnx --artifacts artifacts_16 --sonuc cikti/sonuc.json`

Her video için tahmin; sonunda doğruluk, kare başına süreler (VPAC, iskelet, el, zaman modeli), işlenen FPS ve
VPAC çıktısının eğitimdeki taklitle farkı. `--arm` ölçeklemeyi A53'te, `--cpu` modelleri A53'te çalıştırır
(hızlandırıcıların kazancını göstermek için). VPAC kullanılamazsa uyarı verip A53'e geçer.

Kartta çözme PyAV ile A53'te yapılır: eğitimdeki çözücüyle aynı kareler. Kayıtlar `kayit_al.py` ile
(MPEG-4, mp4v) alındığı için kartın donanım çözücüsü (yalnız H.264/H.265) zaten kullanılamazdı.

## Ne değişince neyi yeniden çalıştırırsın

| Değişiklik | Yeniden çalıştır |
|---|---|
| Yeni eğitim videosu | B5 → D → F |
| ortak.py'de ayar (N, ZAMAN_FPS, iskelet, el kırpması) | B5 → D → F |
| 15 FPS'e geçiş (`ortak.FAZ = 2`) | D (`--deney B2`) → F |
| egit.py'de ayar | D → F |
| Yalnız test videoları | E (ve kartta G) |
