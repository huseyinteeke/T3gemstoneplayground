# İşaret tanıma v3: geliştirici kılavuzu

Türk İşaret Dili, 19 kelime + "işaret yok" (AUTSL; "hastane" çıkarıldı). Komutlar `isaret_dili_v3/` klasöründe, terminalde çalıştırılır.
Windows'taki adımlar bir Python ortamında (venv), derleme ve kart taklidi WSL'deki Ubuntu'da yapılır.
Modelin özeti ve bütün ölçümler (FINAL_MODEL.md, SONUCLAR.md) sonraki güncellemede; el kırpmasının
modele alınması: [kirpma_deneyi.md](kirpma_deneyi.md).

## Hızlı test: model hazır

Eğitilmiş model (`zaman_modeli.pt`), ONNX dosyaları (`onnx/`) ve kart için derlenmiş modeller (`artifacts_16/`)
bu klasörde hazır: eğitim ve derleme gerekmez, yalnız test videolarını koy.

1. Videoları `benim_testlerim/<kelime>/` klasörlerine koy (19 kelime ve `isaret_yok`; .mp4, .mov, .avi, .mkv,
   .webm, .m4v). Klasör adı videonun doğru cevabıdır.
2. Windows'ta (eksikse `pip install av==13.1.0 onnxruntime numpy`):
   `python egitim/test_et.py benim_testlerim --onbellek float.pkl --json sonuc_float.json`
   Her video için tahmin; sonunda doğruluk, "işaret yok" ölçüleri ve karışıklık matrisi. Video başına ~10-15 s
   (iskelet modeli CPU'da kare başına ~0,3 s); model çıktıları `float.pkl`'e yazılır, ikinci çalıştırma hızlıdır.
3. Kartta çıkacak sonucun tahmini (WSL / Ubuntu, TI ortamı: `source ~/ti_ortam.sh`; kurulum aşağıda F):
   `python3 derleme/onbellek_doldur.py benim_testlerim artifacts_16 emu.pkl 4` (iskelet ve el modelinin kart taklidi,
   kare başına ~20 s; 4 çekirdekte paralel), sonra
   `python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl --json sonuc_tidl.json`.
   Hızlı tahmin: `--poz-float` (iskelet modeli float, el ve zaman modeli kart taklidi).
4. Kartta: aşağıda G.

## v2'den farkı

| Karar | v2 (ASL, 5 kelime) | v3 (TİD, 20 kelime + işaret yok) |
|---|---|---|
| Veri | WLASL + MS-ASL, 317 klip, 93 işaretçi | AUTSL: 3181 klip, 43 işaretçi; + 1800 "işaret yok" klibi |
| Sınıflar | 5 kelime | 20 kelime + `isaret_yok` (başka işaret, durgun duruş, kişi yok) |
| Kare hızı | 7,5 FPS, 16 kare | 15 FPS, 32 kare (yine 2,1 s) |
| El kırpması | A53'te numpy, tam açıyla döndürme | El modelinin içinde (C7x_1), 90°'lik adımlarla döndürme; kalan açı özellikte düzeltilir |
| İskelet girişi | Görüntü 640'a ölçeklenir | Uzun kenar 512, 640x640 gri tuvalde (VPAC büyütemez; AUTSL 512x512 olduğu için ölçekleme yok) |

Kartta zincir:

    A53 (PyAV çözme) → VPAC ya da kopyalama (640x640 NV12 iskelet girişi)
        → C7x_2: renk dönüşümü + iskelet modeli
        → A53: kişi seçimi, nokta normalizasyonu, el kırpmalarının ağırlık matrisleri
        → C7x_1: el kırpması + renk dönüşümü + el modeli (iki el), zaman modeli

Kare t'nin iskeleti C7x_2'de hesaplanırken kare t−1'in elleri C7x_1'de işlenir.

## Dosyalar

| Dosya | Ne yapar | Nerede |
|---|---|---|
| ortak.py | Ayarlar, video okuma (YUV), VPAC taklidi, iskelet ve el özellikleri, el kırpması, modeller | — |
| tanima.py | Tanıyıcı: üç modeli çalıştırır (PC, kart taklidi ve kart aynı kod) | — |
| autsl_indir.py | AUTSL'den yalnız gereken videoları indirir, `secim.csv` yazar | Ubuntu ya da Windows (curl, 7z) |
| poz_hazirla.py | TI'ın iskelet modelini indirir, girişini NV12'ye çevirir | Windows |
| el_hazirla.py | MediaPipe'ın el modelini indirir, ONNX'e çevirir, önüne kırpma ve renk dönüşümü ekler | Windows |
| ozellik_cikar.py | Her klibin iskelet ve el noktalarını çıkarır (15 FPS; üç kırpma türü) | Windows |
| karsilastir.py | Deney merdiveni, "işaret yok" ölçüleri, öğrenme eğrileri | Windows |
| egit.py | Zaman modelini eğitir | Windows |
| disari_aktar.py | Zaman modelini ONNX'e çevirir | Windows |
| test_et.py | Videoları tanır: doğruluk, "işaret yok" ölçüleri, karışıklık matrisi | Windows ya da Ubuntu |
| kalibrasyon_hazirla.py | Derleyici için gerçek örnekler hazırlar | Windows |
| ti_kurulum.sh | TI derleme araçlarını kurar | Ubuntu |
| derle.py | Modelleri AM67A için derler | Ubuntu |
| emule_et.py | Derlenmiş modelleri kartsız dener, float ile karşılaştırır | Ubuntu |
| onbellek_doldur.py | Kart taklidini (yavaş) videolarda önceden, paralel hesaplar | Ubuntu |
| paketle.py | Yarışma reposundaki takım klasörünü kurar (src/, model/, training/, test-seti/) | Windows ya da Ubuntu |
| kart_tani.py | Kartta tanıma: VPAC + C7x; doğruluk, FPS, gecikme ve sonuc.json | Kart |

## A. Kurulum (bir kez)

`pip install torch av==13.1.0 numpy onnx onnxruntime`

El modelini TFLite'tan ONNX'e çevirmek için bir kez (ayrı bir venv önerilir, TensorFlow büyük):
`pip install tensorflow-cpu tf2onnx`

## A2. Avuç bulucu (el kırpması; ayrıntı: [EL_BULUCU.md](EL_BULUCU.md))

`python derleme/avuc_hazirla.py --indir`, `python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite --output
onnx/ti/palm_detection_full.onnx --opset 13`, `python derleme/avuc_hazirla.py` -> `onnx/avuc.onnx`. Kalibrasyon:
`python derleme/kalibrasyon_hazirla.py autsl --avuc`; derleme: `python3 derleme/derle.py artifacts_16 8 avuc`.
Şifresiz v2 verisiyle (AUTSL şifresi yoksa): `python egitim/v2_veri_bagla.py ../isaret_dili_v2 autsl` (autsl_indir.py yerine).
Özellikler: `python egitim/ozellik_cikar.py autsl ozellik --turler q90,avuc,avuct [--gpu]`; son model `egit.py --deney S5`.

## B. Veri ve özellikler

1. AUTSL'in şifrelerini ChaLearn sayfasından al (koşulları kabul ederek;
   <https://chalearnlap.cvc.uab.cat/dataset/40/description/>), sonra
   `python egitim/autsl_indir.py autsl --sifreler train=...,val=...,test=...` → `autsl/secim.csv` ve
   `autsl/{train,val,test}/` (4981 video, ~1 GB). Arşivin tamamı (~22 GB) inmez: yalnız seçilen videolar.
   Videolar yalnız akademik ve araştırma amaçlı kullanılabilir; paylaşılmaz ([../UCUNCU_TARAF.md](../UCUNCU_TARAF.md)).
2. `python derleme/poz_hazirla.py` → `onnx/poz.onnx`, `onnx/poz.prototxt`
3. El modeli:
   `python derleme/el_hazirla.py --indir` → `onnx/ti/hand_landmark_full.tflite`
   `python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite --output onnx/ti/hand_landmark_full.onnx --opset 13`
   `python derleme/el_hazirla.py` → `onnx/el.onnx` (kart) ve `onnx/el_kirpik.onnx` (PC'de özellik çıkarma ve hız karşılaştırması)
4. Özellikler, 4 süreç aynı anda (her biri ayrı terminalde ya da arka planda):
   `python egitim/ozellik_cikar.py autsl ozellik --parca 0/4` ... `--parca 3/4` → `ozellik/` (4 çekirdekte ~4 saat).
   Yarıda kalırsa aynı komutla kaldığı yerden devam eder.

## C. Kararların etkisi

`python egitim/karsilastir.py ozellik --sonuc sonuc_v3 --isler merdiven,donem,isaretci`

Deney merdiveni (S0-S4) aynı kliplerde: eğitim havuzunda (AUTSL train + val, 37 işaretçi) işaretçiye göre gruplu
5 katlı çapraz doğrulama ve ayrılmış test (AUTSL test, 6 işaretçi), 3 tohum. "İşaret yok" ölçüleri, dönem eğrisi
ve veri miktarı eğrisi. Sonuçlar `sonuc_v3/ozet.json` ve ekrana; yorumu `SONUCLAR.md`. Yeniden eğitmeden tablolar:
`--rapor`.

Merdiven 60 dönemle koşar. Son modelin dönem sayısıyla v2 hattı ve v3 karşılaştırması (`FINAL_MODEL.md`, bölüm 3):
`python egitim/karsilastir.py ozellik --sonuc sonuc_son --deneyler S1,S4 --donem 200`

## D. Eğitim

1. `python egitim/egit.py ozellik` → `zaman_modeli.pt`: son model S4, havuzun tamamıyla, 200 dönem (AUTSL val'de
   seçildi), 3 tohum (tek çekirdekte toplam ~40 dk). Ekrana her tohumun ve topluluğun ayrılmış test doğruluğu yazılır.
2. `python egitim/disari_aktar.py` → `onnx/zaman.onnx` (girişleri `iskelet` ve `el`; 3 modelin logit ortalaması tek bir
   son katmanda), `siniflar.txt`. "(tamam)" görmelisin.

## E. Kendi videolarınla test

`python egitim/test_et.py benim_testlerim --onbellek float.pkl`

## F. Derleme (Ubuntu / WSL)

1. Windows'ta: `python derleme/kalibrasyon_hazirla.py autsl ozellik` → `kalibrasyon/{poz,el,el_kirpik,zaman}`
   (AUTSL'den kareler içerir: paylaşılmaz, repoya eklenmez). Yalnız zaman modeli yeniden eğitildiyse:
   `python derleme/kalibrasyon_hazirla.py autsl ozellik --yalniz-zaman`
2. Ubuntu'da araçlar: `bash derleme/ti_kurulum.sh` (bir kez). Her yeni terminalde: `source ~/ti_ortam.sh`
3. Derle: `python3 -u derleme/derle.py 2>&1 | tee derle_cikti.txt` → `artifacts_16/zaman`, `artifacts_16/el` (16 bit) ve
   `artifacts_16/poz` (8 bit, TI'ın karışık hassasiyet ayarları; PC'de ~20 dk). İskelet modeli derliyse:
   `python3 derleme/derle.py artifacts_16 16 zaman,el`. Hız karşılaştırması için ayrıca `python3 derleme/derle.py artifacts_16 16 el_kirpik`.
   Beklenen: her modelde "1 alt grafik"; iskelet 287/287, el 114/114, el_kirpik 100/100 düğüm C7x'te. Zaman
   modelinde son katman (Gemm) bilerek CPU'da kalır (30/31 düğüm C7x'te): TIDL'in 16 bitlik iç çarpımı büyük logit'leri
   kırpıyordu; kartta A53'te ~8 bin çarpmadır.
4. Kartsız dene: `python3 derleme/emule_et.py artifacts_16` (model çıktıları kart ile float arasında; zaman modelinde
   aynı karar sayısı ve olasılık farkı), sonra
   `python3 derleme/onbellek_doldur.py benim_testlerim artifacts_16 emu.pkl 4` ve
   `python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl`.

## G. Kartta

Karta kopyala: `kart_tani.py`, `ortak.py`, `tanima.py`, `el_bulucu.py`, `avuc_hazirla.py`, `onnx/` ve `artifacts_16/`
(ya da bütün klasör).
Yarışma klasörü için hepsini `paketle.py` kurar. Kartta bir kez: `sudo pip3 install av==13.1.0` (kod sudo ile çalışır)

`sudo python3 kart/kart_tani.py benim_testlerim --sonuc cikti/sonuc.json`

Her video için tahmin; sonunda doğruluk, kare başına süreler (ölçekleme, iskelet, el ve bunun A53 payı, zaman
modeli), işlenen FPS. `--a53-kirpma` el kırpmasını v2'deki gibi A53'te yapar (hız karşılaştırması), `--arm`
ölçeklemeyi A53'te, `--cpu` modelleri A53'te çalıştırır. VPAC kullanılamazsa uyarı verip A53'e geçer.
`--yok-kayma K` (`test_et.py`'de de var): "işaret yok" logit'inden K çıkarılır; K büyüdükçe kelimeler daha az
kaçırılır, başka hareketler daha sık kelime sanılır (etkisi: ../README.md).

## Ne değişince neyi yeniden çalıştırırsın

| Değişiklik | Yeniden çalıştır |
|---|---|
| Yeni eğitim videosu ya da kelime | B4 → D → F |
| ortak.py'de ayar (N, ZAMAN_FPS, iskelet, el kırpması) | B4 → D → F |
| egit.py'de ayar | D → F (yalnız zaman modeli: `derle.py artifacts_16 16 zaman`) |
| Yalnız test videoları | E (ve kartta G) |
