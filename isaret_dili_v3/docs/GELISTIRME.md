# Geliştirme kılavuzu (PC ve WSL)

Veri, özellik çıkarma, eğitim, derleme ve kart taklidi. Komutlar `isaret_dili_v3/` içinde çalıştırılır.
Eğitim adımları Windows'ta (ya da Linux'ta) bir Python ortamında, derleme ve kart taklidi WSL'deki Ubuntu'da (TI
araçları) yapılır. Kartta çalıştırma: [KART.md](KART.md).

## Hızlı test: model hazır

Eğitilmiş model (`zaman_modeli.pt`), ONNX dosyaları (`onnx/`) ve derlenmiş modeller (`artifacts_16/`) repoda:
eğitim ve derleme gerekmez.

1. Videoları `benim_testlerim/<kelime>/` klasörlerine koy (19 kelime ve `isaret_yok`; .mp4, .mov, .avi, .mkv, .webm,
   .m4v). Klasör adı doğru cevaptır. Her videoda tek işaret; model videonun ortasındaki 2,1 saniyeye bakar.
2. PC, float (`pip install av==13.1.0 onnxruntime numpy`):
   `python egitim/test_et.py benim_testlerim --onbellek float.pkl --json sonuc_float.json`
   Doğruluk, "işaret yok" ölçüleri, karışıklık matrisi. Video başına ~10–15 s; ikinci çalıştırma önbellekten hızlı.
3. Kartta çıkacak sonucun tahmini (WSL, `source ~/ti_ortam.sh`):
   `python3 derleme/onbellek_doldur.py benim_testlerim artifacts_16 emu.pkl 4` (kart taklidi, kare başına ~20 s,
   4 çekirdekte), sonra `python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl`.
   Hızlı tahmin: `--poz-float` (iskelet float, el ve zaman modeli kart taklidi).

## Modeller

| Model | Kaynak | Hazırlayan | Kartta |
|---|---|---|---|
| İskelet (`onnx/poz.onnx`) | TI YOLOX-s-pose-ti-lite, 640×640; girişe NV12 → BGR eklendi | `derleme/poz_hazirla.py` | C7x_2, 8 bit |
| El (`onnx/el.onnx`) | MediaPipe hand_landmark_full; önüne el kırpması (matris çarpımları) ve NV12 → RGB eklendi | `derleme/el_hazirla.py` | C7x_1, karışık (kırpma ve çıkış 16, gövde 8 bit) |
| El, kırpılmış giriş (`onnx/el_kirpik.onnx`) | Aynı model, kırpılmış el alır | `derleme/el_hazirla.py` | PC'de özellik çıkarma; kartta yalnız `--a53-kirpma` |
| Avuç bulucu (`onnx/avuc.onnx`) | MediaPipe palm detection full, 192×192; önüne küçültme ve renk dönüşümü | `derleme/avuc_hazirla.py` | C7x_2, 8 bit (kartta takılıyor: [SORUNLAR.md](SORUNLAR.md)) |
| Zaman (`onnx/zaman.onnx`) | Kendi modelimiz: 1B genişlemeli evrişim, 3 tohum ortalaması | `egitim/egit.py`, `egitim/disari_aktar.py` | C7x_1, 16 bit (son katman A53'te) |

İskelet ve el modelleri yeniden eğitilmedi. Lisanslar: [../UCUNCU_TARAF.md](../UCUNCU_TARAF.md).

## A. Kurulum (bir kez)

```bash
pip install torch av==13.1.0 numpy onnx onnxruntime
pip install tensorflow-cpu tf2onnx         # yalnız TFLite -> ONNX için; ayrı bir venv önerilir
bash derleme/ti_kurulum.sh                 # WSL: TI derleme araçları; her yeni terminalde: source ~/ti_ortam.sh
```

## B. Veri

İki yol:

- **AUTSL arşivinden** (şifreler ChaLearn sayfasından, koşullar kabul edilerek:
  <https://chalearnlap.cvc.uab.cat/dataset/40/description/>):
  `python egitim/autsl_indir.py autsl --sifreler train=...,val=...,test=...` → `autsl/secim.csv` ve
  `autsl/{train,val,test}/`. Arşivin tamamı (~22 GB) inmez, yalnız seçilen videolar.
- **v2'nin şifresi açılmış kliplerinden** (şimdiki model bununla eğitildi; 19 kelime 3021 klip, "işaret yok" için
  40 başka işaretten 640 klip): `python egitim/v2_veri_bagla.py ../isaret_dili_v2 autsl` (sembolik bağ, kopya yok).

AUTSL videoları yalnız akademik ve araştırma amaçlıdır; videolar, kareler ve özellikler repoya girmez.

## C. Modelleri hazırlama (ONNX)

```bash
python derleme/poz_hazirla.py                                   # onnx/poz.onnx, onnx/poz.prototxt
python derleme/el_hazirla.py --indir
python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite --output onnx/ti/hand_landmark_full.onnx --opset 13
python derleme/el_hazirla.py                                    # onnx/el.onnx, onnx/el_kirpik.onnx
python derleme/avuc_hazirla.py --indir
python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite --output onnx/ti/palm_detection_full.onnx --opset 13
python derleme/avuc_hazirla.py                                  # onnx/avuc.onnx
```

## D. Özellikler

Her klibin iskelet ve el noktaları (15 FPS, kartla aynı kareler):

```bash
python egitim/ozellik_cikar.py autsl ozellik --turler q90,avuc,avuct [--gpu] [--parca i/4]
python egitim/ozellik_cikar.py autsl ozellik_kirpik --turler avuct --kirp [--gpu] [--parca i/4]   # kart gibi kesilmiş kadraj
```

`--parca i/n` ile n süreç aynı anda çalışır; yarıda kalırsa aynı komut kaldığı yerden devam eder. Türler: `q90`
iskelet yolu (90°'lik adımlarla), `avuc` avuç bulucu, `avuct` avuç bulucu + takip (şimdiki modelin yolu).

## E. Eğitim ve dışa aktarma

```bash
python egitim/egit.py ozellik --deney S6b --ek ozellik_kirpik --cihaz cuda      # zaman_modeli.pt (3 tohum)
python egitim/disari_aktar.py                                                   # onnx/zaman.onnx, siniflar.txt
```

Ekrana her tohumun ve topluluğun ayrılmış test (AUTSL test, 6 işaretçi) doğruluğu yazılır. Deney merdiveni ve
çapraz doğrulama: `python egitim/karsilastir.py ozellik --sonuc sonuc_v3 --isler merdiven,donem,isaretci`
(Güncel, 17 Aralık: bu betik S2-S5 ile birlikte kaldırıldı; dersler [ZAMAN_MODELI.md](ZAMAN_MODELI.md)'de)
(sonuçlar ve S6b'ye giden yol: [ZAMAN_MODELI.md](ZAMAN_MODELI.md)).

Güncel (14 Aralık): kartın zaman modeli **S7** (S6b düzeni; kartın el yolu `iskt` ve avuç yolu birlikte, karma
bozulmalı kopyalar, 2070 klipte geniş "işaret yok" havuzu, doğrulama dahil). `egit.py --deney S6b` yerine
`deneyler/zaman_yeniden/deney.py` ile eğitildi; komutlar, sonuçlar ve S6b'ye dönüş: [ZAMAN_MODELI.md](ZAMAN_MODELI.md)
"S7" bölümü. S6b yedekleri: `zaman_modeli_S6b.pt`, `onnx/zaman_S6b.onnx`, `siniflar_S6b.txt`, `artifacts_16/zaman_S6b/`.

## F. Kalibrasyon ve derleme (WSL)

```bash
python derleme/kalibrasyon_hazirla.py autsl ozellik            # kalibrasyon/{poz,el,el_kirpik,zaman}
python derleme/kalibrasyon_hazirla.py autsl ozellik --yalniz-zaman
python derleme/kalibrasyon_hazirla.py autsl --avuc             # kalibrasyon/avuc
source ~/ti_ortam.sh
python3 -u derleme/derle.py 2>&1 | tee derle_cikti.txt         # zaman, el (16) ve poz (8 bit) -> artifacts_16/
python3 derleme/derle.py artifacts_16 16 zaman                 # yalnız zaman modeli
python3 derleme/derle.py artifacts_16 8 avuc                   # avuç bulucu
xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin            # 2904 2520 olmalı (TIDL 11_00_06_00)
```

Kalibrasyon örnekleri AUTSL kareleri içerir: repoya girmez. Beklenen: her modelde 1 alt grafik; iskelet 287/287,
el 114/114, avuç 144/144 düğüm C7x'te; zaman modelinde son katman bilerek A53'te.
**Kart yalnız TIDL 11_00_06_00 çıktısını açar.**

Avuç bulucunun kart için yazımları ve hata ayıklama (ayrıntı: [EL_BULUCU.md](EL_BULUCU.md)):

```bash
python derleme/avuc_hazirla.py --yeniden-yaz                   # avuc.onnx -> avuc_c.onnx (7x7 simetrik, PReLU yazımı)
python derleme/avuc_hazirla.py --dis-kucultme                  # avuc_c.onnx -> avuc_d.onnx (giriş 192; küçültme A53'te)
python3 derleme/derle.py artifacts_16 16 avuc_d                # kartta kullanılan (16 bit)
python3 derleme/avuc_emule.py avuc_d --kare 0                  # taklit: float'ın avuçlarından kaçı bulunuyor
# Güncel (17 Aralık): aşağıdaki kesit betikleri kaldırıldı, arsiv/deneme-dosyalari etiketinde
python derleme/avuc_kes.py --d                                 # onnx/avuc_kes_d/<ad>.onnx (hatalı katmanı aramak için)
python3 derleme/derle.py artifacts_16 16 avuc_kes_d/01_yuv     # her kesit (aynı anda derlenebilir, ~0,7 GB/süreç)
python3 derleme/kesit_emule.py --kesitler onnx/avuc_kes_d --artifacts artifacts_16/avuc_kes_d
```

## G. Kart taklidi

```bash
python3 derleme/emule_et.py artifacts_16                       # derlenmiş ile float modelin çıktı farkı
python3 derleme/onbellek_doldur.py benim_testlerim artifacts_16 emu.pkl 4
python3 egitim/test_et.py benim_testlerim --artifacts artifacts_16 --onbellek emu.pkl
```

## H. Karta ve yarışma paketine

Kartta `git pull` yeter (bütün klasör). Yarışma klasörü:
`python3 teslim/paketle.py <yarışma reposu>/takimlar/<takım> --sablon <yarışma reposu>/sablon [--test <videolar>]`,
sonra yarışma reposunda `python3 olcum/kontrol.py --takim <takım>` ve kartta
`sudo python3 olcum/calistir.py --takim <takım>`.

## Ne değişince neyi yeniden çalıştırırsın

| Değişiklik | Yeniden çalıştır |
|---|---|
| Yeni eğitim videosu ya da kelime | D → E → F |
| `cekirdek/ortak.py`'de ön işleme, iskelet ya da el kırpması | D → E → F |
| `egitim/egit.py`'de ayar | E → F (yalnız zaman: `derle.py artifacts_16 16 zaman`) |
| El ya da avuç modelinin ONNX'i | C → F (o model) → G; el özellikleri değiştiyse D → E |
| Yalnız test videoları | Hızlı test (ve kartta `kart/kart_tani.py`) |

## Dosyalar

| Dosya | Ne yapar | Nerede |
|---|---|---|
| `cekirdek/ortak.py` | Ayarlar, video okuma (YUV), VPAC taklidi, iskelet ve el özellikleri, el kırpması | her yerde |
| `cekirdek/tanima.py` | Tanıyıcı: üç modeli çalıştırır (PC, kart taklidi ve kart aynı kod) | her yerde |
| `cekirdek/el_bulucu.py` | Avuç bulucunun çözümü (çapa, NMS), el kırpması, takip | her yerde |
| `egitim/autsl_indir.py` | AUTSL'den yalnız gereken videoları indirir | PC |
| `egitim/v2_veri_bagla.py` | v2'nin kliplerini v3 düzenine bağlar | PC |
| `egitim/klip_kucult.py` | Test kliplerini modelin giriş boyutuna küçültür (uzun kenar 512) | PC |
| `egitim/ozellik_cikar.py` | Kliplerin iskelet ve el noktaları | PC |
| `egitim/karsilastir.py` (17 Aralık'ta kaldırıldı, git geçmişinde: 022dc34) | Deney merdiveni, çapraz doğrulama, "işaret yok" ölçüleri | PC |
| `egitim/egit.py` | Zaman modelini eğitir | PC (GPU önerilir) |
| `egitim/disari_aktar.py` | Zaman modelini ONNX'e çevirir | PC |
| `egitim/test_et.py` | Videoları tanır (float ya da kart taklidi) | PC, WSL |
| `egitim/test_listesi.csv` | AUTSL ayrılmış testinin 426 klibi ve etiketleri | — |
| `derleme/poz_hazirla.py`, `el_hazirla.py`, `avuc_hazirla.py` | Modelleri indirir, ONNX'e çevirir, ön işlemeyi ekler | PC |
| `derleme/kalibrasyon_hazirla.py` | Derleyici için gerçek örnekler | PC |
| `derleme/ti_kurulum.sh`, `derle.py` | TI araçları, AM67A için derleme | WSL |
| `derleme/emule_et.py`, `onbellek_doldur.py` | Kart taklidi | WSL |
| `deneyler/el_bulucu_olc.py` | El bulma oranı: iskelet, avuç, takip | PC |
| `deneyler/poz_karsilastir.py` | Kartta kaydedilen canlı karelerde float ile 8 bit iskelet farkı | PC, kart |
| `teslim/paketle.py` | Yarışma reposundaki takım klasörünü kurar | PC, kart |

## v2'den farkı

| | v2 (ASL, 5 kelime) | v3 (Türk İşaret Dili) |
|---|---|---|
| Veri | WLASL + MS-ASL, 317 klip | AUTSL, 19 kelime + "işaret yok" |
| Kare hızı | 7,5 FPS, 16 kare | 15 FPS, 32 kare (yine 2,1 s) |
| El kırpması | A53'te numpy, tam açıyla döndürme | El modelinin içinde (C7x_1), 90°'lik adımlar; kalan açı özellikte düzeltilir |
| İskelet girişi | Görüntü 640'a ölçeklenir | Uzun kenar 512, 640×640 gri tuvalde (VPAC büyütemez) |
