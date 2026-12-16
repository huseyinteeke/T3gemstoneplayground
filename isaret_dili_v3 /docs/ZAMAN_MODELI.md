# Zaman modeli: S5'ten S6b'ye (10 Aralık 2026)

Hedef: 0,95 doğruluk. Başlangıç S5 (AUTSL test genel 0,887). Sonuç S6b + kesilmiş kadraj: tam kadraj 0,953,
kart gibi kesilmiş kadraj 0,951.

## Araştırma

- Kaggle GISLR (Google, izole işaret, nokta tabanlı) üst sıralar: 1D evrişim yığınları + yoğun veri çoğaltma
  (yeniden örnekleme / hız, yatay çevirme, afin, zaman ve kanal maskesi, mixup), topluluk.
- AUTSL'de nokta tabanlı en iyi yöntemler (SL-GCN, SPOTER) daha büyük ve uzun zaman alıcı alanlı modeller.
- TIDL (AM67A): 3x1 evrişim, BatchNorm, ReLU, genişlemeli evrişim C7x'te; Softmax/LayerNorm/MatMul (dikkat)
  kısıtlı. Bu yüzden dikkat yerine genişlemeli evrişim seçildi.
- Eski modelin zayıflığı: iki ortak katman, alıcı alan ~7 kare, sonra zaman ortalaması: hareketin sırası
  neredeyse görülmüyordu.

## Gruplu çapraz doğrulama (37 işaretçi, 5 kat, 2 tohum, 60 dönem)

| Deney | Değişiklik (S5 üzerine) | CV |
|---|---|:---:|
| S5 | — | 0,855 |
| S6h | hız çoğaltması (0,75-1,33) | 0,861 |
| S6y | ayna (sol/sağ, solak işaretçi) | 0,886 |
| S6f | afin (ölçek, dönme, kayma) | 0,870 |
| S6d | el düşürme (kartta el kaybı) | 0,850 |
| S6x | zaman maskesi | 0,851 |
| S6u | mixup | 0,857 |
| S6c | hız + ayna + afin + el düşürme | 0,902 |
| S6m | dört evrişim, genişleme 1-2-4-4 | 0,862 |
| S6mg | S6m, gizli 192, dallar 48 | 0,878 |
| S6gc | S6mg + bütün çoğaltmalar | 0,909 |
| S6gcu | S6gc + mixup | 0,913 |
| **S6b** | gizli 256, dallar 64, bırakma 0,4, bütün çoğaltmalar + mixup | **0,918** |

Tek başına en etkili: ayna. Çoğaltmalar birlikte ve büyük model birbirini tamamlıyor.

## Kart kadrajı (kesilmiş klipler)

Kartın kamerası yakın: dirsekler, bazen eller kadraj dışında. AUTSL klipleri `ozellik_cikar.py --kirp` ile
klibe özgü yakınlıkla (yüksekliğin %60-85'i, üstten, ortadan ±%5) kesilip özellikleri yeniden çıkarıldı
(`ozellik_kirpik/`, git dışı). Kesilmiş test kartın vekilidir.

| Model | Tam kadraj genel | Kesilmiş kadraj genel |
|---|:---:|:---:|
| S5 | 0,887 | 0,594 |
| S6gc | 0,918 | 0,615 |
| S6b | 0,915 | 0,599 |
| S6gc + kesilmiş klipler | 0,948 | 0,941 |
| **S6b + kesilmiş klipler (son model)** | **0,953** | **0,951** |

Son model ayrıntı (tam / kesilmiş): 19 kelime 0,971 / 0,977; işaret olmayana "işaret yok" 0,908 / 0,883.

## S6b'nin eğitimi (son model, `egitim/egit.py --deney S6b`)

**Girdi, kare başına 116 sayı** (kartla aynı kod: `cekirdek/ortak.py`):
- İskelet, 34: 11 nokta (burun, gözler, kulaklar, omuzlar, dirsekler, bilekler) × (x, y, güven) + "kişi var".
  x, y omuz ortasına göre kaydırılıp omuz genişliğine bölünür (kişinin yeri ve uzaklığı önemsizleşir); omuz yoksa
  son bilinen ölçü, o da yoksa kişi kutusu. Güveni 0,2'nin altındaki noktalar sıfır. Elin vücuda göre konumu
  buradan (bilekler) gelir.
- Eller, 82 (sol, sağ; her biri 41): 20 noktanın bileğe göre (x, y)'si, kırpma kenarına bölünmüş ve önkol yönüne
  döndürülmüş + "el var". El modelinin skoru 0,5'in altındaysa o elin 41 sayısı sıfır. El şeklini anlatır, konumu değil.
- **El kutusu: `avuct` yolu** (takip → avuç bulucu → dirsek görünüyorsa iskelet). Kart şu an iskelet yolunda:
  [SORUNLAR.md](SORUNLAR.md).
- Pencere 32 kare (15 FPS, 2,1 s); test ve kart klibin tam orta penceresine bakar.

**Veri:** 6464 klip, 37 işaretçi: AUTSL train + val (3232, tam kadraj, `ozellik/`) ve aynı kliplerin kart gibi
kesilmiş hâli (3232, `ozellik_kirpik/`). Test (6 işaretçi, 426 klip) eğitime girmedi.

**Örnek üretimi (her dönem):**
- Kelime: klibin ortası ±0,4 s rastgele kaydırılır; %50 olasılıkla 0,75–1,33 kat hız.
- "İşaret yok": örneklerin %25'i. Bunun %5'i kişisiz pencere, %30'u durgun pencere (klibin başındaki/sonundaki
  duruş), kalanı listede olmayan AUTSL işaretleri.
- Çoğaltma: ayna %50; afin %70 (iskelet ölçek ±%15, dönme ±10°, kayma; eller ölçek ±%10, dönme ±10°); el düşürme
  %30 (bir elin 2–12 karesi sıfır); zaman maskesi %30 (2–6 kare sıfır); sıfır olmayan değerlere Gauss gürültüsü
  σ = 0,02; grupların %50'sinde mixup.

**Model ve eniyileme:** genişlemeli 1B evrişim (genişlemeler 1-2-4-4), gizli 256, el dalı 64, bırakma 0,4; 20 çıkış.
SGD (lr 0,01, momentum 0,9, ağırlık azaltma 1e-4), kosinüs öğrenme oranı, 200 dönem, grup 16, çapraz entropi
(etiket yumuşatma 0,1). 3 tohum (0, 1, 2); kartta üçünün log-olasılık ortalaması.

**Sonuç (AUTSL test, avuç yolu, PC float):** top-1 0,953 (tek tohumlar 0,944 / 0,944 / 0,946), makro F1 0,956,
kesilmiş kadraj 0,951. **İskelet yoluyla (kartın şimdiki yolu), tam kadraj: 0,927.**

## Makro F1, el yolları ve karma bozulmalı eğitim (11 Aralık 2026)

Ayrıntı ve kod: [deneyler/el_ust_sinir/RAPOR.md](../deneyler/el_ust_sinir/RAPOR.md).

- **Makro F1 de raporlanmalı:** test dengesiz (306 kelime + 120 "işaret yok"); top-1 "işaret yok"a ağırlık veriyor.
  F1 ile sıralama değişebiliyor: aynı kurulumda iskelet yoluyla eğitilen model (F1 0,942) avuç yoluyla eğitilenden
  (0,926) iyi, top-1'de tersi görünüyordu. `deneyler/el_ust_sinir/ozet.py`, `bozuk_olc.py`, `taban.py`, `yol_olc.py`
  F1 yazar.
- **El modeli darboğaz değil:** MediaPipe Hands (aynı `hand_landmark_full` ağı) ile fark 15 FPS'te +1,3–2,0, 7,5 FPS'te
  +2,7–4,0 puan; ama bizim el modeli MediaPipe'ın kutusuyla 0,941–0,952 alıyor. Fark kutudan geliyor; el modeli
  büyütülmez. 7,5 FPS doğruluğu artırmıyor.
- **S6b, el yoluna göre (yeniden eğitim yok, top-1 / makro F1):** tam kadraj avuç + takip 0,958 / 0,961, yalnız iskelet
  0,927 / 0,936, iskelet + takip 0,946 / 0,952; kart kadrajı 0,953 / 0,964, 0,904 / 0,911, 0,939 / 0,948.
- **İki geçişli el** (noktalardan yeni kutu, el modeli ikinci kez): noktalar MediaPipe'a yaklaştı ama doğruluk düştü
  (avuç 0,919 → 0,909). Bırakıldı.
- **Karma bozulmalı eğitim** (eğitim kliplerinin üçte birinin rastgele tür ve şiddette bozulmuş kopyası: gürültü
  σ 3–12, 33 ms bulanıklık, parlaklık %50–100, karışık; tek ortama göre ayarlanmadı), 6 tohum, avuç yolu, makro F1:
  temiz 0,926 → 0,928, bulanık 0,914 → 0,926, gürültü 0,813 → 0,827, hepsi birden 0,399 → 0,457. Kart kurulumunda
  (kesilmiş klipler dahil) testte temiz F1 −0,6 göründü ama eğitimde olmayan AUTSL doğrulama işaretçilerinde karma
  daha iyi (0,970 / 0,951; kart kadrajı 0,944 / 0,934); "işaret yok" kaydırması gerekmiyor. Henüz kart modeline
  alınmadı.
- **Gürültü en büyük risk:** σ=10 sensör gürültüsünde −10 puan; gürültü + karanlık + bulanıklık birlikteyken el bulma
  çöküyor (%79 → %3). Kırpmadan önce yumuşatma işe yaramadı.
- **Sıradaki:** zaman modelini kartın yoluyla (iskelet + takip, `--turler iskt`) ve karma veriyle yeniden eğitmek;
  kart kadrajlı kliplerin `iskt` özellikleri henüz çıkarılmadı.
- Güncel (14 Aralık): yapıldı; 19 kelimelik sonuç S7 `zaman-yeniden` dalında, 39 kelimelik deneme aşağıda.

## 39 kelime denemesi: S7-39 (dal `zaman-39-kelime`, 14 Aralık 2026)

Güncel: bu dalda zaman modeli **40 sınıf** (19 kelime + 20 yeni kelime + işaret yok). Ana kart modeli değil, deneme:
19 kelimelik sonuç S7 `zaman-yeniden` dalında. Kart kodu değişmedi; kelime listesi `cekirdek/ortak.py`'den okunur
(`KELIMELER19 + EK_KELIMELER + [ISARET_YOK]`), `tanima.py` model ile liste uyuşmazsa durur.

**Yeni 20 kelime** (`EK_KELIMELER`): hasta, ilaç, eczane, iğne, tuvalet, yorgun, acıkmak, beklemek, ben, sen, neden,
kim, yarın, kötü, polis, tehlike, para, aile, üzgün, saat. Seçim ölçütü: hastane/yardım/günlük ihtiyaç bağlamı ve
sık soru-kişi kelimeleri; eski 40 işaretlik olumsuz havuzda ve geniş olumsuz havuzda yok ("işaret yok" ile
çakışmaz); "hastane" takım kararıyla dışarıda. Veri: bu kelimelerin AUTSL'deki bütün klipleri
(`egitim/kelime_ekle_indir.py`): eğitim 2495, doğrulama 378, test 338. Test yine eğitime, seçime ve kalibrasyona
girmedi.

**Düzen:** 19 kelimelik deneyle aynı (S6b mimarisi ve çoğaltmaları, aynı A–F hücreleri, 3 tohum topluluğu, aynı
seçim kuralı). Doğrulama 874 klip, test 764 klip (19 kelimelik test kümesinin 426 klibi + yeni kelimelerin 338
klibi; işaret yok klipleri aynı). Sütunlar: tam avuct / tam iskt / kart avuct / kart iskt. "39 kelime": işaret yok
dışı kliplerde doğruluk; "eski 19": yalnız eski 19 kelimenin kliplerinde doğruluk (40 sınıf arasından karar).

| Hücre | Doğrulama makro F1 (40 sınıf) | Test makro F1 | Test işaret yok reddi | Test eski 19 |
|---|---|---|---|---|
| A avuct | 0,938 / 0,925 / 0,930 / 0,901 | 0,923 / 0,912 / 0,928 / 0,904 | 0,750 / 0,767 / 0,792 / 0,792 | 0,954 / 0,958 / 0,967 / 0,925 |
| B iskt | 0,937 / 0,934 / 0,917 / 0,916 | 0,916 / 0,922 / 0,917 / 0,916 | 0,767 / 0,758 / 0,792 / 0,792 | 0,948 / 0,964 / 0,948 / 0,944 |
| C +karma | 0,939 / 0,939 / 0,920 / 0,913 | 0,913 / 0,917 / 0,925 / 0,907 | 0,675 / 0,700 / 0,750 / 0,692 | 0,964 / 0,974 / 0,951 / 0,951 |
| D +olumsuz | 0,932 / 0,932 / 0,911 / 0,905 | 0,912 / 0,917 / 0,914 / 0,907 | 0,900 / 0,908 / 0,958 / 0,917 | 0,912 / 0,941 / 0,902 / 0,912 |
| E iki el yolu | 0,937 / 0,933 / 0,924 / 0,913 | 0,919 / 0,923 / 0,923 / 0,904 | 0,942 / 0,942 / 0,967 / 0,942 | 0,918 / 0,951 / 0,915 / 0,899 |
| F B+olumsuz | 0,934 / 0,929 / 0,914 / 0,899 | 0,904 / 0,908 / 0,909 / 0,900 | 0,892 / 0,900 / 0,933 / 0,917 | 0,905 / 0,922 / 0,899 / 0,905 |

Doğrulama işaret yok reddi: A 0,88–0,93, B 0,90–0,94, C 0,87–0,91, D 0,96–0,98, E 0,98–0,99, F 0,95–0,98.

**Seçim kuralı** (dört doğrulama kümesinin topluluk makro F1 ortalaması): A 0,9235, B 0,9261, **C 0,9277**,
D 0,9203, E 0,9269, F 0,9187 → C. Farklar tohum oynamasının (±0,002–0,005) içinde.

**Kuralın zayıf noktası:** 40 sınıfta "işaret yok" makro F1'in yalnız 1/40'ı; ölçüt yanlış alarmı neredeyse
cezalandırmıyor. C'nin doğrulamadaki işaret yok reddi (0,87–0,91) E'ninkinden (0,98–0,99) açıkça düşük, F1'i ise
yalnız 0,0008 yüksek. Bu yüzden **test sonuçlarına bakmadan, yalnız bu doğrulama farkıyla** E düzeninin son modeli de
eğitildi (alternatif). Sonraki 40+ sınıflı seçimlerde ölçüte işaret yok reddi (ya da yanlış alarm oranı) eklenmeli.

**Son modeller** (doğrulama dahil, 3 tohum), test:

| Test | S7-39 (C, varsayılan) F1 | İşaret yok reddi | Eski 19 | 39 kelime | S7-39E (E) F1 | İşaret yok reddi | Eski 19 | 39 kelime |
|---|---|---|---|---|---|---|---|---|
| tam avuct | 0,932 | 0,792 | 0,958 | 0,947 | 0,931 | 0,933 | 0,954 | 0,913 |
| tam iskt | 0,922 | 0,783 | 0,974 | 0,936 | 0,928 | 0,917 | 0,964 | 0,911 |
| kart avuct | 0,927 | 0,817 | 0,951 | 0,933 | 0,934 | 0,967 | 0,951 | 0,908 |
| kart iskt | 0,918 | 0,792 | 0,941 | 0,922 | 0,918 | 0,950 | 0,935 | 0,887 |

**19 kelimelik S7 ile karşılaştırma** (aynı eski 19 kelime ve aynı işaret yok klipleri; sütun sırası aynı):
- Eski 19 kelimenin doğruluğu: S7 0,958 / 0,971 / 0,954 / 0,938; S7-39 0,958 / 0,974 / 0,951 / 0,941; S7-39E
  0,954 / 0,964 / 0,951 / 0,935. **20 kelime eklemek eski 19 kelimede neredeyse hiç kayıp getirmiyor.**
- İşaret yok reddi: S7 0,983 / 0,950 / 1,000 / 0,967; S7-39E 0,933 / 0,917 / 0,967 / 0,950; S7-39 0,78–0,82.
- Yeni kelimelerle birlikte 39 kelime doğruluğu 0,89–0,95; makro F1 (40 sınıf) 0,918–0,934 (S7'de 20 sınıf 0,953–0,974).
- Yorum: kelime sayısını ikiye katlamak mümkün görünüyor; bedeli yeni kelimelerin kendi doğruluğu ve (E düzeninde)
  biraz daha fazla "işaret yok" kaçırması. Kart için önerim **S7-39E**: S7-39 kartta boşta dururken S6b'den bile sık
  kelime uydurur (işaret yok reddi 0,8). Karar takımın; canlı denemeyle doğrulanmalı.

**Kart için dışa aktarma** (ikisi de): ONNX (3 tohum tek grafik, 40 sınıf), kalibrasyon yalnız 19 kelimelik
eğitim/doğrulama özelliklerinden (`--yalniz-zaman`, test yok), 16 bit: 42/43 düğüm C7x, 0,89 ms/kare, başlık
`29 04 25 20`. Kart taklidi ile float, 4 × 764 test penceresi:

| Test | S7-39 aynı karar | S7-39 olasılık farkı ort / en çok | S7-39E aynı karar | S7-39E olasılık farkı ort / en çok |
|---|---|---|---|---|
| kart avuct | 1,0000 | 0,0014 / 0,030 | 0,9987 | 0,0021 / 0,059 |
| kart iskt | 1,0000 | 0,0014 / 0,034 | 0,9987 | 0,0022 / 0,035 |
| tam avuct | 1,0000 | 0,0013 / 0,038 | 1,0000 | 0,0014 / 0,061 |
| tam iskt | 1,0000 | 0,0013 / 0,049 | 1,0000 | 0,0016 / 0,061 |

**Dosyalar ve geçiş** (bu dalda):
- Varsayılan S7-39: `zaman_modeli.pt`, `onnx/zaman.onnx`, `artifacts_16/zaman/`, `siniflar.txt` (40 sınıf).
- Alternatif S7-39E: `zaman_modeli_E.pt`, `onnx/zaman_E.onnx`, `artifacts_16/zaman_E/` (sınıflar aynı).
- S6b yedekleri (20 sınıf): `zaman_modeli_S6b.pt`, `onnx/zaman_S6b.onnx`, `siniflar_S6b.txt`, `artifacts_16/zaman_S6b/`.
  S6b'ye ya da S7'ye dönmek için `cekirdek/ortak.py` de 20 sınıfa dönmeli: en kolayı ana dala / `zaman-yeniden`
  dalına geçmek.

```bash
# S7-39E'yi karta varsayılan yapmak (kart artifacts_16/zaman ve siniflar.txt okur)
cp zaman_modeli_E.pt zaman_modeli.pt && cp onnx/zaman_E.onnx onnx/zaman.onnx
cp artifacts_16/zaman_E/* artifacts_16/zaman/
```

**Yeniden üretme:** 19 kelimelik S7 bölümündeki komutlar (`zaman-yeniden` dalı), ek olarak:

```bash
python3 egitim/kelime_ekle_indir.py <kök39>/autsl_ek     # yeni 20 kelimenin bütün klipleri (git dışı)
python egitim/ozellik_cikar.py <kök39>/autsl_ek <kök39>/ozellik_iskt --turler avuct,iskt --gpu --el-gpu [--kirp]
python deneyler/el_ust_sinir/bozuk_cikar.py karma <kök39>/karma_iskt --veri <kök39>/autsl_ek --bolum train,val --her 3 --turler avuct,iskt --el-gpu [--kirp]
python deneyler/zaman_yeniden/deney.py C --el iskt --karma --tohum 0 --cihaz cuda --veri <kök19> --ek-veri <kök39> --cikti <kök39>/sonuc
python deneyler/zaman_yeniden/deney.py SONE --el karisik --karma --olumsuz --tam-val --tohum 0 --cihaz cuda --veri <kök19> --ek-veri <kök39> --cikti <kök39>/son_egitim_E
python deneyler/zaman_yeniden/degerlendir.py <kök39>/SONE.pt SONE <kök39>/son --ek-veri <kök39> --birlestir <kök39>/son_egitim_E/SONE__t{0,1,2}.pt
```

Süreler (RTX 4060 Laptop, 6 iş birlikte): hücre eğitimi 32–89 dk, son model 44 dk (C) / 66–79 dk (E).

## Yeniden üretme

```bash
python egitim/ozellik_cikar.py autsl ozellik_kirpik --turler avuct --gpu --kirp [--parca i/4]
python egitim/egit.py ozellik --deney S6b --ek ozellik_kirpik --cihaz cuda
python egitim/disari_aktar.py && python derleme/kalibrasyon_hazirla.py autsl ozellik --yalniz-zaman
source ~/ti_ortam.sh && python3 derleme/derle.py artifacts_16 16 zaman    # 42/43 düğüm C7x, 0,89 ms; 29 04 25 20
```

Not: model seçimi (S6b ile S6gc) ayrılmış teste de bakılarak yapıldı; CV de aynı sırayı veriyor.
Açık: gerçek kart kamerasıyla ölçüm; kesme oranının kartın kadrajına uyup uymadığı.

## Kaynaklar

- Sincan ve Keleş, ChaLearn LAP Large Scale Signer Independent Isolated Sign Language Recognition Challenge (AUTSL),
  CVPRW 2021: https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Sincan_ChaLearn_LAP_Large_Scale_Signer_Independent_Isolated_Sign_Language_Recognition_CVPRW_2021_paper.pdf
- Vázquez-Enríquez vd., Isolated Sign Language Recognition With Multi-Scale Spatial-Temporal Graph Convolutional
  Networks, CVPRW 2021: https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Vazquez-Enriquez_Isolated_Sign_Language_Recognition_With_Multi-Scale_Spatial-Temporal_Graph_Convolutional_Networks_CVPRW_2021_paper.pdf
- Boháček ve Hrúz, Sign Pose-Based Transformer for Word-Level Sign Language Recognition (SPOTER), WACVW 2022:
  https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf
- One Model is Not Enough: Ensembles for Isolated Sign Language Recognition, Sensors 2022:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9269724
- Google Isolated Sign Language Recognition (Kaggle) 2. sıra çözümü (mixup, zaman/kanal maskesi):
  https://github.com/ffs333/2nd_place_GISLR
- 1. sıra çözümünün özeti (1D evrişim yığını, nokta seçimi), CS231n 2024:
  https://cs231n.stanford.edu/2024/papers/live-non-isolated-sign-language-recognition-using-transformers.pdf
- TI TVM/TIDL desteklenen işlemler: https://software-dl.ti.com/codegen/docs/tvm/tvm_tidl_users_guide/supported-operators.html
- edgeai-tidl-tools, sürümlere göre işlem desteği (AM67A kısıtları):
  https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/supported_ops_rts_versions.md

## 39 kelime modellerinin kartta ölçümü (14 Aralık 2026)

400 AUTSL test klibi (39 kelime + işaret yok, 10'ar; liste `egitim/test_klipleri_39.csv`, indirme
`egitim/test_klipleri_39_indir.py`). İskelet ve el C7x'te, VPAC, `iskelet_takip`. S7-39 C7x'te derlenmiş; S7-39E
hem A53'te float hem C7x'te derlenmiş ölçüldü (derlenmiş: 349/400, `--yok-kayma 0`).

| Model | `--yok-kayma` | Eski 19 (190) | Yeni 20 (200) | isaret_yok (10) | Toplam (400) | Makro F1 |
|---|---|---|---|---|---|---|
| S7-39 | 0 | 182 | 184 | 2 | 368 (0,920) | 0,915 |
| S7-39E | 0 | 172 | 170 | 7 | 349 (0,873) | 0,888 |
| S7-39E | 1 | 176 | 175 | 7 | 358 (0,895) | 0,903 |
| S7-39E | 2 | 179 | 181 | 7 | 367 (0,917) | 0,918 |

16,5-16,9 kare/s. Kayma değerleri bu test kliplerinde karşılaştırıldı. "isaret_yok" yalnız 10 klip.
