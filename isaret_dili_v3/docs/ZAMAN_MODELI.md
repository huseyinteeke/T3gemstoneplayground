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
- Güncel (14 Aralık): yapıldı; sonuç S7 (aşağıdaki bölüm), kartta S6b'nin yerini aldı.

## S7: kartın yoluyla, karma bozulmayla ve geniş "işaret yok" havuzuyla yeniden eğitim (14 Aralık 2026)

Güncel: kartın zaman modeli artık **S7**. S6b dosyaları geri dönülebilir biçimde yanında duruyor (aşağıda "S6b'ye
dönüş"). Kart kodu değişmedi: kart yalnız `artifacts_16/zaman` ve `siniflar.txt` okuyor; sınıflar ve sıraları aynı.

**Ne denendi:** S6b'nin düzeni (genişlemeler 1,2,4,4; gizli 256; dal 64; bırakma 0,4; hız/ayna/afin/el düşürme/maske
çoğaltması; mixup 0,5; SGD 200 dönem; 3 tohum, log-olasılık ortalaması; 15 FPS, 32 kare) sabit tutuldu, her hücrede
**yalnız veri** değişti. Her hücre öncekine tek bir değişiklik ekler, böylece her adımın etkisi ayrı görünür:

| Hücre | Değişiklik | Eğitim havuzu (bir el yolu için) |
|---|---|---|
| A | S6b'nin el yolu: takip → avuç bulucu → iskelet (`avuct`) | tam + kart kadrajı, 5472 (işaret yok 800) |
| B | kartın el yolu: takip → iskelet kutusu (`iskt`) | aynı |
| C | B + karma bozulmalı kopyalar (her 3. klip; gürültü σ 3–12, bulanıklık, parlaklık %50–100) | + tam ve kart kadrajı karma |
| D | C + geniş "işaret yok" havuzu (aşağıda) | işaret yok 800 → 5208 |
| E | D, iki el yolu birlikte (`iskt` ve `avuct` örnekleri aynı havuzda) | iki katı (22 876) |
| F | B + geniş "işaret yok" havuzu (karmasız; olumsuz havuzun karmadan ayrı etkisi) | |

**Geniş "işaret yok" havuzu** (`egitim/olumsuz_indir.py`, liste `egitim/olumsuz_klipleri.csv`): AUTSL eğitim
bölümünden, hedef 19 kelime ve eski 40 olumsuz işaret dışındaki 207 işaretin her birinden 10 klip, 2070 klip, 31
işaretçi (tohum 0). Eski havuz 40 işaretten 400 klipti. Tam ve kart kadrajlı (`--kirp`) özellikleri çıkarıldı.

**Ölçüm düzeni** (`deneyler/zaman_yeniden/`): her hücre 3 tohum, topluluk = log-olasılık ortalaması.
- Doğrulama (`dog_*`): AUTSL doğrulama bölümü, 6 işaretçi, 496 klip (376 kelime + 120 işaret yok). Hücre eğitimlerinde
  doğrulama işaretçileri **eğitimden çıkarıldı**; seçim yalnız buna bakılarak yapıldı.
- Test (`test_*`): ayrılmış AUTSL test, 426 klip. Eğitime, seçime ve kalibrasyona girmedi (`deney.py` bunu denetler).
- Her küme tam kadraj ve kart kadrajı (`--kirp`, yüksekliğin %60–85'i), hem `iskt` hem `avuct` el yolu ile.
- Ölçüler: makro F1 (20 sınıf), 19 kelime doğruluğu (işaret yok dışı kliplerde), işaret yok reddi.

**Makro F1** (topluluk; sütunlar: tam avuct / tam iskt / kart avuct / kart iskt):

| Hücre | Doğrulama | Test |
|---|---|---|
| S6b (eski kart modeli, doğrulama eğitimde) | — | 0,961 / 0,952 / 0,964 / 0,948 |
| A | 0,956 / 0,949 / 0,939 / 0,908 | 0,941 / 0,941 / 0,952 / 0,934 |
| B | 0,953 / 0,952 / 0,938 / 0,919 | 0,938 / 0,942 / 0,948 / 0,942 |
| C | 0,957 / 0,957 / 0,937 / 0,930 | 0,937 / 0,937 / 0,945 / 0,943 |
| D | 0,963 / 0,954 / 0,936 / 0,925 | 0,943 / 0,957 / 0,956 / 0,959 |
| **E** | **0,974 / 0,970 / 0,937 / 0,921** | **0,962 / 0,963 / 0,969 / 0,956** |
| F | 0,947 / 0,954 / 0,929 / 0,922 | 0,949 / 0,955 / 0,960 / 0,950 |

**19 kelime doğruluğu / işaret yok reddi**, test (aynı sütun sırası):

| Hücre | 19 kelime | İşaret yok reddi |
|---|---|---|
| S6b | 0,977 / 0,971 / 0,977 / 0,958 | 0,908 / 0,883 / 0,892 / 0,892 |
| A | 0,967 / 0,971 / 0,974 / 0,954 | 0,842 / 0,825 / 0,842 / 0,842 |
| B | 0,964 / 0,974 / 0,967 / 0,967 | 0,858 / 0,817 / 0,867 / 0,833 |
| C | 0,967 / 0,974 / 0,971 / 0,967 | 0,842 / 0,792 / 0,842 / 0,842 |
| D | 0,925 / 0,954 / 0,938 / 0,958 | 0,958 / 0,933 / 0,975 / 0,942 |
| E | 0,948 / 0,958 / 0,948 / 0,938 | 0,975 / 0,958 / 0,992 / 0,975 |
| F | 0,935 / 0,941 / 0,944 / 0,941 | 0,958 / 0,958 / 0,975 / 0,950 |

**Adım adım ne öğrendik:**
- **Kartın yoluyla eğitmek (A → B)** kartın asıl koşulunu (kart kadrajı + `iskt`) iyileştiriyor: doğrulama 0,908 →
  0,919, test 0,934 → 0,942. Avuç yolunda kayıp yok. Eğitim ile kartın el kutusu arasındaki fark gerçek bir kayıptı.
- **Karma bozulma (B → C)** doğrulamada `iskt` kümelerini +0,5…+1,1 puan iyileştiriyor, testte nötr (11 Aralık
  bulgusuyla aynı). Gürültülü kart kamerasına karşı sigorta olarak tutuldu.
- **Geniş işaret yok havuzu (B → F, C → D)** en büyük etki: test işaret yok reddi 0,79–0,87 → 0,93–0,98. Bedeli 19
  kelime doğruluğunda 1–4 puan (model belirsizken "işaret yok" diyor). Makro F1 testte yükseliyor (kart iskt 0,943 →
  0,959). Kartta boşta dururken kelime uydurmanın asıl çaresi bu.
- **İki el yolu birlikte (D → E)** doğrulamada en büyük sıçrama (tam kadraj +1,1…+1,6 puan); model iki farklı el
  kutusu dağılımını görünce kartın karışık kipine (`iskelet_takip_avuc`) de uyuyor. Kart kadrajında doğrulama yaklaşık
  aynı.
- A–C hücrelerinin testteki işaret yok reddi S6b'den düşük: bu hücrelerde doğrulama işaretçileri (ve onların 400
  olumsuz klibi) eğitimde yoktu; S6b'de vardı. Kıyas son modelde (doğrulama dahil) yapıldı.

**Seçim kuralı (önceden konmuş):** dört doğrulama kümesinin topluluk makro F1 ortalaması en yüksek hücre:
A 0,9381, B 0,9407, C 0,9453, D 0,9446, **E 0,9506**, F 0,9379 → E. Test seçime bakılmadan ölçüldü. (C ile D
doğrulamada eşit, testte D açık önde; ama seçim testle yapılmadı.)

**Son model S7 = E düzeni + doğrulama da eğitimde (`--tam-val`)**, 3 tohum. Testte S6b ile kıyas (topluluk):

| Test | S6b F1 | S7 F1 | S7 19 kelime | S7 işaret yok reddi |
|---|---|---|---|---|
| tam avuct | 0,961 | **0,970** | 0,958 | 0,983 |
| tam iskt | 0,952 | **0,969** | 0,971 | 0,950 |
| kart avuct | 0,964 | **0,974** | 0,954 | 1,000 |
| kart iskt | 0,948 | **0,953** | 0,938 | 0,967 |
| ortalama | 0,956 | **0,967** | | |

Geçme koşulu (paketlemeden önce kondu): test F1 ortalaması S6b'den yüksek **ve** kart iskt F1 S6b'den düşük değil →
geçti (`karar.json`). S6b'ye göre: işaret yok reddi 0,88–0,91 → 0,95–1,00; 19 kelime doğruluğu 1–3 puan düşük.

**Kart için dışa aktarma:** `egitim/disari_aktar.py` (ONNX, 3 tohum tek grafik), kalibrasyon yalnız eğitim/doğrulama
özelliklerinden (`kalibrasyon_hazirla.py ... --yalniz-zaman`; test yok), 16 bit derleme: 1 alt grafik, 42/43 düğüm
C7x, 0,89 ms/kare, DDR 4,2 MB/kare; başlık `29 04 25 20` (TIDL 11_00_06_00). Kart taklidi (TIDL emülasyonu) ile float,
test pencerelerinin hepsinde (`deneyler/zaman_yeniden/emule_test.py`, 4 × 426):

| Test | Aynı karar | Float doğruluk | Taklit doğruluk | Olasılık farkı ort / en çok |
|---|---|---|---|---|
| kart avuct | 1,0000 | 0,9671 | 0,9671 | 0,0013 / 0,019 |
| kart iskt | 1,0000 | 0,9460 | 0,9460 | 0,0014 / 0,034 |
| tam avuct | 1,0000 | 0,9648 | 0,9648 | 0,0010 / 0,036 |
| tam iskt | 0,9953 | 0,9648 | 0,9624 | 0,0010 / 0,023 |

`derleme/emule_et.py --modeller zaman`: 50/50 aynı karar, logit kosinüsü 1,0000.

**S6b'ye dönüş** (dosyalar yan yana duruyor):

```bash
cp zaman_modeli_S6b.pt zaman_modeli.pt && cp onnx/zaman_S6b.onnx onnx/zaman.onnx && cp siniflar_S6b.txt siniflar.txt
rm -rf artifacts_16/zaman && cp -r artifacts_16/zaman_S6b artifacts_16/zaman     # karta artifacts_16/zaman kopyalanır
```

**Açık:** gerçek kart kamerasıyla canlı deneme (özellikle 19 kelimede kaçırma artışı hissediliyor mu; gerekirse
işaret yok eşiği/kaydırması kartta ayarlanır). 39 kelimelik deneme ayrı dalda (`zaman-39-kelime`).

**Yeniden üretme** (betikler `deneyler/zaman_yeniden/`; veri git dışında):

```bash
# özellikler: kartın yolu ve avuç yolu, tam ve kart kadrajı; karma kopyalar; geniş olumsuz havuz
python egitim/ozellik_cikar.py <autsl kaynak> <kök>/ozellik_iskt --turler avuct,iskt --gpu --el-gpu [--parca i/n]
python egitim/ozellik_cikar.py <autsl kaynak> <kök>/kirpik_iskt --turler avuct,iskt --gpu --el-gpu --kirp
python deneyler/el_ust_sinir/bozuk_cikar.py karma <kök>/karma_iskt --veri <autsl kaynak> --bolum train,val --her 3 --turler avuct,iskt --el-gpu [--kirp]
python egitim/olumsuz_indir.py         # 2070 klip -> autsl_olumsuz/ (git dışı), sonra ozellik_cikar ile olumsuz_iskt, olumsuz_kirpik_iskt
# hücre eğitimi (tohum başına), özet ve seçim, son model, değerlendirme
python deneyler/zaman_yeniden/deney.py E --el karisik --karma --olumsuz --tohum 0 --cihaz cuda --veri <kök> --cikti <kök>/sonuc
python deneyler/zaman_yeniden/ozet.py <kök>/sonuc --hucreler A,B,C,D,E,F --sec <kök>/secim.json
python deneyler/zaman_yeniden/deney.py SON --el karisik --karma --olumsuz --tam-val --tohum 0 --cihaz cuda --veri <kök> --cikti <kök>/son_egitim
python deneyler/zaman_yeniden/degerlendir.py <kök>/SON.pt SON <kök>/son --birlestir <kök>/son_egitim/SON__t{0,1,2}.pt
# dışa aktarma ve derleme (yukarıdaki gibi), sonra kart taklidi
python deneyler/zaman_yeniden/emule_test.py --hazirla <kök>/test_pencereleri.npz
source ~/ti_ortam.sh && python3 deneyler/zaman_yeniden/emule_test.py artifacts_16/zaman --pencereler <kök>/test_pencereleri.npz
```

Bütün zincir `deneyler/zaman_yeniden/kuyruk.py` ile bağımlılıklı kuyrukta koştu (bu makinenin yolları; 12 GB bellekte
aynı anda en çok 6 iş: 9 özellik çıkarımı birlikte belleği doldurup WSL'i kilitledi). Süreler (RTX 4060 Laptop, 6 iş
birlikte): hücre eğitimi 22–55 dk, son model 63 dk, çıkarım ~10 klip/dk/süreç.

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

## Kart varsayılanı yeniden S6b (14 Aralık 2026, canlı kamera)

Canlı kamerada (`--el-bulucu iskelet_takip_avuc`) S6b, S7'den belirgin biçimde daha iyi tanıdı (tek kişi, sayısal
ölçüm yok). Kliplerde S7 önde kalıyor (200 klipte 191/200, S6b 187/200), ama canlı sonuç esas alındı.
Varsayılan `zaman` = S6b, `--yok-kayma` 0. S7 `zaman_S7` adıyla duruyor (`--yok-kayma 1` ile kullanılır).

## S7 canlı kliplerle yeniden eğitildi (15 Aralık 2026)

Güncel: `zaman_S7` dosyaları (`zaman_modeli_S7.pt`, `onnx/zaman_S7.onnx`, `artifacts_16/zaman_S7`) yeni S7 ile
değiştirildi; eski S7 git geçmişinde (6e4e80e). Kart varsayılanı (`zaman` = S6b) değişmedi.

**Sorun:** kendi kameramızla çekilen 115 klipte (tek kişi; kart: S6b kelime 87/95, işaret yok 8/20; S7 73/95, 18/20) S7'nin
kelime hatalarının hepsi "işaret yok"tu. Kliplerde ellerin %45'i kadrajın altından çıkıyor (AUTSL %2): omuzlar kare
yüksekliğinin 0,63'ünde (AUTSL 0,49), omuz altında 1,1 omuz genişliği yer var (AUTSL 2,6). Kadraj fiziksel olarak
düzeltilecek (kamera masanın ön kenarına); kart kodu değişmedi.

**Eğitim** (`deneyler/zaman_yeniden/colab_s7_canli.ipynb`, Colab L4; S7 düzeni `--el karisik --karma --olumsuz`):
canlı klipler (512x384, 15 FPS, kırpmasız; yandaki .csv'ler kullanılmadı) havuza 5 kez girdi. Sınıf başına ada göre
son 2 klip, işaret yok için son 8 (46 klip) ayrıldı; eğitime ve seçime girmedi. Seçim AUTSL doğrulamada (4 küme makro F1
ortalaması); AUTSL test seçime girmedi. Hücreler 3 tohum, topluluk (canlı sütunu yalnız bilgi için, seçime girmedi):

| Hücre | Değişiklik | AUTSL doğrulama F1 | ayrılmış canlı F1 iskt / avuct |
|---|---|---|---|
| G | yalnız canlı klipler | 0,9586 | 0,923 / 0,942 |
| O15 / O10 | işaret yok oranı 0,15 / 0,10 (`--yok-oran`) | 0,9494 / 0,9491 | 0,929 / 0,923 ; 0,948 / 0,961 |
| W50 / W25 | kayıpta işaret yok ağırlığı (`--yok-agirlik`) | 0,9544 / 0,9514 | 0,942 / 0,961 ; 0,936 / 0,950 |
| K15 / **K20** | kelime klipleri 1,5 / 2 kat (`--kelime-kat`), işaret yok aynı | 0,9567 / **0,9589** | 0,961 / 0,961 ; 0,923 / 0,942 |

Seçilen K20; son model K20 + doğrulama dahil (`--tam-val`), 3 tohum. İşaret yok ağırlığını ya da oranını azaltmak
AUTSL doğrulamada kaybettirdi. Canlı sütunda farklar 1-2 klip (46 klip), gürültü düzeyinde.

**Sonuç** (kartın yöntemi: tohum logit ortalaması, işaret yok logit'inden kayma, orta pencere; float):

| Model | AUTSL test makro F1 tam avuct / tam iskt / kart avuct / kart iskt | kelime (kart iskt) | işaret yok reddi (kart iskt) | ayrılmış canlı F1 iskt / avuct | canlı kelime / işaret yok (iskt) |
|---|---|---|---|---|---|
| S6b | 0,961 / 0,952 / 0,964 / 0,948 | 293/306 | 107/120 | 0,784 / 0,827 | 32/38, 3/8 |
| eski S7, kayma 0 | 0,970 / 0,969 / 0,974 / 0,953 | 287/306 | 116/120 | 0,783 / 0,800 | 30/38, 8/8 |
| eski S7, kayma 2 | 0,962 / 0,964 / 0,977 / 0,953 | 300/306 | 103/120 | 0,840 / 0,853 | 32/38, 7/8 |
| yeni S7, kayma 0 | 0,959 / 0,959 / 0,973 / 0,949 | 286/306 | 115/120 | 0,923 / 0,942 | 34/38, 8/8 |
| **yeni S7, kayma 1** | 0,967 / 0,967 / 0,980 / 0,962 | 296/306 | 112/120 | 0,961 / 0,942 | 36/38, 8/8 |
| yeni S7, kayma 2 | 0,960 / 0,962 / 0,970 / 0,952 | 301/306 | 101/120 | 0,948 / 0,980 | 36/38, 7/8 |

Ayrılmış canlı klipler aynı kişi ve aynı oturumdan: **iyimser**. Asıl ölçü, kadraj düzeltildikten sonra başka bir
oturumda (mümkünse başka kişiyle) çekilecek kliplerle kartta yapılmalı. AUTSL testi kartın kamerasını ve kadrajını
temsil etmiyor (eski S7 AUTSL'de önde, canlıda geride kaldı): karar ölçüsüne canlı klipler girmeli.

**Önerilen `--yok-kayma`: 1.** AUTSL doğrulamada en iyisi 0 (0: 0,9589; 0,5: 0,9568; 1: 0,9563; 2: 0,9479), 1'in
bedeli 0,003; canlı kliplerde iskt yolunda 2 kelime kazandırıyor, işaret yok reddi aynı. Kadraj değişince yeni kliplerle
yeniden bakılmalı.

**Kart:** 16 bit, TIDL 11_00_06_00 (başlık `29 04 25 20`), C7x 42/43 düğüm, 0,89 ms/kare. Taklit: kalibrasyon 50/50
aynı karar; AUTSL test ve canlı orta pencereleri (2976 karar, kayma 0/1/2) 1 farklı karar. Denemek için:

```bash
cp zaman_modeli_S7.pt zaman_modeli.pt && cp onnx/zaman_S7.onnx onnx/zaman.onnx       # siniflar.txt aynı
rm -rf artifacts_16/zaman && cp -r artifacts_16/zaman_S7 artifacts_16/zaman     # kartta: --yok-kayma 1
```
(S6b'ye dönüş yukarıdaki gibi.)

**Yeniden üretme:** `colab_s7_canli.ipynb` (Drive'da yalnız özellik paketleri, video yok; paketlerin üretimi defterin
başında). Yerelde aynı hücre: `python deneyler/zaman_yeniden/deney.py K20 --el karisik --karma --olumsuz --canli
~/isaret_v3_calisma/canli --kelime-kat 2 [--tam-val] --tohum T`. Karşılaştırma: `deneyler/zaman_yeniden/canli_rapor.py`.

## Kart varsayılanı: yeni S7, `--yok-kayma` 1 (15 Aralık 2026)

`zaman` = yeni S7 (canlı kliplerle eğitilmiş), `--yok-kayma` varsayılanı 1 (kart_tani, canli, canli_tani). Kartta ölçüm
(rapor: `benim_testlerim/RAPOR_yeniS7.md`, git dışı): AUTSL 200 klip 190/200 (kayma 1), kendi ayrılmış 46 klibimizde
kelime 35/38, işaret yok 7/8; modelin bilmediği 20 işaretin 200 klibinde ret 171/200 (S6b 96/200).
S6b'ye dönüş: `cp zaman_modeli_S6b.pt zaman_modeli.pt && cp onnx/zaman_S6b.onnx onnx/zaman.onnx &&
rm -rf artifacts_16/zaman && cp -r artifacts_16/zaman_S6b artifacts_16/zaman`, kartta `--yok-kayma 0`.

## S2-S5'ten öğrendiklerimiz (17 Aralık 2026; modelleri ve kodu kaldırıldı)

Ara modeller S2-S5 artık kullanılmıyor: ayarları `egit.py`'den, karşılaştırma betiği `egitim/karsilastir.py` depodan
kaldırıldı (gerekirse git geçmişinde: 022dc34). Geriye kalan dersler:

| Model | Ne denendi | Sonuç | Ders |
|---|---|---|---|
| S2 | 7,5 yerine 15 FPS, 32 kare | çapraz doğrulama 0,919 | 15 FPS ve ~2,1 s pencere kaldı |
| S2k | iki ortak evrişim katmanı | 0,919 -> 0,932 (p < 0,0001) | daha derin zaman ağı işe yarıyor; S6'da genişlemeli evrişimle sürdü |
| S3 | el kırpması modelin içinde, 90°'lik adımlarla | 0,932 -> 0,923 (p = 0,01) | ~1 puan kayıp, A53'ün yükünü azaltmak için kabul edildi |
| S3y | döndürmesiz kırpma | 0,910; el bulma %76,6 -> %65,1 | eli döndürmek gerekli |
| S4 | "işaret yok" sınıfı | AUTSL test: kelime 0,954, işaret yok 0,692, genel 0,880 | ret için az ve tek tip olumsuz örnek yetmiyor; S7'de havuz genişletildi |
| S5 | takip + avuç bulucu + iskelet yedeği | kelime 0,925, işaret yok 0,792, genel 0,887; kart gibi kesilmiş kadrajda yalnız 0,594 | el yolu değişince yeniden eğitim şart; tam kadraj sonucu kartı göstermiyor, kesilmiş klipler eğitime girmeli (S6b: 0,951) |
| S5a | avuç bulucu, takipsiz | 0,853 (S5 0,855) | AUTSL'de fark yok; takip yüze yakın ellerde gerekli |
| S5e4, S5e3 | "el var" eşiği 0,4 / 0,3 | 0,850 / 0,849 | kazanç yok, eşik 0,5 kaldı |

S2-S3 ile S4-S5'in çapraz doğrulama değerleri doğrudan karşılaştırılamaz: S4'ten itibaren "işaret yok" sınıfı da var.

## S7 kopyaları kaldırıldı (17 Aralık 2026)

Güncel: varsayılan `zaman` zaten yeni S7. Aynı içerikli `zaman_S7` dosyaları kaldırıldı; yukarıdaki "zaman_S7'yi kopyala"
komutları artık gerekmez. Geri dönüş modeli `zaman_S6b` duruyor.

## 39 kelime denemesinin özeti (dalı kapatıldı, etiket `arsiv/zaman-39-kelime`)

19 kelimeye 20 kelime eklendi (hasta, ilaç, eczane, iğne, tuvalet, yorgun, acıkmak, beklemek, ben, sen, neden, kim, yarın,
kötü, polis, tehlike, para, aile, üzgün, saat): 40 sınıf, S7 düzeni, kart kodu aynı. Canlı klipler eğitimde yoktu.

Kartta 400 AUTSL test klibi (14 Aralık; sınıf başına 10):

| Model | `--yok-kayma` | Eski 19 (190) | Yeni 20 (200) | İşaret yok (10) | Toplam |
|---|---|---|---|---|---|
| S7-39 | 0 | 182 | 184 | 2 | 368 |
| S7-39E (geniş olumsuz havuz) | 0 | 172 | 170 | 7 | 349 |
| S7-39E | 1 | 176 | 175 | 7 | 358 |
| S7-39E | 2 | 179 | 181 | 7 | 367 |

- Kelime sayısını ikiye katlamak eski 19 kelimede AUTSL testinde neredeyse hiç kayıp getirmedi (0,958'e karşı 0,954-0,958).
- Makro F1 ile seçim 40 sınıfta yanlış alarmı görmüyor ("işaret yok" ölçütün 1/40'ı): seçime ret oranı da katılmalı.
- Öneri S7-39E'ydi: S7-39 boşta dururken kelime uyduruyor (PC'de ret ~0,8).
- Ayrıntılı tablolar, modeller ve yeniden üretme komutları etikette.

## Ekip klipleri 512'ye küçültüldü, Mert eklendi (19 Aralık 2026)

`benim_testlerim/canli_*` yalnız test içindir (467 klip: Mert 136, Hüseyin 115, Oğuzhan 115, Bünyamin 101). Dikkat:
Hüseyin'in 69 klibi yeni S7'nin eğitiminde kullanılmıştı; onun bütün klipleriyle çıkan sonuç iyimserdir.

Mert (1080p), Bünyamin (1080p) ve Oğuzhan (720p) 512x288'e küçültüldü (`egitim/klip_kucult.py`, H.264 crf 12, sessiz,
kare hızı aynı). Hüseyin'inkiler zaten 512x384. İskelet modelinin 640x640 girişinde görüntünün uzun kenarı 512'dir.
Asıl boyutla karşılaştırma (PC, float, kelime / işaret yok; Bünyamin ve Oğuzhan'da `nasil`, `tesekkur` hariç):

| Kişi | El yolu | S7 k1 asıl | S7 k1 512 | S6b asıl | S6b 512 |
|---|---|---|---|---|---|
| Mert | avuct | 104/113, 11/23 | 101/113, 11/23 | 103/113, 10/23 | 104/113, 11/23 |
| Mert | iskt | 99/113, 10/23 | 98/113, 10/23 | 97/113, 10/23 | 99/113, 11/23 |
| Bünyamin | avuct | 72/73, 11/20 | 71/73, 11/20 | 73/73, 3/20 | 72/73, 3/20 |
| Bünyamin | iskt | 71/73, 7/20 | 72/73, 6/20 | 71/73, 9/20 | 70/73, 7/20 |
| Oğuzhan | avuct | 76/85, 17/20 | 76/85, 17/20 | 81/85, 9/20 | 83/85, 11/20 |
| Oğuzhan | iskt | 79/85, 17/20 | 78/85, 17/20 | 84/85, 10/20 | 82/85, 11/20 |

Model aynı boyutta görüntü görüyor; fark yalnız sıkıştırmadan ve sınırdaki kliplerde iki yöne de oynuyor. Sonuçları
karşılaştırırken hep 512'lik klipler kullanılmalı. S7 Mert'te `yardim` (2/7) ve `hayir` (3/6) kliplerini "işaret yok"
sayıyor (avuct); 12 yanlış alarmının 8'inde olasılık 0,40'ın altında.
