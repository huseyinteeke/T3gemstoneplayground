# El kırpmasını modelin içine almak

v2'de iki elin kırpması (önkol yönünde döndürülmüş 224×224) A53'te numpy ile yapılıyordu: PC'de 4,7 ms/el, kartın
A53'ünde bunun birkaç katı; ardışık düzende C7x_1'in el işini bekletiyordu. v3'te kırpma el modelinin ilk
katmanlarıdır ve C7x_1'de çalışır. A53'te yalnızca kırpmayı tanımlayan seyrek ağırlık matrisleri kurulur
(PC'de 0,18 ms/el).

## Biçim

Kırpma çift doğrusal örneklemedir. Döndürme 90°'nin katıysa (0, 90, 180, 270) iki eksene ayrılır ve iki matris
çarpımı olur: `K = A · Y · Bᵀ` (`A` [224, 640]: her kırpma satırı için iki giriş satırının ağırlığı; `B` aynısı
sütunlar için). 90° ve 270°'de sonuç devrilir (transpoze). Önkolun kalan açısı (en çok ±45°) kırpmada değil
özellikte düzeltilir: el noktaları bu açı kadar geri döndürülür (`ortak.el_ozelligi`), böylece özellik v2'deki gibi
her zaman önkol yönündedir.

| Kısım | Modeldeki işlem | Neden bu biçim |
|---|---|---|
| Y | `K = ay · Y · bxT`, sonra `[K, Kᵀ] · sec` (`sec` = [I; 0] ya da [0; I]) | Devrik seçimi matris çarpımıyla: değişkenle çarpma ya da toplama TIDL'de yanlış sonuç verdi |
| UV | `X = [[U; V], [Uᵀ; Vᵀ]]` (640×640), `K_uv = auv · (X − 128) · bcT + 128` | `auv` blok köşegen (U ve V ayrı satırlar), devrik seçimi `bcT`'nin hangi yarısının dolu olduğunda |
| Renk | en yakın komşu büyütme (UV) + 1×1 evrişim (BT.601) | v2'deki gibi |

## TIDL'de denenenler (11.0, PC'de kart taklidi)

| Deneme | Sonuç |
|---|---|
| GridSample (ızgara girişli ya da model içinde) | Çıktı float'la ilişkisiz (korelasyon ~0) |
| Matris çarpımıyla döndürmesiz kırpma (yalnız Y) | Birebir doğru (ortalama fark 0,005 gri seviye) |
| Devrik seçimi: değişken ölçekle çarpma, maske, birim matrisle çarpma + toplama | Tam 1/16 ölçek hatası |
| Devrik seçimi: `[K, Kᵀ] · sec` | Birebir doğru |
| UV: işaretli değerlerde seçim (−128 ortalı) | ±16'da kırpılıyor |
| UV: yeniden şekillendirme / transpoze / dilimleme | Kayma (~112) ya da ~30'a varan hatalar |
| UV: devriğiyle yan yana, seçim `bcT`'de | Birebir doğru |
| İki değişken girişli çıkarma (Sub) | Desteklenmiyor (grafik bölünüyor) |

Ders: değişken girişler yalnız matris çarpımına girsin; seçimler sabit 0/1 matrislerle yapılsın. Kalibrasyon
örneklerinin yarısı devrik olmalı (`kalibrasyon_hazirla.py`), yoksa devrik dalın aralığı yanlış ölçülür.

## Ölçümler

- **Kırpma (E3, yalnız kırpma + renk):** 21/21 düğüm C7x'te, 1 alt grafik. TI simülatörü 2,84 ms/el, DDR 3,5 MB.
  Kart taklidinde float'tan ortalama fark 0,013-0,015 gri seviye (en büyük 1,4), düz ve devrik aynı.
- **El modeli (kırpma + MediaPipe, 16 bit):** 114/114 düğüm C7x'te, 1 alt grafik. Kart taklidinde noktaların
  float'tan farkı ortalama 0,87 px (düz kırpma, 21 el) ve 0,86 px (devrik, 20 el), 224'lük kırpmada; v2'nin el
  modelinde ~0,8 px. "El var" kararı 50/50 aynı. Kartta bu çıktı 0,04-0,81 aralığında doyuyor (v2'de de); yalnızca
  0,5 eşiğiyle kullanıldığı için zararsız.
- **Eğitim ile kart aynı mı:** aynı videoda kart kodunun (`tanima.py`) özellikleri ile eğitim özellikleri
  (`ozellik_cikar.py`): iskelet birebir aynı; el ortalama 0,0005 farklı (eğitimde kırpma uint8'e yuvarlanır, modelde
  float kalır; eğitimdeki gürültü 0,02).
- **El bulunma oranı** (AUTSL test, 323 klip, iskeletin el kutusu olan her el): tam açıyla döndürme (v2) %78,4;
  90°'lik adımlar (v3) %76,6; döndürmesiz %65,1. Özellik farkı v2 ile v3 arasında ortalama 0,025 (kırpma kenarı
  birimiyle). Doğruluğa etkisi (ÇD, 37 işaretçi): S2k 0,932 → S3 0,923 (p = 0,01); döndürmesiz 0,910.
- **Veri aktarımı:** el modelinin girişleri (iskelet girişi + ağırlık matrisleri) el başına ~3 MB; A53 bunları
  TIDL'in tamponlarına kopyalar. Kartta `kart_tani.py`'nin "el" süresinin içindedir.
