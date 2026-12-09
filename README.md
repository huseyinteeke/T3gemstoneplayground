# Türk İşaret Dili tanıma: T3 Gemstone O1 (kart dalı)

20 Türk İşaret Dili kelimesini (+ "işaret yok") kameradan gerçek zamanlı tanır. Bütün sinir ağları
kartın **C7x/MMA hızlandırıcısında (TIDL, 8 bit)** çalışır.

**Kartta çalıştırmak için: [KART_KURULUM.md](KART_KURULUM.md)**

## Zincir

| Adım | Model | Giriş | Nerede |
|---|---|---|---|
| 1 | Vücut bulucu (`pose_detector`, yalnız kişi kaybolunca) | 224×224 | C7x |
| 2 | Vücut noktaları (`pose_landmarks_detector`) | 256×256 | C7x |
| 3 | El kutusu düzeltici (`hand_roi_refinement`, her el için) | 256×256 | C7x |
| 4 | El noktaları (`hand_landmarks_detector`, her el için) | 224×224 | C7x |
| 5 | İşaret modeli (`isaret_v2`, 3 sn'lik nokta dizisi → kelime) | nokta dizisi | C7x |

- 1-4 MediaPipe Holistic'in içindeki modeller. ONNX'e çevrildi. Kartta kırpma ve normalizasyon yükü
  olmasın diye uint8 giriş ve normalizasyon modelin içine alındı.
- TIDL'de yanlış hesaplanan üç katman türü, matematiksel olarak birebir eşdeğer katmanlarla
  değiştirildi: 2×2 tüm-harita Conv, PRelu, ayrık BatchNorm (Mul+Add). 8 bit için kanal başına
  ölçekleme kullanıldı.
- 5 numara bizim eğittiğimiz küçük bir zaman-evrişim modeli (~352 bin parametre).

## Dosyalar

| Dosya | Ne |
|---|---|
| `kart_calistir.py` | Ana program: kamera (canlı) ya da video klasörü (doğruluk), sonunda hız raporu |
| `kart_zincir.py` | 4 MediaPipe modelini zincirleyen kod (kırpma, takip, nokta hesabı) |
| `ozellik.py` | Noktalardan işaret modeli girdisi (eğitimdekiyle birebir aynı kod) |
| `modeller/kart_u8/*.onnx` | Kart için hazırlanmış 4 MediaPipe modeli |
| `modeller/isaret_v2.onnx`, `kelimeler_isaret_v2.txt` | İşaret modeli ve sınıfları |
| `tidl_kart/<model>/` | TIDL 11.00 derleme dosyaları (C7x için, AM67A) |

Ortam değişkenleri: `KART_SAGLAYICI=cpu` (hızlandırıcısız karşılaştırma), `KART_CEKIRDEK=2` (iki C7x).

## Doğruluk (doğrulama kümesi, eğitimde görülmeyen kişiler)

| | Sonuç |
|---|---|
| İşaret modeli, 32 bit | %98,7 (396 video) |
| Tüm zincir, 8 bit kart taklidi (PC'de TIDL emülasyonu) | 59/60 (60 videoluk alt küme; 32 bit 60/60) |

Kartta ölçülen hız ve doğruluk: (kart denemesinden sonra eklenecek)

## Veri seti ve lisanslar

- **Veri seti:** AUTSL (Ankara Üniversitesi Türk İşaret Dili veri seti; Sincan & Keleş, 2020). Hugging Face
  yansısından (`aipieces/AUTSL`) indirildi. Yansının lisansı belirtilmemiş; AUTSL'nin kendi kullanım
  koşulları (akademik/araştırma) geçerlidir. **Repoda hiçbir video veya görüntü yoktur**; yalnızca eğitilmiş
  model ağırlıkları vardır. 18 yaş altı veri kullanılmadı.
- **MediaPipe Holistic modelleri:** Google, Apache 2.0 lisansı.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic, Claude Opus)**: kod yazımı, hata ayıklama, TIDL derleme ve doğrulama
  betikleri ile belgelerde yardımcı olarak kullanıldı. Kararlar ve denemeler proje ekibi tarafından
  yönetildi ve sonuçlar ölçülerek doğrulandı.
