# Zaman modelinin iyileştirilmesi (10 Aralık 2026)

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
