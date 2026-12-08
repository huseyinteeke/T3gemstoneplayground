# Üçüncü taraf modeller ve veriler

## MediaPipe Hands: hand_landmark_full (`onnx/el.onnx`, `artifacts_16/el/`)

- Kaynak: Google MediaPipe, <https://github.com/google-ai-edge/mediapipe>
- Lisans: Apache License 2.0, metni: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- Değişiklikler (`el_hazirla.py`): TFLite'tan ONNX'e çevrildi (tf2onnx). Girişe el kırpması (iskelet girişinden,
  matris çarpımlarıyla, 90°'lik adımlarla döndürülmüş) ve NV12 → RGB dönüşümü eklendi. İlk evrişimin ağırlıkları
  1/255 ile ölçeklendi, kullanılmayan çıkışlar atıldı. TI TIDL ile 16 bit derlendi.
  Ağırlıklar yeniden eğitilmedi. `onnx/el_kirpik.onnx` aynı modelin kırpılmış el alan sürümüdür (v2; yalnız hız
  karşılaştırması için).

## TI YOLOX-s-pose-ti-lite (`onnx/poz.onnx`, `artifacts_16/poz/`)

- Kaynak: TI edgeai-modelzoo, `yolox_s_pose_ti_lite_640_20220301` (edgeai-yolox ile eğitilmiş)
- Lisans: edgeai-yolox deposu TI kodu için BSD-3-Clause, YOLOX'tan gelen kod için Apache 2.0 (Megvii) içerir.
  Model zoo, modellerin farklı kaynaklardan geldiğini ve "deneme ve geliştirme için sunulduğunu, üretimde kullanım
  için olmadığını" belirtir. Ağırlık dosyası için ayrı bir lisans ifadesi bulunamadı.
- Değişiklikler (`poz_hazirla.py`): girişe NV12 → BGR dönüşümü eklendi; TI'ın karışık hassasiyet ayarlarıyla 8 bit
  derlendi. Ağırlıklar yeniden eğitilmedi.

## Eğitim verisi: AUTSL

- Kaynak: Ankara Üniversitesi CVML, <https://cvml.ankara.edu.tr/datasets/>. Videolar ChaLearn'ün resmî arşivinden
  indirildi (<https://chalearnlap.cvc.uab.cat/dataset/40/description/>). Hugging Face'teki kopyalar kullanılmadı.
- Koşullar: veri seti yalnız akademik ve araştırma amaçlı yayımlanmıştır; ticari kullanım yoktur. Videolar, kareler,
  çıkarılmış özellikler ve kalibrasyon örnekleri bu repoda yoktur ve dağıtılmaz. `autsl_indir.py` indirme
  betiğidir; arşivin şifreleri ChaLearn sayfasından, koşullar kabul edilerek alınır.
- Repodaki zaman modeli AUTSL'den çıkarılmış iskelet ve el noktalarıyla eğitildi. Yarışma dışında kullanılacaksa
  veri setinin sahibine danışılmalıdır (iletişim: <https://cvml.ankara.edu.tr/datasets/>).
- Atıf: Sincan, O. M., Keles, H. Y. "AUTSL: A Large Scale Multi-modal Turkish Sign Language Dataset and Baseline
  Methods". IEEE Access, vol. 8, pp. 181340-181355, 2020.
