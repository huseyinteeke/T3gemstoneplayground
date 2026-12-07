# Üçüncü taraf modeller ve veriler

## MediaPipe Hands: hand_landmark_full (`onnx/el.onnx`, `artifacts_16/el/`)

- Kaynak: Google MediaPipe, <https://github.com/google-ai-edge/mediapipe>
- Lisans: Apache License 2.0, metni: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)
- Değişiklikler (`el_hazirla.py`): TFLite'tan ONNX'e çevrildi (tf2onnx); girişe NV12 → RGB dönüşümü eklendi, ilk
  evrişimin ağırlıkları 1/255 ile ölçeklendi; kullanılmayan çıkışlar atıldı; TI TIDL ile 16 bit derlendi.
  Ağırlıklar yeniden eğitilmedi.

## TI YOLOX-s-pose-ti-lite (`onnx/poz.onnx`, `artifacts_16/poz/`)

- Kaynak: TI edgeai-modelzoo, `yolox_s_pose_ti_lite_640_20220301` (edgeai-yolox ile eğitilmiş)
- Lisans: edgeai-yolox deposu TI kodu için BSD-3-Clause, YOLOX'tan gelen kod için Apache 2.0 (Megvii) içerir.
  Model zoo, modellerin farklı kaynaklardan geldiğini ve "deneme ve geliştirme için sunulduğunu, üretimde kullanım
  için olmadığını" belirtir. Ağırlık dosyası için ayrı bir lisans ifadesi bulunamadı.
- Değişiklikler (`poz_hazirla.py`): girişe NV12 → BGR dönüşümü eklendi; TI'ın karışık hassasiyet ayarlarıyla 8 bit
  derlendi. Ağırlıklar yeniden eğitilmedi.

## Eğitim verisi

WLASL ve MS-ASL (Computational Use of Data Agreement, C-UDA). Videolar bu repoda yok ve dağıtılmaz; `veri_indir.py`
indirme betiğidir. Repodaki zaman modeli bu verilerle eğitildi.
