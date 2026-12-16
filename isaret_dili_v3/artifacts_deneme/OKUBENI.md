# El modelinin 16 bit derlemesi (karşılaştırma)

`artifacts_16/el` karışık hassasiyetlidir: kırpma ve çıkış katmanları 16 bit, MediaPipe gövdesi 8 bit.
Buradaki `el_16bit` aynı `onnx/el.onnx`'in tamamen 16 bit derlemesidir.

Kartta ölçüm (`hiz_olc.py`, `kart_tani.py`; AUTSL testinden 80 etiketli klip):

| El modeli | El başına | İskelet + iki el, kare başına | 80 klipte doğruluk | Nokta farkı (kart taklidi, 224'lük kırpma) |
|---|---|---|---|---|
| `el_16bit` | 48,2 ms | 106 ms (en çok 9,4 FPS) | 72/80 | 0,87 / 0,86 px |
| `artifacts_16/el` (karışık) | 18,4 ms | 52,5 ms (en çok 19 FPS) | 72/80 | 2,59 / 3,11 px |
| tamamı 8 bit (repoda yok) | — | — | — | 7,4 / 6,6 px; "el var" çıktısı çalışmıyor |

MediaPipe'ın gruplu (depthwise) evrişimleri C7x'te 16 bitte yavaş. Karşılaştırmak için:

    sudo python3 kart/hiz_olc.py --el artifacts_deneme/el_16bit
    sudo python3 kart/kart_tani.py ~/kart_testi/etiketli --el artifacts_deneme/el_16bit
