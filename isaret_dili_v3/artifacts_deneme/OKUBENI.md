# El modeli denemeleri (hız)

Kartta el modeli 16 bitte el başına ~36 ms sürüyor (MediaPipe'ın gruplu evrişimleri 16 bitte yavaş); iki elle kare
başına ~106 ms, en çok ~9 FPS. Buradaki derlemeler aynı `onnx/el.onnx`'in 8 bitlik denemeleri; şimdiki model
(`artifacts_16/el`) değişmedi.

| Klasör | Ayar | TI simülatörü | Kart taklidinde nokta farkı (224'lük kırpma) |
|---|---|---|---|
| `artifacts_16/el` (şimdiki) | 16 bit | süre veremedi (kartta 36 ms) | 0,87 / 0,86 px (düz / devrik) |
| `el_8bit_karisik` | kırpma + çıkış katmanları 16 bit, gövde 8 bit | 5,4 ms | 2,59 / 3,11 px |

Kartta denemek:

    sudo python3 hiz_olc.py --el artifacts_deneme/el_8bit_karisik
    sudo python3 kart_tani.py ~/kart_testi/etiketli --el artifacts_deneme/el_8bit_karisik
