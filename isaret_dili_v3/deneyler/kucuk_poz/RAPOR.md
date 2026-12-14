# Küçük iskelet modeli ve kart yoluna göre zaman modeli (14 Aralık 2026)

Colab (L4). Zaman modeli S6b ayarlarıyla sıfırdan, 3 tohum; el özelliği `iskt` (takip + iskelet kutusu,
avuç bulucusuz: kartın varsayılan yolu) = `egit.py`'deki `S6bi`. Defter: `isaret_dili_kucuk_poz_deneyi.ipynb`.

## 1. İskelet modeli: yolox_s 640 ile yoloxpose tiny 416 (ayrılmış AUTSL testi, 606 klip)

| İskelet modeli | Tam kadraj kelime | Tam kadraj "yok" reddi | Kart kadrajı kelime | Kart kadrajı "yok" reddi |
|---|---|---|---|---|
| yolox_s 640 (bugünkü) | 0,961 (294/306) | 0,913 | 0,935 | 0,893 |
| tiny 416 | 0,948 (290/306) | 0,927 | 0,935 | 0,910 |

Tiny'nin karttaki süresi ölçülmedi: TI'ın hazır derlemesi (11_00_08) karttaki TIDL ile (11_00_06) uyumsuz.

## 2. Karttaki zaman modeli ile `S6bi` (200 kart testi klibi, PC float)

| Zaman modeli | Kelime (190) | isaret_yok (10) | Toplam |
|---|---|---|---|
| karttaki (`onnx/zaman.onnx`, avuç bulucu özellikleriyle eğitildi) | 186 | 2 | 188 |
| `S6bi` (bizim iskelet modeli) | 185 | 10 | 195 |

Sınırlar: PC float ölçümü; negatif yalnız 10 klip (606'lık testte 300 negatifte ret %89-91).
