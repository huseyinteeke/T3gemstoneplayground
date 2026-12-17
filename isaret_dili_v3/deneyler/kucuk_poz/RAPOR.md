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

## 3. Kartta ölçüm (14 Aralık; iskelet ve el C7x'te, VPAC, `iskelet_takip`, 200 klip)

| Zaman modeli | `--yok-kayma` | Kelime (190) | isaret_yok (10) | Toplam |
|---|---|---|---|---|
| karttaki | 0 | 185 | 2 | 187 |
| karttaki | -2 | 181 | 8 | 189 |
| `zaman_iskt.onnx` | 0 | 177 | 9 | 186 |
| `zaman_iskt.onnx` | +2 | 184 | 9 | 193 |
| ikisinin olasılık ortalaması | 0 | 183 | 8 | 191 |

- Varsayılan ayarda yeni model kartta üstün DEĞİL: kelimeleri "işaret yok" diye fazla reddediyor.
- +2 / -2 değerleri bu 200 test klibinde seçildi (ayrı doğrulama kümesi yok); canlı denemeyle doğrulanmalı.
- PC float'taki 195/200 kartta çıkmadı; olası neden kartta el modelinin nicemlenmiş çıktısı (denenmedi: eğitim
  verisine karttan çıkarılan ya da gürültü eklenmiş özellikler katmak).
- `zaman_iskt.onnx` yalnız A53'te float denendi (C7x için derlenmedi); `onnx/zaman.onnx` değiştirilmedi.

## 4. Küçük iskelet modeli kartta
TI config.yaml ayarlarıyla TIDL 11_00_06_00'da derlendi; C7x_2'de tek başına, rastgele girişle: ort. 35,0 ms,
medyan 33,1, p95 51,9 (bugünkü model hatta 43,5 ms; koşullar aynı değil). 325 düğümün 216'sı C7x'te: TI'ın
`deny_list`'i çıkış işlemlerini A53'te bırakıyor. Sonraki deneme: `deny_list` olmadan derlemek (`derle.py`'deki
poz ayarları gibi). Kartta doğruluğu ölçülmedi.

## 5. WSL'in S7 modeli kartta (`zaman-yeniden` dalı 62a8aee, aynı 200 klip)

S7 derlenmiş haliyle (zaman modeli C7x'te): 187/200 (kelime 177/190, isaret_yok 10/10), 16,9 kare/s. A53'te float
koşu aynı sayıları verdi.

| Zaman modeli | `--yok-kayma` 0 | +1 | +2 |
|---|---|---|---|
| S6b (karttaki) | 185 + 2 = 187 | 186 + 2 = 188 | 186 + 1 = 187 |
| S7 (WSL) | 177 + 10 = 187 | 181 + 10 = 191 | 184 + 9 = 193 |
| S6bi | 177 + 9 = 186 | 182 + 9 = 191 | 184 + 9 = 193 |

(kelime /190 + isaret_yok /10 = toplam /200.) Kayma değerleri bu test kliplerine bakılarak karşılaştırıldı.

**14 Aralık: S7 karta varsayılan model yapıldı** (`--yok-kayma` varsayılanı 1). Kartta varsayılan ayarlarla 200
klip: 191/200 (kelime 181/190, isaret_yok 10/10). Eski modele dönüş: `docs/ZAMAN_MODELI.md` ("S6b'ye dönüş") ve
`--yok-kayma 0`.

Güncel (17 Aralık 2026): `zaman_iskt.onnx` depodan kaldırıldı (`arsiv/deneme-dosyalari` etiketinde); yerini S7 aldı.
