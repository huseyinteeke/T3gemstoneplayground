# İskeletten bağımsız el bulucu (avuç bulucu)

Sorun (docs/KART_DEVIR_NOTU.md): kartın kamerası yakın ve alçakken dirsekler kadraj dışında kalıyor. Eski yol
(`ortak.el_kutulari`) el kutusunu dirsek -> bilek yönünden kurduğu için dirsek yokken kutu yanlış yere, çoğunlukla
avucun altına düşüyor ve el modeli eli kaybediyor. 8 bit nicemleme ya da iskelet modeli sorunun nedeni değil.

## Ne yapıldı

| Parça | Dosya | Nerede çalışır |
|---|---|---|
| MediaPipe palm detection (full, 192x192, Apache 2.0) + önünde küçültme ve renk dönüşümü | `avuc_hazirla.py` -> `onnx/avuc.onnx` | C7x_2, iskeletten hemen sonra |
| Çapa çözme, ağırlıklı NMS, el kırpması (ROI), sol/sağ, takip | `el_bulucu.py` | A53 (numpy, < 1 ms) |
| Ölçüm: eski ve yeni yol aynı karelerde | `el_bulucu_olc.py` | PC |

- Giriş, iskelet modelinin girişiyle aynı tampondur (640x640 NV12, görüntü sol üstteki 512x512'de). Sol üstteki 512x512
  sabit ağırlık matrisleriyle 192x192'ye küçültülür (alan ortalaması, `Y = A · Y · Aᵀ`). Ek bir VPAC çıkışı gerekmez.
- Sondaki Transpose/Reshape/Concat çıkarıldı: model 4 ham evrişim çıkışı verir, A53'te `avuc_ham()` birleştirir.
- Kanal ekseninde sıfır dolgu (Pad) TIDL'de desteklenmediği için eşdeğer 1x1 evrişimle değiştirildi; bu yapılmadan
  model 4 alt grafiğe bölünüyordu. Şimdi 1 alt grafik, 144/144 düğüm C7x'te.
- Derleme: `python3 derle.py artifacts_16 8 avuc` (TIDL 11_00_06_00, ağ başlığı `29 04 25 20`). Gövde 8 bit, ön kısım
  ve çıkış evrişimleri 16 bit. TI'ın başarım simülatörüne göre C7x'te **4,7 ms/kare** (bütçe 10-15 ms).
  Kalibrasyon: `python kalibrasyon_hazirla.py autsl --avuc` (24 kare, yarısı kırpılmış kadraj).
- Kırpmanın biçimi `ortak.el_kutulari` ile aynıdır: `[sol, sağ]`, her biri `(cx, cy, kenar, açı)` ya da `None`.

### Kırpmanın seçimi (her el için sırayla)

1. **Takip**: önceki karede el bulunduysa (el modeli "el var" >= 0,5), kırpma o karenin el noktalarından kurulur
   (MediaPipe'ın yolu: ölçek 2,0, parmaklar yönünde 0,1 kaydırma).
2. **Avuç bulucu**: el kaybolduysa avuç tespitinden (ölçek 2,6, kayma 0,5; dönüş bilekten orta parmak tabanına).
   Kişi kutusunun dışındaki avuçlar atılır. En çok 2 avuç; sol/sağ en yakın iskelet bileğine göre, bilek görünmüyorsa
   gövde ortasına göre (kamera aynalı değil: kişinin solu görüntünün sağında).
3. **İskelet yedeği**: ikisi de yoksa ve o kolun dirseği görünüyorsa (güven >= 0,3) eski yolun kutusu. Dirseksiz
   yedekler (omuz -> bilek) kullanılmaz, çünkü sorun tam olarak onlardı.

Aynı el iki tarafa birden atanmaz. Kartta varsayılan budur; `--takipsiz` yalnız avuç bulucuyu, `--el-bulucu iskelet`
eski yolu kullanır (`kart_tani.py`, `canli_tani.py`, `canli.py`, `test_et.py`).

## Ölçümler (AUTSL test, eğitimde olmayan 6 işaretçi; PC, float)

"El bulma": iskeletin bileği görünen (güven >= 0,2) el-karelerde el modelinin eli bulduğu oran ("el var" >= 0,5).
Bölgeler: *yüze yakın* (bilek burna 0,9 omuz genişliğinden yakın ya da omuz çizgisinin üstünde), *yüz önü* (bilek
burna 0,5 omuzdan yakın: el yüzü örtüyor), *baş üstü* (bilek burun hizasının üstünde). Bulunan elin doğru el olma oranı
(el noktalarının bileği iskeletin bileğine yarım omuzdan yakın) bütün yöntemlerde 0,96-1,00.

Kartın koşulu taklit edildi: görüntünün yalnız üstteki %62'si (omuzlar görüntünün alt %20'sinde, kartla aynı) ve
dirsek güvenleri sıfır. Yalnız kırpmak yetmiyor: iskelet modeli dirsekleri gri dolgu alanında uydurmaya devam
ediyor (güven ortalaması 0,41; kartta 0,01-0,14).

102 klip (`el_bulucu_olc.py ... --sinir 102`):

| Koşul | Yöntem | tümü | yüze yakın | yüz önü | baş üstü |
|---|---|:---:|:---:|:---:|:---:|
| Kart gibi (kırpık, dirseksiz) | iskelet (eski) | 0,282 | 0,410 | 0,531 | 0,409 |
| | avuç | 0,489 | 0,516 | 0,551 | 0,273 |
| | **takip + avuç (+ iskelet yedeği)** | **0,521** | **0,596** | **0,673** | **0,591** |
| Kırpık, dirsek uyduruluyor | iskelet (eski) | 0,521 | 0,631 | 0,612 | 0,409 |
| | **takip + avuç + iskelet yedeği** | **0,605** | **0,739** | **0,918** | **0,591** |
| Tam kare (AUTSL) | iskelet (eski) | 0,769 | 0,694 | 0,550 | 0,500 |
| | **takip + avuç + iskelet yedeği** | **0,811** | **0,816** | **0,700** | **0,500** |

Seçilen birleşim üç koşulun hepsinde en iyi ya da en iyiye yakın. Kart gibi koşulda iskelet yedeği hiç devreye
girmez ve sonuç takip + avuç'a iner. Takipsiz avuç bulucu yüze yakın ellerde zayıf: avuç yüzün önündeyken
kaçırılıyor, takip bunu kapatıyor.

Denenip bırakılan: avuç modelini daha büyük girişle çalıştırmak (256, 320, 384). Eller büyüyünce bulma oranı arttı
sanılıyordu, ölçümde düştü (yüze yakın: 192'de 0,77, 384'te 0,53).

## Yeniden üretme

```
python3 v2_veri_bagla.py ../isaret_dili_v2 autsl          # v2'nin şifresi açılmış klipleri (hastane hariç)
python avuc_hazirla.py --indir && python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite \
    --output onnx/ti/palm_detection_full.onnx --opset 13 && python avuc_hazirla.py
python el_bulucu_olc.py <test videoları: kelime/video> --kirp 0.62 --dirseksiz --sinir 102 --surec 10
```
