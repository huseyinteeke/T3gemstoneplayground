# İskeletten bağımsız el bulucu (avuç bulucu)

Sorun ([SORUNLAR.md](SORUNLAR.md)): kartın kamerası yakın ve alçakken dirsekler kadraj dışında kalıyor. Eski yol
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
- Derleme: `python3 derleme/derle.py artifacts_16 8 avuc` (TIDL 11_00_06_00, ağ başlığı `29 04 25 20`). Gövde 8 bit, ön kısım
  ve çıkış evrişimleri 16 bit. TI'ın başarım simülatörüne göre C7x'te **4,7 ms/kare** (bütçe 10-15 ms).
  Kalibrasyon: `python derleme/kalibrasyon_hazirla.py autsl --avuc` (24 kare, yarısı kırpılmış kadraj).
- Kırpmanın biçimi `ortak.el_kutulari` ile aynıdır: `[sol, sağ]`, her biri `(cx, cy, kenar, açı)` ya da `None`.

### Kırpmanın seçimi (her el için sırayla)

1. **Takip**: önceki karede el bulunduysa (el modeli "el var" >= 0,5), kırpma o karenin el noktalarından kurulur
   (MediaPipe'ın yolu: ölçek 2,0, parmaklar yönünde 0,1 kaydırma).
2. **Avuç bulucu**: el kaybolduysa avuç tespitinden (ölçek 2,6, kayma 0,5; dönüş bilekten orta parmak tabanına).
   Kişi kutusunun dışındaki avuçlar atılır. En çok 2 avuç; sol/sağ en yakın iskelet bileğine göre, bilek görünmüyorsa
   gövde ortasına göre (kamera aynalı değil: kişinin solu görüntünün sağında).
3. **İskelet yedeği**: ikisi de yoksa ve o kolun dirseği görünüyorsa (güven >= 0,3) eski yolun kutusu. Dirseksiz
   yedekler (omuz -> bilek) kullanılmaz, çünkü sorun tam olarak onlardı.

Aynı el iki tarafa birden atanmaz. Zaman modeli bu yolla eğitildi; kartta takıldığı için (aşağıda) kart betiklerinde
varsayılan şimdilik `--el-bulucu iskelet`. `--el-bulucu avuc` bu yolu seçer, `--takipsiz` yalnız avuç bulucuyu, `--el-bulucu iskelet`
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

## Zaman modelinin yeniden eğitimi (10 Aralık 2026)

El özellikleri kırpma kenarına bölündüğü için yeni kırpmayla özellikler yeniden çıkarıldı (3658 klip, üç tür: q90,
avuc, avuct) ve zaman modeli yeniden eğitildi. Önceki v3 modeli yeni kırpmanın özellikleriyle 0,882 -> 0,781'e
düşüyordu: yeniden eğitim şart.

| Model (AUTSL test: 306 kelime + 120 işaret olmayan) | 19 kelime | İşaret olmayana "işaret yok" | Genel |
|---|:---:|:---:|:---:|
| **S5: takip + avuç + iskelet yedeği (son model)** | **0,925** | **0,792** | **0,887** |
| S4: aynı veri, eski kırpma | 0,954 | 0,692 | 0,880 |
| Önceki v3 modeli | 0,882 | 0,775 | 0,852 |

Gruplu çapraz doğrulama (37 işaretçi, 5 kat, 2 tohum, 60 dönem): S4 0,851; S5 0,855; S5a (yalnız avuç) 0,853;
"el var" eşiği 0,4: 0,850; 0,3: 0,849. Farklar tohumlar arası farktan (~1,3 puan) küçük: AUTSL doğruluğu düşmedi,
eşik 0,5'te kaldı. Zaman modeli derlemesi: 30/31 düğüm C7x'te (son Gemm bilerek A53'te), kart taklidinde 50/50 aynı karar.

## Açık iş: avuç bulucu kartta takılıyor (11 Aralık 2026)

Avuç bulucu 1 alt grafikte, 144/144 düğüm C7x'te derlendi (8 bit, ön kısım ve çıkışlar 16 bit; başlık 29 04 25 20).
TIDL derlerken her PReLU için "bias cannot be found ... Random bias" uyarısı veriyor; PC'deki TIDL taklidi bu modelde
kare başına dakikalar sürdüğü için etkisi ölçülemedi.

Kartta denendi: `--el-bulucu avuc` ile **ilk karede C7x çağrısı geri dönmüyor** (0 FPS). Bu yüzden kart betiklerinde
varsayılan iskelet yolu. Yapılacak: PReLU'yu Relu + Mul (eğim) + Add ile yeniden yazıp derlemek
(`derleme/avuc_hazirla.py`, `mediapipe()`) ya da avucu 16 bit derlemek; sonra kartta
`sudo python3 kart/kart_tani.py <videolar> --el-bulucu avuc` ile el bulma oranı ve `kare_basina_avuc_ms`,
`--el-bulucu iskelet` ile karşılaştırma. Taklit betikleri PC'de, git dışında (~/isaret_v3_calisma/betikler/).

## Yeniden üretme

```
python3 egitim/v2_veri_bagla.py ../isaret_dili_v2 autsl          # v2'nin şifresi açılmış klipleri (hastane hariç)
python derleme/avuc_hazirla.py --indir && python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite \
    --output onnx/ti/palm_detection_full.onnx --opset 13 && python derleme/avuc_hazirla.py
python deneyler/el_bulucu_olc.py <test videoları: kelime/video> --kirp 0.62 --dirseksiz --sinir 102 --surec 10
```
