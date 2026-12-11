# Karşılaşılan sorunlar ve çözümleri

Kartta (T3 Gemstone O1, Edge AI 11.0) ve derlemede yaşananlar. Her madde: belirti, neden, çözüm ya da durum.

## Açık sorunlar

### 8 bit avuç bulucu kartta takılıyor
- **Belirti:** `--el-bulucu avuc` ile ilk karede C7x çağrısı geri dönmüyor; işlenen FPS 0,0.
- **Neden (tahmin):** avuç modeli (MediaPipe palm detection) PReLU katmanları içeriyor; TIDL derlerken her PReLU için
  "bias cannot be found ... Random bias" uyarısı veriyor. PC'deki TIDL taklidi bu modelde çok yavaş olduğu için
  derlemeden sonra doğrulanamamıştı.
- **Durum:** kart betiklerinde varsayılan iskelet yolu. Yapılacak (WSL): PReLU'yu Relu + Mul + Add ile yeniden yazıp
  derlemek ya da avucu 16 bit derlemek (`derleme/avuc_hazirla.py`, `derleme/derle.py artifacts_16 8 avuc`).
  Ayrıntı: [EL_BULUCU.md](EL_BULUCU.md).
- **Yan etki:** zaman modeli (S6b) avuç + takip yolunun el özellikleriyle eğitildi; iskelet yolunda doğruluk biraz
  düşebilir. Avuç bulucu düzelmezse zaman modeli iskelet yolunun özellikleriyle yeniden eğitilmeli.

### Eller yüze yakınken ya da dirsekler kadraj dışındayken el kayboluyor (iskelet yolu)
- **Neden:** iskelet yolu el kutusunu dirsek → bilek yönünden kurar. Kamera yakın ve alçakken dirsekler kadraj
  dışında kalıyor (dirsek güveni 0,01–0,14); omuz → bilek yedeğinde iki nokta çok yakın, kutu avucun altına düşüyor.
  8 bit nicemleme ya da iskelet modeli sorun değil (float ile kart arasında omuzlarda 5–6 piksel fark).
- **Çözüm:** iskeletten bağımsız avuç bulucu + takip yazıldı (yukarıdaki sorun yüzünden kartta henüz kullanılamıyor).
  O zamana kadar: kamerayı biraz uzaklaştır, dirsekler kadrajda kalsın.

### Teslim test seti yok
- Yarışma `test-seti/`'ne eğitimde kullanılmamış ve kişiyi tanımlayabilecek bilgi içermeyen veri istiyor
  (şartname md. 5 ve 8). AUTSL videoları lisans gereği dağıtılamaz ve yüz içerir. Forumdan görüş isteniyor; yedek yol kendi
  kayıtlarımız (yüzler bulanıklaştırılmış). `egitim/test_listesi.csv`: AUTSL ayrılmış testinin 426 klibi
  (iç ölçüm için; videolar repoda yok).

## Kamera (IMX500)

### Görüntü çok karanlık
- **Belirti:** parlak odada bile görüntü karanlık (Y ~20), kazanç tavanda görünüyor.
- **Neden:** IMX500 için TI DCC'si yok; IMX219'unki kullanılıyor. 2A kazanç kodunu IMX219'un formülüyle yazıyor
  (256/(256−kod), en çok 232); IMX500'de aynı kod 1024/(1024−kod). 2A her karede kod 224 yazıyordu: IMX219'da ~8×,
  IMX500'de yalnız 1,28× kazanç, yani ~6 kat karanlık.
- **Çözüm:** önce kod çevirici denendi (IMX500 kodu = 4 × IMX219 kodu): parlaklık düzeldi ama görüntü titredi
  (2A ile çevirici kodu sırayla eziyor: parlaklık 18, 125, 126, 119, 17, ...). Son çözüm: 2A'nın sensöre yazması
  kapalı (`sink_0::device` verilmiyor), pozlama ve kazanç `kamera.py`'deki yazılım döngüsünde. Eski yol: `--oto-poz 2a`.

### Kısa pozlamada doğruluk düşüyor
- **Belirti:** canlıda model çoğu işarete "ev" diyordu.
- **Neden:** pozlama 10 ms ile sınırlıydı; loş odada kazanç tavanda olmasına rağmen parlaklık Y 59–79'da kalıyordu
  (gürültülü, karanlık).
- **Çözüm:** `--poz-ust` varsayılanı 2615 satır (≈33 ms, en çok): Y ≈ 110, kelimeler yeniden tanındı. Bedeli hızlı
  harekette bulanıklık; aydınlık ortamda `--poz-ust 800`.

### Renkler yanlış (mavi kanal sıfır)
- **Neden:** IMX219'un renk matrisi (CCM) IMX500'ün ham verisinde mavi kanalı kesiyordu (karelerin %54'ünde mavi = 0).
- **Çözüm:** `kamera.py` CCM'leri birim matrisle değiştirilmiş bir DCC kopyası üretir (`dcc/`); beyaz dengesi yazılımda.
  MSC çıkışı NV21 sırasıyla okunur (`--uv-duz` ile kapatılır).

### Yeniden başlattıktan sonra görüntü siyah
- **Belirti:** Y = 0, pozlama en üstte.
- **Çözüm:** sıcak yeniden başlatma yetmedi; kartı **fişten çekip** açmak (soğuk başlatma) düzeltti. Kamera modülü
  muhtemelen ancak güç gidince tamamen sıfırlanıyor.

### Doğruluğu RGB yolu daha iyi
- `--renk uv` (NV12 doğrudan modele, beyaz dengesi U/V kaydırması) A53'te kare başına ~9 ms kazandırıyor ama
  canlı denemede `--renk rgb` daha çok kelime yakaladı (model RGB'de beyaz dengesi yapılmış görüntülerle eğitildi).
  Varsayılan `rgb`.

## C7x ve TIDL

### C7x kilitlendi (modeller yüklenmiyor ya da 0 FPS)
- **Belirti:** "Unable to create TX channels" (rpmsg), `TIVX_CMD_NODE_CREATE failed`, ilk karede takılma.
- **Neden:** TIDL süreci `kill -9` ya da `os._exit` ile oturumlar kapatılmadan öldürüldü.
- **Çözüm:** kartı fişten çekip açmak (sıcak yeniden başlatma bazen yetmiyor). Önlem: her zaman Ctrl+C; betikler
  TIDL oturumlarını kapatıp çıkar. TIDL süreçlerinde `kill -9` kullanma.

### Derlenmiş model kartta açılmıyor
- **Neden:** kartın C7x yazılımı yalnız TIDL 11_00_06_00 çıktısını açıyor; 11_00_08_00 ile derlenmiş dosya yüklenmez.
- **Kontrol:** `xxd -l 4 artifacts_16/<model>/subgraph_0_tidl_net.bin` → `2904 2520`.

### TIDL'de yanlış sonuç veren işlemler (el kırpması)
- GridSample, değişkenle çarpma/toplama, işaretli UV değerleri, iki değişken girişli çıkarma TIDL'de yanlış sonuç
  veriyor ya da grafiği bölüyor. Kural: değişken girişler yalnız matris çarpımına girsin, seçimler sabit 0/1
  matrislerle yapılsın. Ayrıntı: [kirpma_deneyi.md](kirpma_deneyi.md).

### Zaman modelinin son katmanı A53'te
- TIDL'in 16 bitlik iç çarpımı büyük logit'leri kırpıyordu; son Gemm bilerek CPU'da (42/43 düğüm C7x'te).

### El modeli tamamen 8 bit kullanılamıyor
- Tamamen 8 bit: nokta hatası 7,4 px ve "el var" çıktısı çalışmıyor. Tamamen 16 bit: el başına 48 ms. Seçilen karışık
  hassasiyet (kırpma ve çıkış 16 bit, gövde 8 bit): 18,4 ms, aynı doğruluk ([OKUBENI](../artifacts_deneme/OKUBENI.md)).

## Hız

### El adımı uzun sürüyordu
- **Belirti:** canlıda kare 72–80 ms (13,4 FPS); `hiz_olc.py`'deki iskelet + iki el 52 ms'ye göre ~25 ms fazla.
- **Neden (`--profil`):** her elin A53 hazırlığı (~8 ms) C7x boşta beklerken yapılıyordu; zaman modeli + karar her
  karede 8,5 ms.
- **Çözüm:** ikinci elin girişi birinci el C7x'te çalışırken hazırlanıyor (her ele ayrı kırpma tamponu: tek tampon
  örtüşmede iki elin girişini karıştırıyordu); karar iki karede bir. Kare 56–70 ms, 14,0–14,8 FPS. Çıktılar eski
  sürümle birebir aynı (A53'te sınandı).

### A53'ün kamera işi
- NV12 → RGB dönüşümü ve beyaz dengesi kare başına ~9 ms. `--renk uv` bunu ~1,3 ms'ye indirir (doğruluk biraz düşük).
- Tarayıcı yayını yalnız izleyici varken çizilir.

## Diğer

### "Address already in use" (port 8000)
- Önceki `canli_tani.py` hâlâ çalışıyor. Ctrl+C ile kapat (`ps aux | grep canli_tani`).

### Kare hızını artırmak doğruluğu artırmıyor
- 7,5 ve 15 FPS ile ölçüldü: anlamlı fark yok. Kare hızı tepki süresini ve el takibini etkiler, doğruluğu değil.
