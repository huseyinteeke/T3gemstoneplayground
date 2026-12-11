# Karşılaşılan sorunlar ve çözümleri

Kartta (T3 Gemstone O1, Edge AI 11.0) ve derlemede yaşananlar. Her madde: belirti, neden, çözüm ya da durum.

## Açık sorunlar

### Avuç bulucu kartta takılıyordu; düzeltilmiş sürümü çalışıyor ama yanlış sonuç veriyor
- **Belirti (eski `avuc`):** `--el-bulucu avuc` ile ilk karede C7x çağrısı geri dönmüyor; işlenen FPS 0,0.
- **Nedeni:** TI'ın bilinen hataları; kart 11_00_06_00'a kilitli olduğu için sürüm yükseltilemiyor:
  - Asimetrik dolgulu evrişimler **yalnız kartta** takılıyor (TIDL-8902, 11_02_20'de düzeltildi; TIDL-4271). Avuç
    modelinde 5 tane var: hepsi 5×5, adım 2, dolgu [1,1,2,2] (ilk evrişim ve depthwise_conv2d_4/9/14/19). Ayrı Pad
    düğümü yok (kanal dolguları `avuc_hazirla.py`'de 1×1 evrişime çevrilmişti).
  - PReLU eğimi yanlış okunuyor (TIDL-2990, 11_01_05'te düzeldi; "Random bias ... Results are all random!"). 31 PReLU var.
- **Yapılan (WSL, 11 Aralık):** `avuc_hazirla.py --yeniden-yaz` ile `onnx/avuc_c.onnx`: 5×5 çekirdeklerin başına iki
  sıfır satır/sütun eklenip 7×7 yapıldı, dolgu simetrik 3 (pencere ve çıkış aynı); PReLU =
  `Add(Mul(Relu(x), 1−a), Mul(x, a))` (Sub yok). Float'ta özgün modelle aynı (ham fark ≤ 1,2·10⁻⁴, avuçlar birebir).
  Derlemeler: `avuc_c` (8 bit), `avuc_c16` (16 bit), `avuc_a` (özgün model, PRelu'lar CPU'da; yalnız teşhis).
- **Kartta sonuç** (`deneyler/avuc_kart_dene.py`, 5 AUTSL test klibi × 20 kare):

  | Derleme | Açılış | Süre (C7x_2) | Float'ın 183 avucundan kartın bulduğu | IoU > 0,5 |
  |---|---|---|---|---|
  | `avuc_c16` | çalışıyor, takılmıyor | 54 ms | 21 | 3 |
  | `avuc_c` | çalışıyor, takılmıyor | 27 ms | 3 | 1 |
  | `avuc_a` | açılmıyor (`TIVX_CMD_NODE_CREATE failed`) | – | – | – |

  Takılma çözüldü; 1 alt grafik, 237/237 düğüm C7x'te. Ama çıktı float'tan çok farklı (skoru > 0,1 çapalarda logit
  farkı 5–10), oysa WSL'nin PC taklidinde `avuc_c16` 31 avucun 30'unu buluyor: **kart, taklitten farklı hesaplıyor**
  (kartın optimize çekirdeklerindeki bir hata; şüpheli 7×7 adım-2 depthwise). Hız da beklenenden kötü (taklitçi ~4,7
  ms demişti): iskeletle aynı çekirdekte her karede çalışırsa ~14 FPS. Bu yüzden düzelse de yalnız "el kaybolunca ve
  bilek kadrajdayken" çalıştırılacak.
- **Sıradaki (WSL + kart):** `avuc_c.onnx` ara noktalarda kesilip (ön işleme, ilk evrişim, her dw, son özellik)
  16 bit derlenecek (`onnx/avuc_kes/`, `artifacts_16/avuc_kes/`); kartta `deneyler/ara_karsilastir.py` her kesiti
  float ile karşılaştırır, ilk bozulan kesit hatalı katmanı gösterir. O katman başka biçimde yazılacak (ayrı simetrik
  dolgu + 5×5 + dilimleme ya da adım-1 evrişim + seyrekleştirme).
- **Kartta katman izi kullanma:** `debug_level 3` C7x_2'yi kilitledi (bkz. "C7x kilitlendi").
- **Etkisi:** zaman modeli (S6b) avuç + takip yolunun el özellikleriyle eğitildi; kart iskelet yolunda çalışıyor.
  AUTSL testinde (tam kadraj, PC, float) **0,953 → 0,927**. Kart kadrajıyla kesilmiş kliplerde iskelet yolu henüz
  ölçülmedi; orada fark daha büyük olabilir (kart koşulunda el bulma: avuç + takip 0,521, iskelet 0,282).
  **Kart kadrajında ölçüldü (WSL, PC, float; `deneyler/el_ust_sinir/RAPOR.md`):** avuç + takip 0,953, yalnız iskelet
  0,904, **iskelet + takip 0,939**. Takip, avuç bulucu olmadan kaybın ~%70'ini geri getiriyor (el bulma oranı aynı;
  kutu elin üstüne oturuyor) ve C7x'e iş eklemiyor: kartta varsayılan `--el-bulucu iskelet_takip`.
  Avuç bulucu düzelmezse zaman modeli kartın yoluyla (iskelet ya da iskelet + takip) yeniden eğitilmeli. WSL'nin
  6 tohumlu deneyinde (kesilmiş klipler olmadan) iskelet yoluyla eğitilip iskelet yoluyla sınanan model F1 0,942,
  avuç yoluyla eğitilip sınanan 0,926 verdi: eğitim ile kartın yolu aynı olduğu sürece iskelet yolu da yeterli
  olabilir.

### Eller yüze yakınken ya da dirsekler kadraj dışındayken el kayboluyor (iskelet yolu)
- **Neden:** iskelet yolu el kutusunu dirsek → bilek yönünden kurar. Kamera yakın ve alçakken dirsekler kadraj
  dışında kalıyor (dirsek güveni 0,01–0,14); omuz → bilek yedeğinde iki nokta çok yakın, kutu avucun altına düşüyor.
  8 bit nicemleme ya da iskelet modeli sorun değil (float ile kart arasında omuzlarda 5–6 piksel fark).
- **Çözüm:** kartta iskelet + takip (`--el-bulucu iskelet_takip`, varsayılan): önceki karenin el noktalarından kutu. Avuç bulucu + takip yazıldı, yukarıdaki sorun yüzünden kartta henüz kullanılamıyor.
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
- **Neden (11 Aralık):** TIDL `debug_level 3` (katman izi) kartta ilk çağrıda C7x_2'yi kilitledi.
- **Çözüm:** kartı kapatıp **bütün kablolarını** (güç ve bilgisayara giden USB) çıkarmak, ~30 s beklemek. Sıcak
  yeniden başlatma, hatta yalnız güç kablosunu çekip takmak (11 Aralık'ta iki kez) yetmedi: C7x_2 açılışta kanallarını
  hiç açmadı. Önlem: her zaman Ctrl+C; betikler TIDL oturumlarını kapatıp çıkar. TIDL süreçlerinde `kill -9` ve kartta
  `debug_level` > 0 kullanma.
- **Sağlıklı açılış kontrolü:** `dmesg | grep "creating channel"` her virtio (0, 1, 2) için `0xd`, `0x15` ve
  `ti.ipc4.ping-pong` göstermeli. C7x_2'ninki (virtio2) yoksa yukarıdaki çözüm.
- **Açılıştan hemen sonra:** ~1 dk dolmadan başlatılan TIDL süreci aynı hatayı verebilir; 2 dk bekle.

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
