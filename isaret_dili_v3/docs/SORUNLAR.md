# Karşılaşılan sorunlar ve çözümleri

Kartta (T3 Gemstone O1, Edge AI 11.0) ve derlemede yaşananlar. Her madde: belirti, neden, çözüm ya da durum.

## Açık sorunlar

### Avuç bulucu kartta takılıyordu ve yanlış sonuç veriyordu: çözüldü (`avuc_d`), canlıda yalnız kayıpta çalışıyor
- **1. belirti (eski `avuc`):** `--el-bulucu avuc` ile ilk karede C7x çağrısı geri dönmüyor; işlenen FPS 0,0.
  **Nedeni:** TI'ın bilinen hataları (kart 11_00_06_00'a kilitli): asimetrik dolgulu evrişimler yalnız kartta takılıyor
  (TIDL-8902, TIDL-4271; avuç modelinde 5 tane) ve PReLU eğimi yanlış okunuyor (TIDL-2990; 31 tane).
  **Çözüm (WSL):** `avuc_hazirla.py --yeniden-yaz` ile `onnx/avuc_c.onnx`: 5×5 çekirdekler başlarına iki sıfır
  satır/sütun eklenip 7×7, simetrik dolgu 3; PReLU = `Add(Mul(Relu(x), 1−a), Mul(x, a))`. Float'ta özgün modelle aynı.
- **2. belirti (11 Aralık):** `avuc_c`/`avuc_c16` takılmıyor ama kartta yanlış çıktı veriyor: 183 avuçtan 21 (16 bit) ve
  3 (8 bit) buluyor, PC taklidi 30/31 buluyordu.
- **Nedeni (kesit deneyiyle bulundu):** model 8 kesite bölünüp kartta float ile karşılaştırıldı
  (`deneyler/ara_karsilastir.py`, `onnx/avuc_kes/`): bozulma daha **ilk kesitte** başlıyordu. Giriş hazırlığındaki
  640→192 küçültme `A·Y·Aᵀ` MatMul'üyle (K=640) yapılıyordu; bu MatMul taklitte doğru (fark 0,0002) ama kartta yanlış
  (göreli fark 0,70–0,94, korelasyon 0,79–0,82). İskelet modelindeki YUV→RGB kısmı kartta doğru.
- **Çözüm:** küçültme modelden çıkarıldı, A53'te `cv2.resize(INTER_AREA)` ile yapılıyor
  (`el_bulucu.avuc_girisi_192`, ~0,3 ms); yeni model `onnx/avuc_d.onnx` (giriş y [1,1,192,192], uv [1,96,96,2];
  `avuc_hazirla.py --dis-kucultme`). Kartta `avuc_d` kesitlerinin hepsi float ile aynı (korelasyon ≥ 0,998).
- **Kartta sonuç (`deneyler/avuc_kart_dene.py`, 5 AUTSL klibi × 20 kare, float'ın 185 avucuna göre):**

  | Derleme | Kartın bulduğu | Ort. IoU | Süre (C7x_2) |
  |---|---|---|---|
  | `artifacts_16/avuc_d` (16 bit) | **183/185** | 0,96 | 48 ms |
  | `artifacts/avuc_d` (8 bit) | 120/185 | 0,49 | 20 ms |

  8 bit kullanılamıyor (avuçların üçte biri kaçıyor, IoU düşük). 16 bit PC taklidiyle aynı doğrulukta ama iskeletle aynı
  çekirdekte art arda çalışınca bir kare 43 + 48 = ~92 ms (avuçlu kare ~114 ms), her karede çalışırsa ~10 FPS.
- **Yeni mod `--el-bulucu iskelet_takip_avuc`:** önce takip, takibi kaybolmuş bir elin bileği iskelette görünüyorsa
  (`el_bulucu.avuc_gerekli`) o karede avuç bulucu çalışır, sıra takip → avuç → iskelet kutusu. Avuç bulucu avuç
  bulamazsa sonraki 5 kare çalışmaz (`tanima.AVUC_BEKLE`): ilk canlı denemede bu olmadan %62 karede çalışıp FPS'i 10'a
  indiriyordu (bilek görünüyor ama el yok). Sonuç, 5 AUTSL klibi (kart, C7x): `iskelet_takip` 4/5, ~18,5 FPS;
  `iskelet_takip_avuc` 5/5, ~14,3 FPS (el başına bulma %86,3 → %88,7). **Canlı kamera, 15 dakika, 12 954 kare:**
  median 14,4 FPS, avuç bulucu karelerin %6'sında, takılma yok. Varsayılan hâlâ `iskelet_takip` (canlı doğruluk
  henüz ölçülmedi; 5 klip küçük örnek).
- **Takılma (bir kez):** `iskelet_takip_avuc` ilk denemesinde 2+ dakika takıldı (Ctrl+C işe yaramadı, güç kesildi);
  sonra 3 ayrı denemede ve 15 dakikalık canlı oturumda tekrarlanmadı. Şüphe: `import cv2`'nin avuç çağrısında iş
  parçacığı içinde ilk kez yapılması (3,5 s duraklama gösterdi; artık `el_bulucu.py`'nin başında). Kanıtlanmadı.
- **Kartta katman izi kullanma:** `debug_level 3` C7x_2'yi kilitledi (bkz. "C7x kilitlendi").
- **Eğitim ile kartın yolu:** zaman modeli (S6b) avuç + takip yolunun el özellikleriyle eğitildi. Kart kadrajında
  ölçüldü (WSL, PC, float; `deneyler/el_ust_sinir/RAPOR.md`): avuç + takip 0,953, yalnız iskelet 0,904, iskelet +
  takip 0,939. Takip, avuç bulucu olmadan kaybın ~%70'ini geri getiriyor.

### Canlıda TAMAM tanınmadı (11 Aralık)
Kendi kameramızla 19 kelime sırayla yapıldı (`iskelet_takip_avuc`, `--video-kaydet`): 18'i tanındı (olasılık 0,60–0,71,
eşik 0,6: pay dar), **TAMAM kaçtı**. Kayıtta eller %96–100 karede bulunmuş; model `isaret_yok`/`doktor`/`nasil` demiş,
`tamam` en çok 0,525. Yani el bulma değil tanıma sorunu; yapış AUTSL'dekinden farklı olabilir. TESEKKUR ile YARDIM
arasında bir geçiş yanlış pozitifi (NASIL 0,62). Kayıt: `canli_kayit/20261211_205806/` (yerelde, git'e girmez).
**Sıradaki:** TAMAM'ı 10 kez tekrarlamak; farklı kişi/ortam/kamerayla çizimsiz video toplamak (yalnız 18 yaş üstü ve
onaylı, `kelime__K1_ortam1.mp4`, kelime başına 3 tekrar); sonra WSL yeniden eğitim.

### Eller yüze yakınken ya da dirsekler kadraj dışındayken el kayboluyor (iskelet yolu)
- **Neden:** iskelet yolu el kutusunu dirsek → bilek yönünden kurar. Kamera yakın ve alçakken dirsekler kadraj
  dışında kalıyor (dirsek güveni 0,01–0,14); omuz → bilek yedeğinde iki nokta çok yakın, kutu avucun altına düşüyor.
  8 bit nicemleme ya da iskelet modeli sorun değil (float ile kart arasında omuzlarda 5–6 piksel fark).
- **Çözüm:** kartta iskelet + takip (`--el-bulucu iskelet_takip`, varsayılan): önceki karenin el noktalarından kutu. Avuç bulucu + takip yazıldı, yukarıdaki sorun yüzünden kartta henüz kullanılamıyor.
  O zamana kadar: kamerayı biraz uzaklaştır, dirsekler kadrajda kalsın.
- **Güncel (11 Aralık):** avuç bulucu artık kartta çalışıyor (`avuc_d`); kayıpta devreye giren yol
  `--el-bulucu iskelet_takip_avuc` (yukarıdaki madde).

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

### Uzun kamera oturumundan sonra "Create state function failed"
15 dakikalık canlı oturum (iskelet + avuç + el) sorunsuz bitti; ardından aynı kodla ve kamerasız denemeler de
`avuc_d` oturumunu açarken `Create state function failed. Return value:-1` verdi (bir saat önce çalışan test dahil).
C7x_2'nin durumu bozulmuş; **tüm kabloları çıkarıp (güç ve PC'ye USB) ~30 s bekleyince düzeldi**. Uzun oturumlardan sonra
bir sonraki çalıştırma bu hatayı verirse ilk iş güç kesmek.

### Derlenmiş model kartta açılmıyor
- **Neden:** kartın C7x yazılımı yalnız TIDL 11_00_06_00 çıktısını açıyor; 11_00_08_00 ile derlenmiş dosya yüklenmez.
- **Kontrol:** `xxd -l 4 artifacts_16/<model>/subgraph_0_tidl_net.bin` → `2904 2520`.

### TIDL'de yanlış sonuç veren işlemler (el kırpması)
- GridSample, değişkenle çarpma/toplama, işaretli UV değerleri, iki değişken girişli çıkarma TIDL'de yanlış sonuç
  veriyor ya da grafiği bölüyor. Kural: değişken girişler yalnız matris çarpımına girsin, seçimler sabit 0/1
  matrislerle yapılsın. Ayrıntı: [kirpma_deneyi.md](kirpma_deneyi.md).

### PC taklidi kartın doğruluğunu garanti etmiyor; hatalı katman kesitlerle bulunur (11 Aralık)
Avuç bulucu sürecinden öğrenilenler (ayrıntı yukarıda ve [EL_BULUCU.md](EL_BULUCU.md)):
- **Taklit doğru, kart yanlış olabilir.** `avuc_c16` PC taklidinde 31 avucun 30'unu buluyordu, kartta 183'ün 21'ini.
  Yeni bir model kartta mutlaka float ile karşılaştırılmalı (`deneyler/avuc_kart_dene.py`); taklit yalnız ön eleme.
- **Kesit yöntemi:** kartta katman izi kullanılamadığı için model ara noktalarda kesilir (`derleme/avuc_kes.py`,
  `onnx.utils.extract_model`, girişler aynı), her kesit 16 bit derlenir (nicemleme gürültüsü küçük kalsın),
  önce PC'de (`derleme/kesit_emule.py`, korelasyon > 0,99 beklenir) sonra kartta (`deneyler/ara_karsilastir.py`)
  float ile karşılaştırılır. İlk bozulan kesit hatalı katmanı gösterir. Kesitlerin adları sıra numarasıyla başlar.
- **Büyük K'lı MatMul küçültmesi kartta yanlış:** avuç girişindeki `A·Y·Aᵀ` (K=640, satır başına ~3,3 kesirli ağırlık)
  taklitte doğru (göreli fark 0,0002), kartta yanlış (0,70–0,94). Aynı türden çarpım el kırpmasında
  (`ElKirpma`, satır başına çoğunlukla 0/1'e yakın ağırlıklar) kartta doğru çalışıyor; fark henüz açıklanmadı.
  Kural: sabit ölçekli küçültmeyi modele koyma, A53'te yap (`cv2.resize(INTER_AREA)`, ~0,3 ms).
- **Asimetrik dolgu (TIDL-8902/4271) eşdeğer yazımı:** 5×5 adım 2, pads [1,1,2,2] → 7×7 (başa 2 sıfır satır/sütun),
  simetrik dolgu 3. Adım 2'de "simetrik dolgu + dilimleme" ızgarayı bir piksel kaydırır, eşdeğer değildir.
  Bu yazımla özgün `avuc`'un PC taklidindeki aşırı yavaşlık da kalktı (özgün model 30 dakikada tek kareyi bitiremedi,
  yeniden yazılmışı kare başına < 0,5 s).
- **PReLU (TIDL-2990) eşdeğer yazımı:** `Add(Mul(Relu(x), 1−a), Mul(x, a))`, a sabit [1,C,1,1]; "Random bias"
  uyarısı kalktı. Sub kullanılmadı (iki değişken girişli Sub desteklenmiyor).
- **Avuç bulucu 8 bitte kullanılamaz:** taklitte de kartta da avuçların üçte biri kaçıyor (taklit 17/30, kart 120/185).
  16 bit gerekli.
- **`.gitignore` ve iç içe derleme klasörleri:** `artifacts_16/*/tempDir/` yalnız bir seviyeyi kapsıyordu;
  `artifacts_16/avuc_kes/<ad>/tempDir` (kesit başına ~80 MB) bir kez depoya girdi, sonraki commit'te çıkarıldı.
  Kural artık `artifacts*/**/tempDir/`. Commit'ten önce `git diff --cached --name-only | grep -c tempDir` → 0.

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

Güncel (17 Aralık 2026): kesit deneyinin betikleri (`avuc_kes.py`, `kesit_emule.py`, `ara_karsilastir.py`) ve modelleri
depodan kaldırıldı. Aynı sorun yeniden çıkarsa: `git checkout arsiv/deneme-dosyalari -- isaret_dili_v3/<yol>`.
Tamamen 16 bit el derlemesi (`artifacts_deneme/el_16bit`) de kaldırıldı: el başına 48 ms, karışık hassasiyet 18 ms ve
doğruluk aynı.
