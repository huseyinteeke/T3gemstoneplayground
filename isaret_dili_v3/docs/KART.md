# Kartta çalıştırma (T3 Gemstone O1)

Kart: TI AM67A (J722S): 4× Cortex-A53, 2× C7x/MMA (TIDL), VPAC (VISS ISP + MSC ölçekleyici). Referans ortam:
T3 Gemstone OS + `t3-gem-o1-edgeai` 11.0. Komutlar `isaret_dili_v3/` içinde; TIDL root ister (`sudo`).

## Kontroller

```bash
dpkg -s t3-gem-o1-edgeai | grep Version                      # 11.0
xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin           # 2904 2520  (TIDL 11_00_06_00)
xxd -l 4 artifacts_16/poz/subgraph_0_tidl_net.bin             # aynı
sudo pip3 install av==13.1.0                                  # bir kez
```

Kartın C7x yazılımı yalnız 11_00_06_00 çıktısını açar; 11_00_08_00 ile derlenmiş model yüklenmez.

## Üç çalıştırma biçimi

| Betik | Giriş | Ne için |
|---|---|---|
| `kart/canli_tani.py` | IMX500 kamerası (ya da `--kaynak video.mp4`) | Canlı tanıma ve demo; tarayıcıda izleme |
| `kart/kart_tani.py` | Video dosyası ya da `<klasör>/<kelime>/<video>` | Doğruluk, FPS, gecikme, `sonuc.json` (yarışma değerlendirmesi bunu kullanır) |
| `kart/canli.py` | Ağdan gelen görüntü (`pc/izle.py`) ya da USB kamera | Bilgisayar kamerasıyla canlı deneme |

## Canlı kamera: `kart/canli_tani.py`

```bash
sudo BIND=<kart-IP> python3 kart/canli_tani.py [seçenekler]
```

Tarayıcı: `http://<kart-IP>:8000`. Ekranda iskelet noktaları, el kutuları ve 21 el noktası, olasılık çubukları ve
tanınan kelime. Akış şifresizdir: yalnız güvenilen ağda kullan. Terminalde 3 saniyede bir: işlenen FPS, kamera
FPS'i, kare süresi (iskelet, el, elin A53 payı) ve kameranın pozlama/kazanç değerleri.

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--el-bulucu` | iskelet_takip | El kırpması önce önceki karenin el noktalarından (takip), el kaybolunca iskeletten; C7x'e iş eklemez. `iskelet`: yalnız iskelet. `iskelet_takip_avuc`: aynısı, ama takibi kaybolmuş elin bileği görünüyorsa avuç bulucu (`avuc_d`, 16 bit, ~48 ms) o karede çalışır (canlıda karelerin ~%6'sı; 14,4 FPS). `avuc`: avuç bulucu + takip (zaman modeli bununla eğitildi; kartta her karede çalışırsa ~10 FPS, [SORUNLAR.md](SORUNLAR.md)) |
| `--iskelet-her` | 2 | İskelet modeli kaç karede bir çalışır. 2 (seyrek iskelet): aradaki karede iskelet özelliği bir öncekinin aynısı, eller her karede gerçek; avuç bulucu iskeletsiz karede, boş C7x_2'de, ellerle aynı anda çalışır. Yeniden eğitim gerekmez. PC'de (S7, 25 AUTSL videosu) her videoda aynı sınıf; el bulunan kare %91,7 → %90,9. Kartta henüz ölçülmedi. 1: eski davranış |
| `--video-kaydet` | kapalı | Tanımaya giren kareleri (çizimsiz) `canli_kayit/<tarih_saat>/goruntu.avi`'ye (MJPEG, 15 FPS), her karenin tahminini `tahmin.csv`'ye yazar (ayrı iş parçacığı; veri yerelde kalır, yüz içerir, git'e girmez) |
| `--istatistiksiz` | kapalı | Sayfadaki TI istatistik panelini kapatır |
| `--poz-ust` | 2615 | Yazılım pozlamasının üst sınırı (satır; ~12,6 µs/satır, 2615 ≈ 33 ms). Aydınlık ortamda 800 (≈10 ms) daha keskin |
| `--renk` | rgb | `rgb`: RGB'de gri dünya beyaz dengesi (daha doğru). `uv`: ISP çıktısı doğrudan, U/V kaydırması (~0,7 FPS hızlı) |
| `--oto-poz` | yazilim | `2a`: TI'ın 2A'sı + kazanç çevirici (eski yol, titreyebilir) |
| `--karar-her` | 2 | Zaman modeli kaç karede bir çalışır (2: saniyede ~7 karar) |
| `--esik`, `--el-esik`, `--yok-kayma`, `--yumusat` | | Karar ayarları: yanlış kelime çoksa `--esik 0.7`; kelime kaçıyorsa `--yok-kayma 1` |
| `--senkron` | açık | Ekranda modelin işlediği kare gösterilir: noktalar elin tam üstünde, görüntü ~0,2 s gecikmeli ve ~15 FPS. `--no-senkron`: kameranın en son karesi (daha akıcı, noktalar hızlı harekette geride) |
| `--profil` | kapalı | Her raporda kare işleminin adım adım süreleri |
| `--dondur`, `--ayna` | | Görüntüyü döndür / aynala |
| `--kaynak video.mp4` | | Kamera yerine video (deneme). `--cpu` ile root'suz çalışır |
| `--kaydet K` | | DENEY: her K karede iskelet girişini `canli_kayit/`'a yazar (yüz içerir, repoya girmez) |

Kalan seçenekler: `python3 kart/canli_tani.py --help`.

## Kamera hattı (`kart/kamera.py`)

IMX500 MIPI CSI-2 ile bağlı, 2024×1520 RAW10, 30 FPS. GStreamer: `v4l2src` → `tiovxisp` (VISS) →
`tiovxmultiscaler` (MSC) → 512×384 NV12.

- **Renk ayarı (DCC):** TI IMX500 için hazır ayar vermiyor; IMX219'un DCC'si (`/opt/imaging/imx219/linear`) ödünç
  alınıyor. Onun renk matrisi mavi kanalı kesiyordu; `kamera.py` dört matrisi birim matrisle değiştiren bir kopya
  üretir (`dcc/`, çalışırken oluşur, repoya girmez).
- **Otomatik pozlama yazılımda:** IMX219 profilindeki 2A, kazanç kodunu IMX219'un formülüyle (256/(256−kod))
  hesaplıyor; IMX500'ün formülü 1024/(1024−kod). Aynı kod IMX500'de ~6 kat karanlık görüntü veriyor. Bu yüzden
  2A'nın sensöre yazması kapalı; `kamera.py` kendi pozlama döngüsünü çalıştırır (hedef parlaklık Y≈110,
  pozlama ≤ `--poz-ust`, sonra analog kazanç; saniyede 10 güncelleme; V4L2 denetimleriyle).
  IMX500'ün kendi çipinde Linux'tan kullanılabilir otomatik pozlama yok (Raspberry Pi'de de libcamera A53'te yapar).
- **Beyaz dengesi:** gri dünya, yazılımda. `--renk rgb`: RGB kazançları; `--renk uv`: U/V kaydırması (NV12 hiç RGB'ye
  çevrilmeden modele gider).
- MSC çıkışı NV21 sırasıyla (V, U) okunur.

Loş odada kazanç tavana (kod 978) yakın çalışır: görüntü gürültülü, 33 ms pozlamada hızlı el hareketi bulanık.
Ortam aydınlatılırsa yazılım pozlaması süreyi kendiliğinden kısaltır.

## Süre profili (canlı, 11 Aralık 2026)

`--profil` ile, iki el görünürken (`--el-bulucu iskelet`):

| Adım | Önce | Sonra |
|---|---|---|
| Kare (ortalama) | 72–80 ms, 13,4 FPS | 56–70 ms, 14,0–14,8 FPS |
| İskelet (C7x_2, el ile aynı anda) | 45 ms | 45 ms |
| El adımı (iki el) | 60–62 ms | 35–40 ms |
| ↳ el başına model çağrısı (C7x_1) | ~22 ms | ~22 ms |
| ↳ el başına kırpma ağırlıkları + parametre (A53) | ~8 ms | ~8–13 ms, ikinci elinki birinci elin C7x çağrısıyla örtüşür |
| Zaman modeli + karar | 8,5 ms her karede | iki karede bir |

Şimdi darboğaz iskelet modeli: el adımı kare başına ~8–13 ms iskeleti bekliyor.

Yük (canlı, tarayıcı kapalı): A53 ~%40 (süreç ~%125, 4 çekirdekten), C7x_2 ~%53, C7x_1 ~%25–32, VISS %19, MSC %17,
DDR ~3,2 GB/s, 51 °C.

`kart/hiz_olc.py` ile tek tek (video gerekmez): iskelet 48,4 ms (C7x hesabı 45,3), el (kırpma modelde) 18,3 ms,
zaman modeli 2,3 ms, iskelet + iki el aynı anda 52,0 ms (en çok ~19 FPS).

## Ölçüm araçları

| Araç | Ne ölçer | Root |
|---|---|---|
| `sudo python3 kart/hiz_olc.py` | Modellerin süresi parça parça (kopyalama, C7x hesabı, A53 payı) | evet |
| `python3 kart/olcum.py --surec canli_tani` | A53 çekirdek yükü, sürecin CPU ve belleği, sıcaklık; `--csv` | hayır |
| `sh kart/perf_stats_derle.sh`, sonra `sudo ~/araclar/perf_stats/bin/perf_stats` | TI perf_stats: C7x, VPAC, DDR yükü | çalıştırmak için evet |
| `canli_tani.py --profil` | Canlı döngünün adım adım süreleri | evet |
| `canli_tani.py` tarayıcı sayfasının sağ paneli | Canlı izlerken saniyede bir: işlenen/kamera FPS, kare/iskelet/el ms; TI perf_stats işlevlerinden C7x_1, C7x_2, A53, R5F yükü, VPAC yükü, DDR okuma/yazma MB/s, sıcaklık (`kart/ti_istatistik.cpp`, ilk çalışmada kendisi derlenir; A53'ün tek çekirdeğinin ~%0,2'si). Kapatmak: `--istatistiksiz` | evet (root değilse yalnız A53 ve sıcaklık) |

## Dosya testi: `kart/kart_tani.py`

```bash
sudo python3 kart/kart_tani.py benim_testlerim --sonuc cikti/sonuc.json
```

Her video için tahmin; sonunda doğruluk, "işaret yok" ölçüleri, kare başına süreler (ölçekleme, iskelet, el ve A53
payı, zaman modeli) ve işlenen FPS. Model videonun ortasındaki 2,1 saniyeye bakar. Seçenekler: `--cpu` (modeller
A53'te), `--arm` (ölçekleme A53'te), `--a53-kirpma` (v2'deki gibi kırpma A53'te; hız karşılaştırması),
`--kareler K.json` (çizim için kare kare sonuçlar), `--el artifacts_deneme/el_16bit` (16 bit el modeli).
VPAC kullanılamazsa uyarı verip A53'e geçer.

## Güvenli kapatma

Her zaman Ctrl+C. Betikler TIDL oturumlarını kapatıp çıkar. `kill -9` ya da zorla çıkış C7x'i kirli bırakabilir:
sonraki açılışta "Unable to create TX channels", `TIVX_CMD_NODE_CREATE failed` ya da 0 FPS. Çözüm:
[SORUNLAR.md](SORUNLAR.md), "C7x kilitlendi".

### Sayfadan klip kaydı

Canlı sayfanın sağ üstündeki **Kayıt** düğmesi (ya da boşluk tuşu): 3-2-1, hareketi yap, **Bitti** (en çok 10 s),
ne yaptığını seç, **Evet, kaydet** ya da **Hayır, sil**. Kaydedilenler
`benim_testlerim/canli/<kelime>/<kelime>__<zaman>.mp4` (yanındaki `.csv`: modelin kararları). Yüz içerir, git'e girmez.
Toplu ölçüm: `sudo python3 kart/kart_tani.py benim_testlerim/canli`.
