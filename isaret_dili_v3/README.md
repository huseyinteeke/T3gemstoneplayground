# İşaret dili tanıma v3: Türk İşaret Dili, T3 Gemstone O1

Kameradan ya da videodan **19 Türk İşaret Dili kelimesini** ve **"işaret yok"** durumunu tanır. Çıkarımın tamamı
kartta çalışır: iskelet ve el modelleri iki C7x hızlandırıcısında, ölçekleme VPAC'ta, ara işler A53'te.

Kelimeler: selam, tesekkur, evet, hayir, tamam, yardim, ozur_dilemek, hoscakal, anne, baba, arkadas, ev, okul,
doktor, telefon, icmek, yemek, nasil, nerede ve isaret_yok ("hastane" 9 Aralık 2026'da çıkarıldı).

## Durum (17 Aralık 2026)

| | |
|---|---|
| Güncel dal | `canli-v3-kart-iskt` |
| Zaman modeli | **Yeni S7** (3 tohumun topluluğu; AUTSL + kendi canlı kliplerimiz), `--yok-kayma 1` varsayılan. Ayrıntı: [docs/ZAMAN_MODELI.md](docs/ZAMAN_MODELI.md) |
| Doğruluk | Kartta, AUTSL testinden 200 klip: **190/200**. PC'de bütün AUTSL testi ve ekipten kişiler: aşağıda "Sonuçlar" |
| Kartta canlı kamera | **14,0–14,8 işlenen FPS** (11 Aralık ölçümü; hedef 15), kare 56–70 ms ([docs/KART.md](docs/KART.md)) |
| El kırpması kartta | `canli_tani.py`: `iskelet_takip_avuc` (önceki karenin el noktaları, el kaybolunca avuç bulucu, sonra iskelet; avuç bulucu `avuc_d`, 16 bit). `kart_tani.py` ve `canli.py`: `iskelet_takip` (avuç bulucusuz). `--el-bulucu` ile değişir |
| Açık | El yüze, gözlüğe ya da kulağa gidince yanlış kelime çıkabiliyor; eller kadrajın altında kalınca kelime kaçıyor. Diğer sorunlar: [docs/SORUNLAR.md](docs/SORUNLAR.md) |

## Hızlı başlangıç (kartta)

Gereken: T3 Gemstone OS + `t3-gem-o1-edgeai` **11.0**. Modeller TI edgeai-tidl-tools **11_00_06_00** ile derlendi;
başka sürümde derlenmiş dosyalar yüklenmez.

```bash
cd ~/playground/isaret_dili_v3
dpkg -s t3-gem-o1-edgeai | grep Version                      # 11.0 olmalı
xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin           # 2904 2520 olmalı
sudo pip3 install av==13.1.0                                  # bir kez (kod sudo ile çalışır)
```

**Canlı kamera** (IMX500). Görüntü ve sonuçlar tarayıcıda, `http://<kart-IP>:8000`:

```bash
sudo BIND=<kart-IP> python3 kart/canli_tani.py
```

Sık kullanılan seçenekler: `--profil` (kare süresinin dökümü), `--no-senkron` (ekranda modelin işlediği kare yerine
kameranın en son karesi: daha akıcı ama noktalar hızlı harekette geride), `--poz-ust 800` (kısa pozlama: aydınlık ortamda daha keskin), `--esik 0.4` (daha az kelime kaçırır;
varsayılan 0,6, yükseltmek yanlış kelimeyi azaltır).
Bütün seçenekler ve kameranın ayrıntıları: [docs/KART.md](docs/KART.md).

**Video dosyaları** (doğruluk, FPS, gecikme ve `sonuc.json`):

```bash
sudo python3 kart/kart_tani.py benim_testlerim --sonuc cikti/sonuc.json     # <klasör>/<kelime>/<video>
sudo python3 kart/kart_tani.py benim_testlerim/canli_bunyamin --el-bulucu iskelet_takip_avuc   # bir kişinin klipleri, canlıdaki el yoluyla
sudo python3 kart/kart_tani.py video.mp4                                     # tek video
```

**Model süreleri** (video gerekmez): `sudo python3 kart/hiz_olc.py`. **İşlemci yükü**: `python3 kart/olcum.py`.

Çıkış her zaman **Ctrl+C** ile. `kill -9` C7x'i kirli bırakır; sonraki açılışta modeller takılırsa kartı
fişten çekip yeniden başlatmak gerekir ([docs/SORUNLAR.md](docs/SORUNLAR.md)).

## Nasıl çalışır

```
Kamera (IMX500, 2024x1520 RAW10, 30 FPS)
  -> VPAC VISS (ISP) -> VPAC MSC: 512x384 NV12                         [donanım]
  -> 15 FPS kare seçimi, 640x640 gri tuvalin sol üstüne                [A53]
  -> C7x_2: renk dönüşümü + iskelet (YOLOX-s-pose-ti-lite, 8 bit)      [kare t]
  || C7x_1: el kırpması + renk dönüşümü + el noktaları (MediaPipe Hands, karışık hassasiyet), iki el   [kare t-1]
  -> son 32 kare (2,1 s) -> C7x_1: zaman modeli (1B genişlemeli evrişim, 16 bit) -> kelime
```

- İskelet ve el iki C7x'te aynı anda çalışır: kare t'nin iskeleti hesaplanırken kare t−1'in elleri işlenir.
- El kırpması el modelinin içindedir (matris çarpımları, C7x_1). A53 yalnız kırpmanın ağırlık matrislerini kurar;
  ikinci elin girişi, birinci el C7x'te çalışırken hazırlanır ([docs/kirpma_deneyi.md](docs/kirpma_deneyi.md)).
- "İşaret yok": en olası sınıf `isaret_yok` ise, olasılık `--esik`'in altındaysa ya da pencerede el görünmüyorsa
  kelime yazılmaz.

## Sonuçlar

**AUTSL ayrılmış test** (eğitimde olmayan 6 işaretçi; 306 kelime + 120 işaret olmayan klip; PC, float, avuç + takip):

| Model | Test kadrajı | 19 kelime | İşaret olmayana "işaret yok" | Genel |
|---|---|:---:|:---:|:---:|
| **Yeni S7, kayma 1 (şimdiki)** | tam | **0,967** | **0,950** | **0,962** |
| **Yeni S7, kayma 1 (şimdiki)** | kart gibi kesilmiş | **0,977** | **0,975** | **0,977** |
| S6b (önceki) | tam | 0,977 | 0,908 | 0,958 |
| S6b (önceki) | kart gibi kesilmiş | 0,977 | 0,892 | 0,953 |

**Ekipten kişiler** (yeni S7, kayma 1; PC, float, avuç + takip, klip başına orta pencere; depodaki 512'lik klipler):

| Kişi | Kelime | "İşaret yok" | Not |
|---|:---:|:---:|---|
| Mert | 101/113 | 11/23 | eğitimde hiç yok |
| Bünyamin | 71/73 | 11/20 | eğitimde hiç yok |
| Oğuzhan | 76/85 | 17/20 | eğitimde hiç yok |
| Hüseyin (ayrılmış 46 klip) | 35/38 | 8/8 | aynı çekimin öbür 69 klibi eğitimde: **iyimser** |

Bünyamin ve Oğuzhan'da `nasil` ile `tesekkur` sayılmadı: ikisi de bu işaretleri eğitimdekinden farklı yapıyor (model
bu 18 klibin hiçbirini tanımıyor; Mert'in 16 klibinin 15'ini tanıyor). Yanlış alarmların çoğunda el yüze gidiyor.

Kart taklidinde (PC'de TIDL emülasyonu) zaman modeli float ile 50/50 aynı karar verdi (test pencerelerinde 2976
kararın 1'i farklı).

**Kartta, dosyadan** (15 Aralık 2026, yeni S7, kayma 1): AUTSL testinden 200 klip 190/200; Hüseyin'in ayrılmış klipleri
kelime 35/38, işaret yok 7/8; modelin bilmediği 20 işaretin 200 klibinde ret 171/200 (S6b 96/200).

**Kartta, canlı kamera** (11 Aralık 2026): 14,0–14,8 işlenen FPS; iskelet 45 ms (C7x_2), el başına ~22 ms (C7x_1),
zaman modeli ~2 ms. Kısa pozlamada (10 ms) loş odada görüntü karanlık kalıyor ve model çoğu işarete "ev" diyordu;
33 ms pozlama ve RGB beyaz dengesiyle (şimdiki varsayılan) SELAM, BABA, DOKTOR, TELEFON, HOŞÇAKAL doğru tanındı.

## Klasörler

| Klasör | İçerik |
|---|---|
| [`kart/`](kart/) | Kartta çalışanlar: `canli_tani.py` (IMX500 ile canlı), `kart_tani.py` (videolar, `sonuc.json`), `canli.py` (ağdan gelen görüntüyle canlı), `kamera.py` (kamera hattı), `hiz_olc.py`, `olcum.py`, `ti_istatistik.py/.cpp` (sayfadaki istatistik paneli), `perf_stats_derle.sh` |
| [`cekirdek/`](cekirdek/) | Her yerde kullanılan kod: `ortak.py` (ayarlar, ön işleme, özellikler), `tanima.py` (üç modeli çalıştıran tanıyıcı; PC, kart taklidi ve kart aynı kod), `el_bulucu.py` (avuç bulucunun çözümü, takip) |
| [`egitim/`](egitim/) | Veri (`autsl_indir.py`, `v2_veri_bagla.py`), özellik çıkarma, `egit.py`, `disari_aktar.py`, `test_et.py` (PC'de video testi), `test_listesi.csv` |
| [`derleme/`](derleme/) | Modelleri hazırlama (`poz_hazirla.py`, `el_hazirla.py`, `avuc_hazirla.py`), kalibrasyon, TIDL derleme (`derle.py`), kart taklidi (`emule_et.py`, `onbellek_doldur.py`), `ti_kurulum.sh` |
| [`pc/`](pc/) | Bilgisayarda: `izle.py` (kamerayı karta gönderip sonuçları çizer), `ciz_video.py` (kart sonuçlarını videoların üstüne çizer) |
| [`deneyler/`](deneyler/) | Ölçüm betikleri ve denemeler: `zaman_yeniden/` (S7'nin eğitimi, Colab defteri), `el_ust_sinir/`, `el_bulucu_olc.py`, `poz_karsilastir.py` |
| [`teslim/`](teslim/) | Yarışma paketi: `paketle.py`, `takim_README.md` (paketin README taslağı) |
| `onnx/`, `artifacts_16/` | ONNX modelleri ve kart için derlenmiş hâlleri (zaman ve kartta kullanılan avuç bulucu `avuc_d` 16 bit, iskelet 8 bit, el karışık). `zaman` = yeni S7; `zaman_S6b` önceki model |
| `zaman_modeli.pt`, `siniflar.txt` | Eğitilmiş zaman modeli (yeni S7; PyTorch, 3 tohum) ve sınıf sırası. `zaman_modeli_S6b.pt`: önceki model |
| `benim_testlerim/` | Test klipleri: `canli_huseyin/`, `canli_oguzhan/`, `canli_bunyamin/`, `canli_mert/` (`<kelime>/<video>`; depoda, uzun kenar 512). Başka videolar git'e girmez |
| `yollar.py` | Kod klasörlerini içe aktarma yoluna ekler; betikler bunu kendisi yükler |

Bütün komutlar `isaret_dili_v3/` içinde çalıştırılır (ör. `python3 kart/canli_tani.py`); betikler veri ve model
yollarını buna göre arar.

## Belgeler

| Belge | Konu |
|---|---|
| [docs/KART.md](docs/KART.md) | Kartta çalıştırma: kamera hattı, otomatik pozlama, seçenekler, süre profili, ölçüm araçları |
| [docs/SORUNLAR.md](docs/SORUNLAR.md) | Karşılaşılan sorunlar, nedenleri ve çözümleri (kamera, TIDL, C7x, avuç bulucu) |
| [docs/GELISTIRME.md](docs/GELISTIRME.md) | PC/WSL: veri, özellik çıkarma, eğitim, derleme, kart taklidi; ne değişince neyi yeniden çalıştırmalı |
| [docs/ZAMAN_MODELI.md](docs/ZAMAN_MODELI.md) | Zaman modelinin iyileştirilmesi (S5 -> S6b -> S7), çapraz doğrulama, kaynaklar |
| [docs/EL_BULUCU.md](docs/EL_BULUCU.md) | İskeletten bağımsız el bulucu (avuç bulucu + takip): tasarım ve ölçümler |
| [docs/kirpma_deneyi.md](docs/kirpma_deneyi.md) | El kırpmasının modelin içine alınması, TIDL'de denenenler |
| [teslim/takim_README.md](teslim/takim_README.md) | Yarışma paketinin README taslağı |
| [UCUNCU_TARAF.md](UCUNCU_TARAF.md) | Üçüncü taraf modeller ve veri seti, lisansları |

## Bilgisayardan canlı izleme (bilgisayarın kamerası -> kart)

Kartın kamerası yerine bilgisayarın kamerası: `pc/izle.py` görüntüyü karta gönderir, kartın sonuçlarını kendi
görüntüsünün üstüne çizer.

Bilgisayarda bir kez (Windows PowerShell; ffmpeg'i kurduktan sonra terminali yeniden aç):

```powershell
winget install Gyan.FFmpeg
py -m venv $HOME\izle_env
& $HOME\izle_env\Scripts\pip install opencv-python numpy
```

Önce kartta ("Akış bekleniyor" yazısını bekle), sonra bilgisayarda repo klasöründe:

```bash
sudo python3 kart/canli.py "tcp://0.0.0.0:5000?listen=1"
```

```powershell
& $HOME\izle_env\Scripts\python pc\izle.py <kart-IP>
```

Bağlantıları bilgisayar açar (kartın 5000 ve 5001 portları); Windows güvenlik duvarına kural gerekmez. Kamera
açılmazsa: Ayarlar > Gizlilik ve güvenlik > Kamera'da masaüstü uygulamalarına izin ver.

Pencerede `q`: çıkış, `a`: ayna. Kart sonuçlarını test videolarının üstüne çizmek için: `kart/kart_tani.py ...
--kareler cikti/kareler.json`, sonra bilgisayarda `pc/ciz_video.py` (kullanımı betiğin başında).

## PC'de test

```bash
pip install av==13.1.0 onnxruntime numpy
python egitim/test_et.py benim_testlerim/canli_bunyamin --yok-kayma 1 --json sonuc_float.json
```

Kartın nicemlenmiş modelleriyle tahmin (WSL, TI ortamı): [docs/GELISTIRME.md](docs/GELISTIRME.md).

## Gizlilik ve lisans

Repo herkese açık. Ekipten dört kişinin test klipleri (`benim_testlerim/canli_huseyin`, `canli_oguzhan`,
`canli_bunyamin`, `canli_mert`; yüz içerir, sessiz) bilerek depodadır; yalnız bu projenin testi içindir. Bunların dışında yüz içeren
görüntü ya da video commit'lenmez: `canli_kayit/`, `dcc/` ve AUTSL'den türeyen her şey (videolar, kareler, özellikler,
kalibrasyon örnekleri) `.gitignore`'dadır. AUTSL yalnız akademik ve araştırma amaçlıdır; lisanslar: [UCUNCU_TARAF.md](UCUNCU_TARAF.md).
