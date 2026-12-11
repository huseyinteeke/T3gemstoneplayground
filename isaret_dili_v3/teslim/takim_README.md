# Türk İşaret Dili kelime tanıma (T3 Gemstone O1)

Kameradan gelen görüntüde 19 Türk İşaret Dili kelimesini ve "işaret yok" durumunu, tamamı kart üzerinde
(C7x hızlandırıcıları, VPAC ve A53) çalışan üç modelle gerçek zamanlı tanıyan uygulama.

## Problem ve kullanım senaryosu

İşitme engelli bireylerle günlük iletişimde (selam, teşekkür, yardım, doktor, telefon gibi sık kelimeler) işaret
dilini bilmeyen kişiye anında yazı olarak aktaran bir yardımcı. Uçta çalışmasının gerekçeleri:

- **Gizlilik:** görüntüde kişinin yüzü ve bedeni var; görüntü karttan çıkmaz, yalnız tanınan kelime çıkar.
- **Gecikme:** işaret dili konuşma hızındadır; buluta gidip gelme gecikmesi ve bağlantı kopması iletişimi bozar.
- **Bağlantısız ortamlar:** hastane girişi, kamu kurumu bankosu, ulaşım gibi yerlerde internet olmadan çalışır.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA, VPAC)
- Sony IMX500 sensörlü kamera modülü, MIPI CSI-2 ile karta bağlı ([kamera modülünün adı])
- Görüntü kartın ISP'sinde (VPAC VISS) işlenir, model boyutuna MSC ile ölçeklenir. Otomatik pozlama kartta,
  yazılımla yapılır (`src/kamera.py`).
- Sonuçlar kartın yayınladığı yerel bir web sayfasında (aynı ağdaki bir bilgisayardan) görüntünün üzerine çizilir.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: tek ek Python paketi PyAV (video çözme); derlenmiş modeller model/ altında hazırdır
pip3 install -r requirements.txt

# Uygulamayı çalıştırma: canlı kamera (görüntü ve sonuçlar http://<kartın-adresi>:8000 adresinde)
sudo python3 src/canli_tani.py

# Tek bir video ya da video klasörü
sudo python3 src/kart_tani.py <video ya da klasör>

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim isaret-dili
```

## Model

- **Mimari:** üç model zinciri.
  1. İskelet: TI YOLOX-s-pose-ti-lite, giriş 640×640 (görüntünün uzun kenarı 512'ye ölçeklenip gri tuvale
     yerleştirilir), girişe NV12 → BGR dönüşümü eklendi.
  2. El noktaları: MediaPipe Hands (hand_landmark_full), giriş 224×224; el kırpması (iskeletin dirsek-bilek
     yönünden kurulan, 90°'lik adımlarla döndürülmüş kutu) ve NV12 → RGB dönüşümü modelin içine eklendi.
  3. Zaman modeli: kendi eğittiğimiz 1B evrişimli ağ (gizli boyut 256, dört genişlemeli evrişim katmanı,
     genişleme 1-2-4-4), 3 tohumun topluluğu. Giriş: son 2,1 saniyenin (15 FPS, 32 kare) iskelet ve iki elin
     normalize edilmiş noktaları; çıkış: 20 sınıf.
- **Model biçimi:** ONNX; TI TIDL ile derlenmiş dosyalar `model/artifacts/` altında.
- **Model dosyaları:** `model/onnx/` ve `model/artifacts/` (repoda).
- **Görev türü:** video sınıflandırma (kelime düzeyinde işaret tanıma), 19 kelime + `isaret_yok`.
- **Başarım metriği ve gerekçesi:** doğruluk (top-1, video başına). Test setinde her sınıftan eşit sayıda video
  olduğu için doğruluk sınıflar arasında dengelidir ve kullanıcının deneyimini (gösterilen işaretin doğru
  kelimeye çevrilme oranı) doğrudan ölçer. Sınıf başına doğruluk ve makro F1 `ek_metrikler`'de verilir;
  "işaret yok" sınıfı, yanlış alarmların (işaret yapılmıyorken kelime yazma) ayrıca görülmesini sağlar.
- **Eğitim verisi:** AUTSL (Ankara Üniversitesi; 43 işaretçi, Türk İşaret Dili). 19 kelimenin 3021 klibi ve
  "işaret yok" için 40 başka işaretten 640 klip. Her klip iki kez kullanıldı: tam kadraj ve kartın yakın
  kamerasını taklit eden kesilmiş kadraj. Veri seti akademik ve araştırma amaçlıdır; videolar, kareler ve
  çıkarılmış özellikler bu repoda yoktur (`training/autsl_indir.py` indirme betiğidir).
- **Test verisi:** `test-seti/goruntuler/<kelime>/` altında, AUTSL'den bağımsız olarak kendi kameramızla çekilmiş
  videolar ([sayı] video, kelime başına [sayı]); kayıtlar [sayı] kişiden alındı ve hiçbiri eğitimde
  kullanılmadı. Biçim: Test Seti Biçimleri'ndeki video sınıflandırma biçimi.
- **Eğitim süreci:** PC'de (PyTorch), 200 dönem; veri çoğaltma: hız değişimi, ayna, afin dönüşüm, el düşürme,
  zaman maskesi, mixup. Önce PC'de iskelet ve el modelleriyle özellikler çıkarılır (`ozellik_cikar.py`), sonra
  zaman modeli eğitilir (`egit.py`) ve ONNX'e aktarılır (`disari_aktar.py`). İskelet ve el modelleri yeniden
  eğitilmedi. Betikler ve sırası: `training/` ve `docs/GELISTIRME.md`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (`training/derle.py`), kalibrasyon için gerçek
  kareler (`training/kalibrasyon_hazirla.py`). İskelet 8 bit (TI'ın karışık hassasiyet ayarlarıyla); el modeli
  karışık (kırpma ve çıkış katmanları 16 bit, gövde 8 bit); zaman modeli 16 bit. Derlenmiş modeller kartta
  doğrudan yüklenir, kurulumda derleme yapılmaz.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Adım | Nerede |
  |---|---|
  | Video çözme (değerlendirmede) / ISP (canlıda) | A53 (PyAV) / VPAC VISS |
  | Ölçekleme | VPAC MSC |
  | İskelet modeli (renk dönüşümü dahil, tüm düğümler) | C7x_2 |
  | El kırpması + el modeli (renk dönüşümü dahil, tüm düğümler) | C7x_1 |
  | Zaman modeli (43 düğümün 42'si; son katman A53'te) | C7x_1 |
  | Kişi seçimi, nokta normalizasyonu, kırpma ağırlık matrisleri, karar | A53 (numpy) |

  İskelet ve el modelleri iki C7x'te aynı anda çalışır: kare t'nin iskeleti hesaplanırken kare t−1'in elleri
  işlenir. El kırpması önceki karenin el noktalarından (takip), el kaybolunca iskeletten kurulur (`--el-bulucu iskelet_takip`, varsayılan). Kodda iskeletten bağımsız bir avuç bulucu
  (MediaPipe palm detection) da vardır, ancak 8 bit derlemesi Edge AI 11.0 kartında takıldığı için
  değerlendirmede kullanılmaz. [Zaman modeli avuç bulucu yoluyla eğitildi; AUTSL testinde kart gibi kesilmiş kadrajda iskelet + takip yolunda 0,953 yerine 0,939. Avuç bulucu
  düzelir ya da model iskelet yoluyla yeniden eğitilirse bu not güncellenecek.]
- **Hazır model kullanıldıysa:** TI YOLOX-s-pose-ti-lite (TI edgeai-modelzoo; BSD-3-Clause / Apache 2.0) ve
  MediaPipe Hands (Google; Apache 2.0). Ayrıntılar ve yapılan değişiklikler: `docs/UCUNCU_TARAF.md`.

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`): kayıtlar tamamlanınca
doldurulacak.]

| | Değer |
|---|---|
| Doğruluk (top-1) | [ ] |
| FPS | [ ] |
| Gecikme ortalama / p95 (ms) | [ ] / [ ] |

Canlı kamerada (11 Aralık 2026 ölçümü, `src/canli_tani.py --profil`): işlenen kare 14,0–14,8 FPS (hedef 15),
kare başına 56–70 ms; iskelet 45 ms (C7x_2), el başına ~22 ms (C7x_1), zaman modeli ~2 ms.

[Hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması: `kart_tani.py --cpu` ile ölçülecek.]

## Demo videosu

[YouTube bağlantısı (liste dışı ya da herkese açık)]

## Bu yarışmadaki katkı

[Proje önceki bir çalışmadan türetildiyse açıklayın; değilse "Proje bu yarışma için geliştirilmiştir."]

## Kullanılan yapay zekâ araçları

[Takım doldurmalı. Örnek: Claude Code (Anthropic): kart tarafı kodu (kamera hattı, hızlandırıcı entegrasyonu,
profil ve hız iyileştirmeleri), hata ayıklama ve belge yazımı.]

## Takım ve lisans

- **Takım:** [takım adı]
- **Takım Kaptanı:** [GitHub kullanıcı adı]
- **Üyeler:** [GitHub kullanıcı adları]
- **Danışman:** [var / yok]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI YOLOX-s-pose-ti-lite: TI edgeai-modelzoo, BSD-3-Clause (TI kodu) / Apache 2.0 (YOLOX)
  - MediaPipe Hands ve palm detection: Google, Apache 2.0
  - AUTSL veri seti: Ankara Üniversitesi CVML, yalnız akademik ve araştırma amaçlı (Sincan ve Keles, IEEE Access 2020)
  - PyAV (BSD-3-Clause), NumPy (BSD-3-Clause), ONNX Runtime + TIDL (MIT / TI), OpenCV (Apache 2.0)
