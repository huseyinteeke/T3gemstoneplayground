# El modeli doğruluğun darboğazı mı? — Üst sınır deneyi (11 Aralık 2026)

Test: AUTSL test bölümünden 426 klip (19 işaret + "işaret yok"; liste `../../test_listesi.csv`). Ölçüt top-1.
Zaman modeli S6b ayarlarıyla sıfırdan eğitildi; aynı bölme, tohum başına aynı başlangıç. Kod ve yeniden üretme
komutları: `BENIOKU.md`.

## 1. Taban: bugünkü S6b (`zaman_modeli.pt`, 3'lü topluluk), yeniden eğitim yok

| El yolu | Top-1 |
|---|:---:|
| Avuç (avuç bulucu + takip, kartın hedefi) | 0,953 |
| İskelet (`--el-bulucu iskelet`, kartta şu an çalışan) | 0,927 |
| MediaPipe Hands (complexity=1, tam çözünürlük) | 0,967 |

## 2. Dört hücre (6 tohum, top-1 ort ± std)

| El | 15 FPS | 7,5 FPS |
|---|:---:|:---:|
| Bizim el, avuç yolu | 0,919 ± 0,010 | 0,905 ± 0,007 |
| Bizim el, iskelet yolu | 0,926 ± 0,010 | 0,918 ± 0,007 |
| MediaPipe (referans) | 0,939 ± 0,007 | 0,945 ± 0,008 |

Fark: 15 FPS'te +1,3 … +2,0 puan, 7,5 FPS'te +2,7 … +4,0 puan.

## 3. Fark nereden geliyor (3 tohum, 15 FPS)

| Özellik | Top-1 |
|---|:---:|
| Bizim el modeli + MediaPipe'ın kutusu (90° adımlı kırpma) | 0,941 |
| Bizim el modeli + MediaPipe'ın kutusu (tam açılı kırpma) | 0,952 |
| MediaPipe noktaları, yalnız bizim elin bulduğu karelerde | 0,934 |
| Bizim noktalar, yalnız MediaPipe'ın bulduğu karelerde | 0,908 |

Kartta çalışan el noktası ağı MediaPipe'ın `hand_landmark_full` ağının kendisi. Aynı ağ MediaPipe'ın kutusuyla
MediaPipe kadar iyi. **Fark el modelinden değil, kutudan / kırpmadan geliyor.**

## 4. Gürültü dayanıklılığı (6 tohum, 15 FPS; test klipleri bozuldu) — makro F1

Test dengesiz (306 kelime + 120 "işaret yok"), bu yüzden makro F1 (20 sınıfın F1 ortalaması) de raporlanıyor.

| El | Eğitim | Temiz | Karanlık %50 | Bulanık 33 ms | Gürültü σ=10 | Hepsi |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Avuç yolu | temiz | 0,926 | 0,930 | 0,914 | 0,813 | 0,399 |
| Avuç yolu | **karma** | **0,928** | **0,933** | **0,926** | **0,827** | **0,457** |
| İskelet yolu | temiz | 0,942 | 0,936 | 0,921 | 0,803 | 0,417 |
| İskelet yolu | karma | 0,938 | 0,936 | 0,927 | 0,806 | 0,459 |
| MediaPipe | temiz | 0,950 | 0,941 | 0,937 | 0,815 | 0,350 |

Karma eğitim: eğitim kliplerinin bir kopyası rastgele tür ve şiddette bozulup (gürültü σ 3-12, bulanıklık,
parlaklık %50-100, karışık) temizlerle birlikte kullanıldı. Tek bir ortama göre ayarlanmadı. Std ~0,01.

Bölüm 1-3'ün makro F1 karşılıkları: taban (kart modeli) avuç 0,956, iskelet 0,936, MediaPipe 0,974; hücreler
15 FPS avuç 0,926 / iskelet 0,942 / MediaPipe 0,950, 7,5 FPS 0,912 / 0,933 / 0,952. F1 ile MediaPipe farkı
daha küçük (iskelet yoluna göre +0,8 / +1,9 puan).

## 5. Denenip bırakılanlar

| Deneme | Sonuç | Neden bırakıldı |
|---|---|---|
| İki geçişli el (noktalardan yeni kutu, el modeli ikinci kez) | avuç 0,909, iskelet 0,895 | Noktalar MediaPipe'a yaklaştı ama doğruluk düştü |
| Kırpmadan önce Gauss yumuşatma | el bulma artıyor, noktalar bozuluyor | Net kazanç yok |
| Yalnız iskelet (el yok) | 0,675 | Eller zorunlu |

## 6. Karar

Karar kuralı: referans el ≥3 puan iyiyse 7,5 FPS + büyük el modeli; değilse el modeli büyütülmez.

- 15 FPS'te fark 3 puanın altında. 7,5 FPS'te 3 puanı geçiyor, ama farkın tamamı kutudan geliyor: aynı el
  modeli iyi kutuyla referansa yetişiyor (0,941-0,952). Büyük el modeli bu farkı kapatmaz.
- **El modeli büyütülmez.** Öncelik:
  1. Karma bozulmalı eğitim (avuç yolu, makro F1: temiz +0,2, bulanık +1,2, gürültü +1,4, hepsi +5,8 puan).
  2. Avuç bulucunun kartta takılmasını çözmek (avuç yolu iskelet yolundan iyi kutu veriyor; taban 0,953 / 0,927).
  3. Tam açılı kırpma (+1 puan, MediaPipe kutusuyla ölçüldü).
- En büyük risk sensör gürültüsü (−10 puan). Kartta gerçek kameranın gürültüsü ölçülmeli.

## 7. Karar ölçümü: kartın el yolları (11 Aralık, yeni eğitim yok; `yol_olc.py`)

Model `zaman_modeli.pt` (S6b, 3'lü topluluk; eğitim verisinin el kutuları **avuç + takip** yolundan: PalmFinder
`palm_detection_full` + takip + iskelet yedeği). 426 test klibi, iki kadraj. El bulma: kelime kliplerinde, kişinin
göründüğü karelerde ("el/el": el başına, "≥1 el": en az bir el). Üç yol aynı çıkarımda (el modeli GPU'da).

| Kadraj | El yolu | Top-1 | 19 kelime | İşaret yok | Makro F1 | El/el | ≥1 el |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Tam | avuç + takip (eğitimdeki) | 0,958 | 0,977 | 0,908 | 0,961 | 0,806 | 0,940 |
| Tam | yalnız iskelet (kartta şu an) | 0,927 | 0,948 | 0,875 | 0,936 | 0,762 | 0,907 |
| Tam | **iskelet + takip** (PalmFinder yok) | **0,946** | 0,971 | 0,883 | **0,952** | 0,755 | 0,912 |
| Kart kadrajı | avuç + takip | 0,953 | 0,977 | 0,892 | 0,964 | 0,435 | 0,608 |
| Kart kadrajı | yalnız iskelet | 0,904 | 0,912 | 0,883 | 0,911 | 0,404 | 0,558 |
| Kart kadrajı | **iskelet + takip** | **0,939** | 0,958 | 0,892 | **0,948** | 0,397 | 0,564 |

- **0,927 tam kadrajda** (AUTSL'in 512x512 görüntüsü, kesilmemiş) yalnız iskelet yoluyla ölçülmüştü; burada aynen
  çıktı. Kart kadrajında yalnız iskelet yolu 0,904'e iniyor.
- İskelet + takip, PalmFinder olmadan farkın çoğunu kapatıyor: tam kadrajda 0,927 -> 0,946 (avuç yolu 0,958),
  kart kadrajında 0,904 -> 0,939 (avuç yolu 0,953). Makro F1'de kart kadrajında 0,911 -> 0,948 (0,964).
- El bulma oranı takiple artmıyor (0,404 -> 0,397); kazanç kutu kalitesinden: takip kutusu önceki karenin el
  noktalarından kurulduğu için eli ortalıyor ve doğru döndürüyor, iskelet kutusu (dirsek -> bilek) kayabiliyor.
- Avuç + takip satırları eski özellik dosyalarından biraz farklı (tam 0,953 -> 0,958): bu çıkarımda el modeli
  GPU'da; takip önceki kareye bağlı olduğu için küçük sayısal farklar birikiyor. Yalnız iskelet yolu birebir aynı.
- Kart kodu için: `cekirdek/el_bulucu.py`'de `el_kutulari_iskelet_takip` (varsayılanlar değişmedi). Kartta
  kullanmak için `tanima.py`'nin iskelet yoluna takip seçeneği eklenmeli (zaman modeli değişmez).

## 8. Karma eğitim: "işaret yok" kaydırması doğrulamada (AUTSL val'in 6 işaretçisi eğitimden çıkarıldı)

Kart kurulumu (tam + kart kadrajı, avuç yolu), 2 tohum, topluluk makro F1:

| Eğitim | Doğrulama, tam | Doğrulama, kart kadrajı | Test (b=0) | Test (doğrulamada seçilen b) |
|---|:---:|:---:|:---:|:---:|
| Kontrol | 0,951 | 0,934 | 0,931 | 0,931 (b=+0,5) |
| Karma | **0,970** | **0,944** | 0,933 | **0,937** (b=+0,25) |

Doğrulama işaretçilerinde karma eğitim temiz görüntüde de kontrolden iyi; testte eşit/biraz iyi. Tam kurulumdaki
(val dahil) testte görülen −0,6 puanlık temiz düşüş işaretçiye bağlı oynama içinde kalıyor. Kaydırmanın etkisi küçük
(+0,3 puan); karta gerekmez.
