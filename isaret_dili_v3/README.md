# İşaret dili tanıma v3: kartta test

> **Bu dal arşivdir (10 Aralık 2026).** Çalışma `canli-v3-kart` dalında sürüyor: 19 kelime + "işaret yok",
> avuç bulucu, S6b zaman modeli (AUTSL testinde 0,953), IMX500 ile canlı kamera, betikler klasörlere ayrılmış.
> Bu daldaki son commit (89dc760, S5 modeli) oradaki modellerle aşıldı.

Türk İşaret Dili'nden 20 kelimeyi ve "işaret yok" durumunu videodan tanıyan final model. Eğitilmiş ağırlıklar,
ONNX dosyaları ve kart için derlenmiş modeller bu klasörde hazır: **eğitim ve derleme gerekmez.**
Model belgesi (FINAL_MODEL.md) ve bütün ölçümler sonraki güncellemede eklenecek; şimdilik özet aşağıda.

Kelimeler: selam, tesekkur, evet, hayir, tamam, yardim, ozur_dilemek, hoscakal, anne, baba, arkadas, ev, okul,
doktor, hastane, telefon, icmek, yemek, nasil, nerede ve isaret_yok.

## Kartta (T3 Gemstone O1)

Gereken: referans ortam, T3 Gemstone OS + t3-gem-o1-edgeai **11.0**. Modeller TI edgeai-tidl-tools 11_00_06_00 ile
derlendi; kartın Edge AI SDK sürümü 11.0 değilse derlenmiş dosyalar yüklenmez
(`dpkg -s t3-gem-o1-edgeai | grep Version` ile bakılır).

1. Repoyu al ve klasöre gir:

   ```bash
   git clone -b isaret-dili-final-model https://github.com/huseyinteeke/t3gemstoneplayground
   cd t3gemstoneplayground/isaret_dili_v3
   sudo pip3 install av==13.1.0
   ```

2. Test videolarını `benim_testlerim/<kelime>/` klasörlerine koy (.mp4, .mov, .avi, .mkv, .webm, .m4v). Klasör adı
   videonun doğru cevabıdır. İşaret yapılmayan videolar (bekleme, başka hareketler) `benim_testlerim/isaret_yok/`
   klasörüne. Her videoda tek işaret olsun; model videonun ortasındaki 2,1 saniyeye bakar.

   MacBook kamerasıyla: QuickTime Player → Dosya → Yeni Film Kaydı. Belden yukarısı ve iki el kadrajda olsun, kamera
   karşıdan baksın; işareti kaydın ortasında yap (kayıt 3-4 saniye). Photo Booth kaydı ayna gibi çevirebilir (sağ
   el sol görünür); QuickTime kaydı çevirmez. .mov dosyaları doğrudan okunur, karta USB ya da `scp` ile kopyala.

3. Çalıştır:

   ```bash
   sudo python3 kart_tani.py benim_testlerim --sonuc cikti/sonuc.json
   ```

   Tek video için: `sudo python3 kart_tani.py video.mp4`

4. **El kırpmasının hıza etkisi:** aynı komutu bir kez `--a53-kirpma` ile tekrarla. Bu, v2'deki gibi el kırpmasını
   A53'te yapar (doğruluk için değil, yalnız hız karşılaştırması için). İki çalıştırmanın "işlenen FPS" ve
   "el ... ms" satırları farkı gösterir.

5. İstersen hızlandırıcıların katkısı: `--arm` (ölçekleme VPAC yerine A53'te) ve `--cpu` (modeller C7x yerine A53'te).

6. Kelime videolarında çok sık "işaret yok" diyorsa: `--yok-kayma 1` (kelimeler daha az kaçırılır, başka hareketler
   daha sık kelime sanılır; AUTSL'deki etkisi aşağıdaki tabloda).

**Geri gönderilecekler:** ekrandaki son satırlar (doğruluk, kare başına süreler, işlenen FPS) ve `cikti/sonuc.json`;
4. adımı yaptıysan onun son satırları da.

Bilinen durumlar: VPAC kullanılamazsa uyarı verip ölçeklemeyi A53'te yapar (sonuc.json'a yazılır). AUTSL gibi
512×512 videolarda ölçekleme hiç gerekmez. İlk çalıştırmada modellerin yüklenmesi birkaç saniye sürer.

## Canlı test (MacBook kamerası → kart)

`canli.py` kameradan gelen görüntüyü kesintisiz işler: son 2,1 saniyeye saniyede 5 kez bakar. MacBook'taki
`izle.py` kamerayı açar, görüntüyü karta gönderir ve kartın sonuçlarını kendi görüntünün üzerine çizer: iskelet
noktaları (sarı), el kırpma kutuları ve el noktaları (mavi: sol, yeşil: sağ el; ince kutu: el bulunamadı), o anki
ilk 3 tahmin ve tanınan son kelime. Çizimler tam o karenin üzerindedir; görüntü gecikme kadar (ekranda yazar)
geriden gelir.

1. Kartın adresini öğren (kartta `hostname -I`, ör. `192.168.1.245`). MacBook ile kart aynı ağda olsun.
2. MacBook'ta bir kez (Terminal):

   ```bash
   brew install ffmpeg
   python3 -m venv ~/izle_env && ~/izle_env/bin/pip install opencv-python numpy
   cd ~ && curl -O https://raw.githubusercontent.com/huseyinteeke/t3gemstoneplayground/isaret-dili-final-model/isaret_dili_v3/izle.py
   ```
3. **Önce kartta** başlat, "Akış bekleniyor" yazısını bekle:

   ```bash
   sudo python3 canli.py "tcp://0.0.0.0:5000?listen=1"
   ```

4. Sonra MacBook'ta (Terminal; adres kartınki):

   ```bash
   cd ~ && ~/izle_env/bin/python izle.py 192.168.1.245
   ```

   macOS kamera izni sorarsa Terminal'e izin ver ve komutu tekrar çalıştır. Pencerede `q`: çıkış, `a`: ayna
   aç/kapa. `izle.py` kapanınca kartta `canli.py` yeni bağlantıyı bekler; yeniden başlatmak gerekmez.
5. Bitirince kartta Ctrl+C. Son satırlar işlenen FPS'i, yetişilemeyip atlanan kareleri ve kare başına süreleri
   yazar: **bunları geri gönder.**

Karta saniyede 15 kare, 640 piksel genişlikte gider (model görüntünün uzun kenarını zaten 512'ye küçültür); ekranda
kameranın tam çözünürlüğü görünür. Kartın durum satırındaki "akış gecikmesi" büyüyorsa görüntü ağda birikiyor demektir.
Ekranda turuncu **ÇOK YAKIN / ÇOK UZAK** uyarısı çıkarsa kameraya göre yerini değiştir: model baştan bele görünen, dirseklerin ve ellerin kadrajda olduğu çerçevede en iyi çalışır (aşağıda "Uzaklık, hız ve çerçeve"). Ayarlar: kelimeler sık kaçırılıyorsa kartta `--yok-kayma 1`; yanlış kelime çok çıkıyorsa `--yok-kayma -0.5` ya da `--esik 0.7`. Çizimli kayıt
için `izle.py ... --kaydet izleme.mp4`. Karta takılı
USB kamerayla (çizim olmadan): `sudo python3 canli.py /dev/video0`.

## Test videolarının üzerine çizim (kart sonuçları)

`kart_tani.py --kareler` her işlenen karenin iskeletini, el kutularını ve noktalarını, kartın o karedeki işleme
süresini ve zaman modelinin o anki ilk 3 tahminini (son 2,1 sn'lik pencere, 3 karede bir) bir JSON'a yazar.
`ciz_video.py` bunları bilgisayarda videoların üzerine çizer: kartta OpenCV gerekmez ve çizim FPS ölçümüne karışmaz.
Her videonun sonunda kartın kararı (DOGRU / YANLIS) 1,5 sn ekranda kalır.

1. Kartta, her kelimeden 1 video (21 video, yarım dakika kadar):

   ```bash
   sudo python3 kart_tani.py ~/kart_testi/etiketli --orneklem 1 --kareler cikti/kareler.json
   ```

2. MacBook'ta (`izle.py` ile aynı klasöre indir; ortamı `izle.py`'ninki):

   ```bash
   cd ~ && curl -O https://raw.githubusercontent.com/huseyinteeke/t3gemstoneplayground/isaret-dili-final-model/isaret_dili_v3/ciz_video.py
   scp gemstone@192.168.1.245:~/t3gemstoneplayground/isaret_dili_v3/cikti/kareler.json ~/
   ~/izle_env/bin/python ciz_video.py ~/kareler.json ~/Downloads/kart_testi/etiketli ~/kart_videolari
   ```

   İkinci yol, kartta kullanılan test klasörünün bilgisayardaki kopyası. Çıktı: her video için bir mp4 ve hepsi
   arka arkaya `hepsi.mp4` (15 FPS, gerçek hızında). Kendi videoların için de aynısı: `benim_testlerim`.

## Şimdiki sonuçlar (AUTSL test: eğitimde olmayan 6 işaretçi)

Son model (S5, uzaklık/hız/çerçeve çoğaltmalı): 3 modelin topluluğu, 200 dönem. Parantezde önceki model (S4).

| `--yok-kayma` | Doğru kelime (323 klip) | Kelimeye "işaret yok" deme | Başka işarete kelime deme (300 klip) |
|:---:|:---:|:---:|:---:|
| 0 (varsayılan) | 0,963 (0,889) | %2,8 (%9,6) | %17,7 (%14,7) |
| 1 | 0,981 (0,935) | %0,9 (%5,0) | %27,7 (%22,3) |
| 2 | 0,991 (0,972) | %0,0 (%1,2) | %40,3 (%37,0) |

S5 her ayarda S4'ten iyidir: `--yok-kayma -0.5` ile doğru kelime 0,935, başka işarete kelime deme %14,0 (ikisi de
S4'ün varsayılanından iyi).

Kart taklidinde (PC'de TIDL emülasyonu) zaman modeli float ile 49/50 kalibrasyon penceresinde ve aşağıdaki 640 dayanıklılık penceresinin hepsinde aynı karar verdi.

### Uzaklık, hız ve çerçeve

Zaman modeli eğitimde çoğaltılır (`cogaltma.py`, deney S5): rastgele kamera penceresi (yakın çekimden tam boya;
dışarıda kalan noktalar ve eller iskelet ve el modelinin kenarda yaptığı gibi kaybolur), 0,55-1,8 kat hız ve
uzaktaki kişi gibi el kaybı ve nokta titremesi. Ölçüm: AUTSL testinden 80 klibin (60 kelime + 20 işaret olmayan,
eğitimde olmayan işaretçiler) kamera sürümleri, canlı akışla aynı sıkıştırmayla, gerçek iskelet ve el modellerinden
geçirilerek (PC, float; kartın taklidi zaman modelinde 640/640 aynı karar):

| Sürüm | Önceki model (S4): kelime · işaret yok | Son model (S5): kelime · işaret yok |
|---|:---:|:---:|
| Orijinal | 55/60 · 19/20 | 58/60 · 18/20 |
| Baştan bele çerçeve (dizüstü, uzakça) | 52/60 · 17/20 | 58/60 · 18/20 |
| Yakın çekim (baş ve omuzlar; dirsekler dışarıda) | 3/60 · 20/20 | 54/60 · 15/20 |
| Uzak (kişi yarı boyda) | 43/60 · 19/20 | 47/60 · 19/20 |
| 1,5 kat hızlı işaret | 46/60 · 20/20 | 54/60 · 18/20 |
| 1,5 kat yavaş | 59/60 · 19/20 | 59/60 · 18/20 |
| 2 kat yavaş | 58/60 · 18/20 | 58/60 · 18/20 |

Kalan zayıflık uzaklık: el kırpması iskelet modelinin 512 piksellik girişinden alındığı için uzaktaki elin birkaç
düzine pikseli kalır. Elleri görmeyen çerçevede (yalnız yüz) hiçbir model işareti tanıyamaz; `izle.py` bu
durumlarda uyarır.

### Kartta ölçüm

**Kartta ölçüm (T3 Gemstone O1, 8 Aralık 2026; önceki zaman modeliyle, S4).** Hız değişmez (zaman modeli C7x'te 0,22 ms); doğruluk yeni modelle kartta yeniden ölçülecek. AUTSL testinden 80 etiketli klip (kelime başına 3 + 20 işaret
olmayan; eğitimde olmayan işaretçiler):

| | Kart | PC (float) |
|---|:---:|:---:|
| Doğruluk | 72/80 = 0,900 (kelime 53/60, işaret yok 19/20) | 74/80 = 0,925 (55/60, 19/20) |
| İşlenen kare (`kart_tani.py`, dosya) | 17,6 kare/s | |
| İşlenen kare (`canli.py`, 38 s'lik video) | 17,2 FPS, atlanan kare 0 | |

Kare başına: ölçekleme (VPAC) 1,7 ms, iskelet (C7x_2) 43 ms, iki el (C7x_1; A53 payı 10 ms) 50 ms; ikisi aynı anda
çalıştığı için toplam 55 ms. Zaman modeli karar başına 4 ms. El modeli karışık hassasiyetlidir (kırpma ve çıkış
katmanları 16 bit, gövde 8 bit): tamamı 16 bitte el başına 48 ms ve kare başına 106 ms (8,8 kare/s) idi, doğruluk
aynı (72/80). Kırpma v2'deki gibi A53'te yapılsaydı kare başına 180 ms olurdu. Ayrıntı:
[artifacts_deneme/OKUBENI.md](artifacts_deneme/OKUBENI.md); ölçmek için `sudo python3 hiz_olc.py`.

## PC'de (Windows ya da Ubuntu)

```bash
pip install av==13.1.0 onnxruntime numpy
python test_et.py benim_testlerim --json sonuc_float.json
```

Kartın nicemlenmiş modelleriyle tahmin (Ubuntu/WSL, TI ortamı): [docs/BENIOKU.md](docs/BENIOKU.md), "Hızlı test".

## Klasör

| Yol | İçerik |
|---|---|
| `kart_tani.py`, `canli.py`, `ortak.py`, `tanima.py` | Kartta çalışan kod (`canli.py`: kameradan canlı tanıma) |
| `izle.py` | MacBook'ta: kamerayı karta gönderir, kartın sonuçlarını görüntünün üzerine çizer |
| `ciz_video.py` | Bilgisayarda: `kart_tani.py --kareler` sonuçlarını test videolarının üzerine çizer (mp4) |
| `cogaltma.py` | Eğitimde uzaklık, hız ve çerçeve çoğaltması (`egit.py --deney S5`; kartta kullanılmaz) |
| `hiz_olc.py` | Kartta modellerin süresini parça parça ölçer (kopyalama, C7x hesabı, A53 payı); video gerekmez |
| `onnx/` | zaman, el ve iskelet modeli (ONNX; girişler NV12). `el_kirpik.onnx`: yalnız `--a53-kirpma` için |
| `artifacts_16/` | Kart için derlenmiş modeller (TIDL; zaman 16 bit, iskelet 8 bit, el karışık: kırpma ve çıkış katmanları 16 bit, gövde 8 bit). Zaman modelinin son katmanı A53'te çalışır |
| `artifacts_deneme/` | Karşılaştırma için el modelinin 16 bit derlemesi (kartta 2,6 kat yavaş, aynı doğruluk) |
| `zaman_modeli.pt`, `siniflar.txt` | Eğitilmiş zaman modeli (PyTorch, deney S5, 3 tohum; ONNX'te ortalamaları), sınıf sırası |
| `test_et.py`, `emule_et.py` | PC'de test ve kart taklidi |
| Diğer `.py` dosyaları | Veri, özellik çıkarma, eğitim, derleme ([docs/BENIOKU.md](docs/BENIOKU.md)) |
| `benim_testlerim/` | Test videoları buraya (git'e eklenmez, aşağıya bak) |

## Gizlilik

Repo herkese açık. Kendi test videolarınızda yüzünüz var: `benim_testlerim/` içindeki videolar `.gitignore` ile
dışarıda tutulur, karta USB ya da Drive ile kopyalayın. AUTSL'den hiçbir video, kare ya da özellik bu repoda yoktur
(lisans: [UCUNCU_TARAF.md](UCUNCU_TARAF.md)).
